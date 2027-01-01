import sqlite3
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.processing.cleaning_result import CleaningResult
from src.processing.telemetry_cleaner import clean_recording
from src.acquisition.ibt_reader import parse_ibt

# Establish the location of the database schema
SCHEMA_PATH = (
    Path(__file__).resolve().with_name("schema.sql") # Provides filesystem path management
)

# Establish the default database storage location
DEFAULT_DATABASE_PATH = (
    Path(__file__).resolve().parents[2] # Replaces the current filename with another filename and navigates back to the project root
    / "data"
    / "processed"
    / "telemetry.sqlite3"
)

# Define the measurement columns supported by the SQL schema
TELEMETRY_SAMPLE_COLUMNS = (
    "session_time",
    "lap_number",
    "lap_distance",
    "lap_progress",
    "last_lap_time",
    "throttle",
    "brake",
    "steering_wheel_angle",
    "vehicle_speed",
    "engine_speed",
    "gear",
    "on_pit_road",
    "driver_incident_count"
)

# Define the quality fields stored in dedicated SQL columns
QUALITY_COLUMNS = (
    "segment_id",
    "eligible_for_analysis",
    "acquisition_gap"
)

def connect_database( # Opens and configures the database connection
  database_path: str | Path = DEFAULT_DATABASE_PATH # Indicates that the function accepts either a string or a Path object
 ) -> sqlite3.Connection:
    """Establish and configure a SQLite database connection."""

    # Ensure the database storage directory exists
    if str(database_path) != ":memory:":
        Path(database_path).parent.mkdir(
            parents=True, # Creates any necessary parent directories
            exist_ok=True # Doesn't raise an error if the directory already exists
        )

    # Establish the database connection
    connection = sqlite3.connect(database_path) # If the database file already exists, SQLite connects and if it doesn't SQLite creates it

    # Configure the database connection
    try:
        connection.execute("PRAGMA foreign_keys = ON") # SQLite requires foreign key enforcement to be enabled for each connection
        connection.row_factory = sqlite3.Row # Allows us to access retrieved values using column names instead of just numerical positions
    except Exception:
        connection.close()
        raise

    # Return the configured connection
    return connection

def initialize_database( # Creates the tables, constraints, and indexes
    connection: sqlite3.Connection
) -> None:
    """Create the required telemetry database structure."""

    # Prevent initialization during an active transaction
    if connection.in_transaction:
        raise RuntimeError(
            "Cannot initilize during an active transaction."
        )

    # Read the database schema
    schema_sql = SCHEMA_PATH.read_text(
        encoding="utf-8"
    )

    # Execute the SQL statements that establish the database
    connection.executescript(schema_sql)

def to_sql_value(value):
    """Convert a scalar value into a SQLite-compatible value"""

    # Convert missing pandas values into Python None
    if value is None or value is pd.NA or value is pd.NaT:
        return None

    # Convert NumPy scalar types into native Python types
    if isinstance(value, np.generic):
        value = value.item() # Converts a supported NumPy scalar into its native Python equivalent
    
    # Convert non-finite floating-point values into None
    if isinstance(value, float) and not math.isfinite(value): # Checks whether a number is neither infinite nor NaN
        return None

    # Convert Boolean values into SQLite-Compatible integers
    if isinstance(value, bool):
        return int(value)

    # Return supported native Python data types
    if value is None or isinstance(value, (int, float, str)):
        return value

    # Reject unsupported data types rather than silently changing them
    raise TypeError(
        f"Unsupported SQL value type: {type(value).__name__}" # Retrieves the name of a value's data type
    )

def to_json_compatible(value):
    """Convert structured information into JSON-compatible values."""

    # Process every value inside a dictionary
    if isinstance(value, dict):
        return {
            key: to_json_compatible(item)
            for key, item in value.items()
        }

    # Process every element inside a list or tuple
    if isinstance(value, (list, tuple)):
        return [
            to_json_compatible(item)
            for item in value 
        ]

    # Preserve Boolean values in JSON
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    # Convert remaining scalar values into supported Python types
    return to_sql_value(value)

def serialize_json(value) -> str:
    """Serialize structured Pyton information into JSON text."""

    # Convert all nested values into JSON-compatible types
    compatible_value = to_json_compatible(value)

    # Convert the strcutred information into JSON text
    return json.dumps(
        compatible_value,
        allow_nan=False,
        ensure_ascii=False
    )

def calculate_file_sha256(file_path: str | Path) -> str:
    """Generate a SHA-256 fingerprint of an IBT file."""

    # Initialize the SHA-256 hashing object
    file_has = hashlib.sha256()

    # Open the source file in binary mode
    with Path(file_path).open("rb") as source_file:

        # Process the file in one-megabyte chunks
        while True:
            chunk = source_file.read(1024 * 1024)

            # Stop when the end of the file is reached
            if not chunk:
                break

            # Incoporate the current chunk into the has
            file_has.update(chunk)

    # Return the completed hexadecimal file fingerprint
    return file_has.hexdigest()

def normalize_identity_text(value: str | None) -> str:
    """Normalize text used for database identification."""

    # Convert missing avlues into a consistent representation
    value = to_sql_value(value)

    if value is None:
        return ""

    # Verify that the identification value is text
    if not isinstance(value, str):
        raise TypeError("Identify value must be text.")

    # Remove surrounding whitespace and normalize capitalization
    return value.strip().casefold()

def build_track_key(track: dict) -> str:
    """Build a consistent identity for a track configuration."""

    # Retrieve the origianl simulator track ID
    source_track_id = to_sql_value(
        track.get("source_track_id")
    )

    # Normalize the track configuation
    configuration = normalize_identity_text(
        track.get("track_configuration")
    )

    # Prefer the origianl iRacing track ID when available
    if source_track_id is not None:
        identity = [
            "iRacing",
            "id",
            str(source_track_id),
            configuration
        ]

    # Fall back to teh track name when the ID is unavailable
    else: identity = [
        "iRacing",
        "name",
        normalize_identity_text(track["track_name"]),
        configuration
    ]

    # Convert the identity into a consistently formatted string
    return serialize_json(identity)

def get_or_create_track(
    connection: sqlite3.Connection,
    track: dict
) -> int:
    """Retrieve or create the database record for a track"""

    # Genereate the unique track identiy
    track_key = build_track_key(track)

    # Insert the track if its identity does not already exist
    connection.execute(
        """
        INSERT INTO tracks (
            track_key,
            source_track_id,
            track_name,
            track_configuration,
            track_length_m
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (track_key) DO NOTHING
        """,
        (
            track_key,
            to_sql_value(track.get("source_track_id")),
            to_sql_value(track["track_name"]),
            to_sql_value(track.get("track_configuration")),
            to_sql_value(track.get("track_length_m"))
        )
    )

    # Retrieve the internal database ID for the track
    row = connection.execute(
        """
        SELECT track_id
        FROM tracks
        WHERE track_key = ?
        """,
        (track_key,)
    ).fetchone()

    # Verify that the track was successfully retrieved
    if row is None:
        raise RuntimeError("Unable to retrieve track ID.")

    # Return the internal track ID
    return row ["track_id"]

def build_vehicle_key(vehicle: dict) -> str:
    """Build a consistent identity for a vehicle."""

    # Retrieve the original simulator vehicle ID
    source_vehicle_id = to_sql_value(
        vehicle.get("source_vehicle_id")
    )

    # Normalize the original simulator vehicle path
    vehicle_path = normalize_identity_text(
        vehicle.get("source_vehicle_path")
    )

    # Prefer the origianl simulator vehicle ID
    if source_vehicle_id is not None:
        identity = [
            "iRacing",
            "id",
            str(source_vehicle_id)
        ]

    # Use the vehicle path if the ID is unavailable
    elif vehicle_path:
        identity = [
            "iRacing",
            "path",
            vehicle_path
        ]

    # Fall back to teh vehicle name
    else:
        identity = [
            "iRacing",
            "name",
            normalize_identity_text(vehicle["vehicle_name"])
        ]

    # Return the serialized vehicle identity
    return serialize_json(identity)

def get_or_create_vehicle(
    connection: sqlite3.Connection,
    vehicle: dict
) -> int:
    """Retrieve or create the database record for a vehicle"""

    # Generate the unique vehicle identity
    vehicle_key = build_vehicle_key(vehicle)

    # Insert the vehicle if its identity does not already exist
    connection.execute(
        """
        INSERT INTO vehicles (
            vehicle_key,
            source_vehicle_id,
            source_vehicle_path,
            vehicle_name,
            vehicle_class
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (vehicle_key) DO NOTHING
        """,
        (
            vehicle_key,
            to_sql_value(vehicle.get("source_vehicle_id")),
            to_sql_value(vehicle.get("source_vehicle_path")),
            to_sql_value(vehicle["vehicle_name"]),
            to_sql_value(vehicle.get("vehicle_class"))
        )
    )

    # Retrieve the internal database ID for the vehicle
    row = connection.execute(
        """
        SELECT vehicle_id
        FROM vehicles
        WHERE vehicle_key = ?
        """,
        (vehicle_key,)
    ).fetchone()

    # Verify that the vehicle was successfully retrieved
    if row is None:
        raise RuntimeError("Unable to retrieve vehicle Id.")

    # Return the internal vehicle ID
    return row["vehicle_id"]

def find_recording_by_sha256(
    connection: sqlite3.Connection,
    source_sha256: str
) -> int | None:
    """Find an existing recording using its file fingerprint."""

    # Search for a recording with the matching fingerprint
    row = connection.execute(
        """
        SELECT recording_id
        FROM recordings
        WHERE source_sha256 = ?
        """,
        (source_sha256,)
    ).fetchone()

    # Return None if the recording does not exist
    if row is None:
        return None

    # Return the existing recording's internal ID
    return row["recording_id"]

def build_channel_schema(
    cleaning_result: CleaningResult
) -> list[dict]:
    """Preserve the structure of the cleaned telemetry channels."""

    # Retrieve the cleaned telemetry and original channel units
    telemetry_df = cleaning_result.telemetry_df
    channel_units = cleaning_result.source_recording.channel_units

    # Construct a list describing each available channel
    channel_schema = [
        {
            "name": channel,
            "unit": channel_units[channel],
            "dtype": str(telemetry_df[channel].dtype)
        }
        for channel in telemetry_df.columns
    ]

    # Return the ordered channel descriptions
    return channel_schema

def insert_recording(
    connection: sqlite3.Connection,
    cleaning_result: CleaningResult,
    track_id: int,
    vehicle_id: int,
    source_sha256: str
) -> int:
    """Insert the metadata and reports for a cleaned recording"""

    # Retrieve the origianl recording and its metadata
    recording = cleaning_result.source_recording
    metadata = recording.metadata
    session = metadata["session"]

    # Calculate the sample counts
    source_sample_count = recording.sample_count
    retained_sample_count = len(cleaning_result.telemetry_df)
    removed_sample_count = len(
        cleaning_result.removed_source_samples
    )

    # Preserve the structure of the telemetry channles
    channel_schema = build_channel_schema(cleaning_result)

    # Insert the recording metadata and relationships
    cursor = connection.execute(
        """
        INSERT INTO recordings (
            track_id,
            vehicle_id,
            simulator,
            source_file_name,
            source_sha256,
            session_number,
            session_type,
            session_name,
            event_type,
            source_session_id,
            source_subsession_id,
            source_sample_count,
            retained_sample_count,
            removed_sample_count,
            metadata_json,
            channel_schema_json,
            source_quality_report_json,
            cleaning_report_json
        )
        VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, 
            ?, ?, ?, ?
        )
        """,
        (
            track_id,
            vehicle_id,
            metadata["simulator"],
            metadata["source_file_name"],
            source_sha256,
            to_sql_value(session["session_number"]),
            to_sql_value(session["session_type"]),
            to_sql_value(session.get("session_name")),
            to_sql_value(session.get("event_type")),
            to_sql_value(session.get("source_session_id")),
            to_sql_value(session.get("source_subsession_id")),
            source_sample_count,
            retained_sample_count,
            removed_sample_count,
            serialize_json(metadata),
            serialize_json(channel_schema),
            serialize_json(recording.quality_report),
            serialize_json(cleaning_result.cleaning_report)
        )
    )

    # Retrieve the automatically generated recording ID
    recording_id = cursor.lastrowid

    # Verify that the recording ID was assigned
    if recording_id is None:
        raise RuntimeError("Unable to retrieve recording ID.")

    return recording_id


def insert_telemetry_samples(
    connection: sqlite3.Connection,
    recording_id: int,
    telemetry_df: pd.DataFrame
) -> None:
    """Insert cleaned samples while preserving their original indices."""

    # Reject unexpected or duplicated channels rather than dropping data
    unknown_channels = set(telemetry_df.columns) - set(TELEMETRY_SAMPLE_COLUMNS)
    if unknown_channels or not telemetry_df.columns.is_unique:
        raise ValueError("Telemetry channels do not match the storage schema.")

    # Match the SQL column order; unavailable optional channels become missing
    ordered_df = telemetry_df.reindex(columns=TELEMETRY_SAMPLE_COLUMNS)

    # Generate rows without converting the entire DataFrame to a Python list
    rows = (
        (recording_id, to_sql_value(sample[0]))
        + tuple(to_sql_value(value) for value in sample[1:])
        for sample in ordered_df.itertuples(index=True, name=None)
    )  # itertuples preserves individual column types better than iterrows

    # Build the SQL statement using only the fixed, trusted schema columns
    columns = ("recording_id", "source_sample", *TELEMETRY_SAMPLE_COLUMNS)
    column_names = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)

    # Insert all measurements without committing the surrounding transaction
    connection.executemany(
        f"INSERT INTO telemetry_samples ({column_names}) VALUES ({placeholders})",
        rows
    )


def insert_sample_quality(
    connection: sqlite3.Connection,
    recording_id: int,
    sample_quality: pd.DataFrame
) -> None:
    """Store one quality record for each retained telemetry sample."""

    # Verify that the dedicated quality columns are available
    if not set(QUALITY_COLUMNS).issubset(sample_quality.columns):
        raise ValueError("Sample quality is missing required fields.")
    if not sample_quality.columns.is_unique:
        raise ValueError("Sample quality contains duplicate fields.")

    def quality_rows():
        # Preserve original sample indices and each individual quality flag
        for sample in sample_quality.itertuples(index=True, name=None):
            values = dict(zip(sample_quality.columns, sample[1:]))

            # Separate frequently queried quality fields from other details
            dedicated_values = tuple(
                to_sql_value(values[column]) for column in QUALITY_COLUMNS
            )
            details = {
                column: value for column, value in values.items()
                if column not in QUALITY_COLUMNS
            }

            # Yield the data for one quality row without buffering all rows
            yield (
                recording_id,
                to_sql_value(sample[0]),
                *dedicated_values,
                serialize_json(details)
            )

    # Insert quality information after its parent telemetry samples exist
    connection.executemany(
        """
        INSERT INTO sample_quality (
            recording_id, source_sample, segment_id,
            eligible_for_analysis, acquisition_gap, quality_details_json
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        quality_rows()
    )


def insert_removed_samples(
    connection: sqlite3.Connection,
    recording_id: int,
    removed_source_samples: list[int]
) -> None:
    """Preserve original indices and removal reasons for redundant samples."""

    # The current cleaning pipeline removes only confirmed redundant samples
    rows = (
        (recording_id, to_sql_value(source_sample), "redundant_sample")
        for source_sample in removed_source_samples
    )

    # Store the removal history independently of the retained samples
    connection.executemany(
        """
        INSERT INTO removed_samples (recording_id, source_sample, reason)
        VALUES (?, ?, ?)
        """,
        rows
    )


def validate_storage_result(cleaning_result: CleaningResult) -> None:
    """Verify sample alignment and source-index conservation before storage."""

    # Recheck mutable DataFrames before accepting them for permanent storage
    retained = cleaning_result.telemetry_df.index
    quality = cleaning_result.sample_quality.index
    removed = cleaning_result.removed_source_samples
    source_count = cleaning_result.source_recording.sample_count

    if not retained.equals(quality):
        raise ValueError("Telemetry and quality sample indices do not match.")
    if len(retained) == 0:
        raise ValueError("Cannot store a recording without retained samples.")

    # Require original integer indices within the source recording's range
    for samples in (retained, removed):
        for sample in samples:
            if (
                not isinstance(sample, (int, np.integer))
                or isinstance(sample, (bool, np.bool_))
                or not 0 <= sample < source_count
            ):
                raise ValueError("Invalid original source sample index.")

    # Confirm that every source sample is accounted for exactly once
    retained_set = set(retained)
    removed_set = set(removed)
    if (
        len(retained_set) != len(retained)
        or len(removed_set) != len(removed)
        or not retained_set.isdisjoint(removed_set)
        or len(retained_set) + len(removed_set) != source_count
    ):
        raise ValueError("Retained and removed samples do not partition the source.")


def verify_recording_storage(
    connection: sqlite3.Connection,
    recording_id: int
) -> None:
    """Verify that the stored sample rows agree with recording metadata."""

    # Count all related rows using the recording ID, including removal history
    row = connection.execute(
        """
        SELECT
            r.retained_sample_count,
            r.removed_sample_count,
            (SELECT COUNT(*) FROM telemetry_samples AS t
                WHERE t.recording_id = r.recording_id) AS telemetry_count,
            (SELECT COUNT(*) FROM sample_quality AS q
                WHERE q.recording_id = r.recording_id) AS quality_count,
            (SELECT COUNT(*) FROM removed_samples AS m
                WHERE m.recording_id = r.recording_id) AS removed_count,
            (SELECT COUNT(*) FROM telemetry_samples AS t
                JOIN removed_samples AS m USING (recording_id, source_sample)
                WHERE t.recording_id = r.recording_id) AS overlap_count
        FROM recordings AS r
        WHERE r.recording_id = ?
        """,
        (recording_id,)
    ).fetchone()

    # Verify sample conservation and the intended one-to-one quality relationship
    if row is None or (
        row["telemetry_count"] != row["retained_sample_count"]
        or row["quality_count"] != row["retained_sample_count"]
        or row["removed_count"] != row["removed_sample_count"]
        or row["overlap_count"] != 0
    ):
        raise RuntimeError("Stored recording sample counts are inconsistent.")


def store_cleaned_recording(
    connection: sqlite3.Connection,
    cleaning_result: CleaningResult,
    source_sha256: str
) -> int:
    """Store a complete cleaned recording atomically, or reuse its existing ID."""

    # This function owns the transaction, not any of the individual insertions
    if connection.in_transaction:
        raise RuntimeError("Storage requires a connection with no active transaction.")
    if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("Foreign key enforcement must be enabled.")

    # Reject invalid fingerprints and normalize hexadecimal capitalization
    source_sha256 = source_sha256.lower()
    if len(source_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in source_sha256
    ):
        raise ValueError("Expected a valid SHA-256 fingerprint.")

    # Acquire the write lock before checking for duplicates to avoid races
    connection.execute("BEGIN IMMEDIATE")

    try:
        # Reuse an existing complete recording instead of inserting a duplicate
        recording_id = find_recording_by_sha256(connection, source_sha256)
        if recording_id is not None:
            verify_recording_storage(connection, recording_id)
            connection.commit()
            return recording_id

        # Verify the source indices and register the recording's parent records
        validate_storage_result(cleaning_result)
        metadata = cleaning_result.source_recording.metadata
        track_id = get_or_create_track(connection, metadata["track"])
        vehicle_id = get_or_create_vehicle(connection, metadata["vehicle"])

        # Insert the parent recording first, followed by its dependent tables
        recording_id = insert_recording(
            connection, cleaning_result, track_id, vehicle_id, source_sha256
        )
        insert_telemetry_samples(
            connection, recording_id, cleaning_result.telemetry_df
        )
        insert_sample_quality(
            connection, recording_id, cleaning_result.sample_quality
        )
        insert_removed_samples(
            connection, recording_id, cleaning_result.removed_source_samples
        )

        # Check the actual stored rows before committing the complete recording
        verify_recording_storage(connection, recording_id)
        connection.commit()
        return recording_id

    except BaseException:
        # Undo every change from this import, including new tracks and vehicles
        connection.rollback()
        raise


def import_ibt_recording(
    file_path: str | Path,
    database_path: str | Path = DEFAULT_DATABASE_PATH
) -> int:
    """Acquire, clean and permanently store an iRacing IBT recording."""

    # Validate the file before hashing it or creating a database
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Telemetry file not found: {file_path}")
    if file_path.suffix.lower() != ".ibt":
        raise ValueError(f"Unsupported telemetry file format: {file_path.suffix}")

    # Establish the source fingerprint and initialize the database
    source_sha256 = calculate_file_sha256(file_path)
    connection = connect_database(database_path)

    try:
        initialize_database(connection)

        # Avoid parsing and cleaning a file that has already been imported
        recording_id = find_recording_by_sha256(connection, source_sha256)
        if recording_id is not None:
            verify_recording_storage(connection, recording_id)
            return recording_id

        # Run the established acquisition and cleaning pipeline
        recording = parse_ibt(file_path)
        cleaning_result = clean_recording(recording)

        # Ensure that the source file has not changed while it was being processed
        if calculate_file_sha256(file_path) != source_sha256:
            raise RuntimeError("Source IBT file changed during import.")

        # Atomically store the recording; duplicate detection is checked again
        return store_cleaned_recording(connection, cleaning_result, source_sha256)

    finally:
        # Close the connection whether the import succeeds or fails
        connection.close()
