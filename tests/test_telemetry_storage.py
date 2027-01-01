import hashlib
import json
import numpy as np
import pandas as pd
import sqlite3
import pytest

from src.storage.telemetry_storage import (
    connect_database,
    initialize_database,
    to_sql_value,
    serialize_json,
    calculate_file_sha256,
    get_or_create_track,
    get_or_create_vehicle,
    find_recording_by_sha256,
    build_channel_schema,
    insert_recording,
    store_cleaned_recording,
    import_ibt_recording,
    verify_recording_storage
)
from src.storage import telemetry_storage
from src.acquisition.telemetry_recording import TelemetryRecording
from src.processing.telemetry_cleaner import clean_recording


def test_database_connection():
    """Verify that database connections are configured correctly."""

    # Establish a temporary database connection
    connection = connect_database(":memory:")

    try:
        # Verify that foreign key enforcement is enabled
        foreign_keys = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]

        assert foreign_keys == 1

    finally:
        connection.close()


def test_database_initialization(tmp_path):
    """Verify that a permanent database can be initialized."""

    # Establish a temporary database file location
    database_path = tmp_path / "storage" / "telemetry.sqlite3"

    # Connect to the temporary database
    connection = connect_database(database_path)

    try:
        # Initialize the database twice to verify repeatability
        initialize_database(connection)
        initialize_database(connection)

        # Verify that the database file exists
        assert database_path.is_file()

        # Retrieve the names of the created tables
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()

        table_names = {row["name"] for row in rows}

        # Verify that all six required tables were created
        assert table_names == {
            "tracks",
            "vehicles",
            "recordings",
            "telemetry_samples",
            "sample_quality",
            "removed_samples"
        }

    finally:
        connection.close()

def test_sql_value_conversion():
    """Verify conversion of numerical and missing values."""

    # Verify conversion into native Python types
    assert type(to_sql_value(np.int64(5))) is int
    assert type(to_sql_value(np.float64(23.5))) is float

    # Verify Boolean conversion
    assert to_sql_value(np.bool_(True)) == 1

    # Verify missing and non-finite value handling
    assert to_sql_value(pd.NA) is None
    assert to_sql_value(np.nan) is None
    assert to_sql_value(np.inf) is None


def test_json_serialization():
    """Verify serialization of nested numerical information."""

    # Create representative structured information
    data = {
        "sample_count": np.int64(100),
        "all_passed": np.bool_(True),
        "details": {
            "sample_interval": np.nan
        }
    }

    # Serialize and deserialize the information
    result = json.loads(serialize_json(data))

    # Verify that the values were preserved correctly
    assert result["sample_count"] == 100
    assert result["all_passed"] is True
    assert result["details"]["sample_interval"] is None


def test_file_fingerprint(tmp_path):
    """Verify fingerprint consistency and change detection."""

    # Create two files containing identical binary information
    first_file = tmp_path / "first.ibt"
    second_file = tmp_path / "second.ibt"

    first_file.write_bytes(b"telemetry data")
    second_file.write_bytes(b"telemetry data")

    # Establish the expected SHA-256 fingerprint
    expected_hash = hashlib.sha256(
        b"telemetry data"
    ).hexdigest()

    # Verify identical content produces identical fingerprints
    assert calculate_file_sha256(first_file) == expected_hash
    assert calculate_file_sha256(second_file) == expected_hash

    # Modify the second file and verify its fingerprint changes
    second_file.write_bytes(b"different telemetry data")

    assert calculate_file_sha256(second_file) != expected_hash

def test_track_storage():
    """Verify track insertion and duplicate prevention."""

    # Initialize a temporary database
    connection = connect_database(":memory:")

    try:
        initialize_database(connection)

        # Construct example track metadata
        track = {
            "source_track_id": 26,
            "track_name": "Lime Rock Park",
            "track_configuration": "Grand Prix",
            "track_length_m": 2478.0
        }

        # Insert the same track twice
        first_id = get_or_create_track(connection, track)
        second_id = get_or_create_track(connection, track)

        # Verify that both insertions return the same ID
        assert first_id == second_id

        # Verify that only one track record exists
        track_count = connection.execute(
            "SELECT COUNT(*) FROM tracks"
        ).fetchone()[0]

        assert track_count == 1

        # Verify that another configuration gets a different ID
        different_configuration = track.copy()
        different_configuration["track_configuration"] = "Classic"

        third_id = get_or_create_track(
            connection,
            different_configuration
        )

        assert third_id != first_id

    finally:
        connection.close()


def test_vehicle_storage():
    """Verify vehicle insertion and duplicate prevention."""

    # Initialize a temporary database
    connection = connect_database(":memory:")

    try:
        initialize_database(connection)

        # Construct example vehicle metadata
        vehicle = {
            "source_vehicle_id": 100,
            "source_vehicle_path": "toyotagr86",
            "vehicle_name": "Toyota GR86",
            "vehicle_class": "GR86"
        }

        # Insert the same vehicle twice
        first_id = get_or_create_vehicle(connection, vehicle)
        second_id = get_or_create_vehicle(connection, vehicle)

        # Verify that the existing vehicle ID is reused
        assert first_id == second_id

        # Verify that only one vehicle record exists
        vehicle_count = connection.execute(
            "SELECT COUNT(*) FROM vehicles"
        ).fetchone()[0]

        assert vehicle_count == 1

    finally:
        connection.close()

@pytest.fixture
def sample_cleaning_result():
    """Create representative cleaned telemetry for storage tests."""

    # Create telemetry containing a redundant sample
    telemetry_df = pd.DataFrame({
        "session_time": [0.0, 1 / 60, 1 / 60, 2 / 60],
        "throttle": [0.4, 0.6, 0.6, np.nan],
        "gear": [1, 2, 2, 2],
        "on_pit_road": [False, False, False, False]
    })

    # Construct a standardized telemetry recording
    recording = TelemetryRecording(
        telemetry_df=telemetry_df,
        metadata={
            "simulator": "iRacing",
            "source_file_name": "test.ibt",
            "track": {
                "track_name": "Lime Rock Park",
                "track_configuration": "Grand Prix",
                "source_track_id": 353,
                "track_length_m": 2336.0
            },
            "vehicle": {
                "vehicle_name": "Toyota GR86",
                "source_vehicle_id": 160
            },
            "session": {
                "session_number": 0,
                "session_type": "Practice"
            }
        },
        channel_units={
            "session_time": "s",
            "throttle": "fraction",
            "gear": "gear_index",
            "on_pit_road": "bool"
        },
        quality_report={
            "checks": {},
            "all_passed": False,
            "recording_duration": 2 / 60,
            "missing_optional_channels": [],
            "range_checked_channels": ["throttle", "gear"]
        }
    )

    # Return the output of the actual cleaning pipeline
    return clean_recording(recording)

def test_recording_storage(sample_cleaning_result):
    """Verify recording insertion and duplicate detection."""

    # Initialize a temporary database
    connection = connect_database(":memory:")

    try:
        initialize_database(connection)

        # Retrieve the representative metadata
        metadata = sample_cleaning_result.source_recording.metadata

        # Register the associated track and vehicle
        track_id = get_or_create_track(
            connection, metadata["track"]
        )

        vehicle_id = get_or_create_vehicle(
            connection, metadata["vehicle"]
        )

        # Generate a representative file fingerprint
        source_sha256 = hashlib.sha256(b"test telemetry").hexdigest()

        # Verify that the recording does not exist yet
        assert find_recording_by_sha256(
            connection, source_sha256
        ) is None

        # Insert the recording
        recording_id = insert_recording(
            connection,
            sample_cleaning_result,
            track_id,
            vehicle_id,
            source_sha256
        )

        # Verify that duplicate detection finds the stored ID
        assert find_recording_by_sha256(
            connection, source_sha256
        ) == recording_id

        # Retrieve the inserted recording
        row = connection.execute(
            "SELECT * FROM recordings WHERE recording_id = ?",
            (recording_id,)
        ).fetchone()

        # Verify the stored relationships and sample counts
        assert row["track_id"] == track_id
        assert row["vehicle_id"] == vehicle_id
        assert row["source_sample_count"] == 4
        assert row["retained_sample_count"] == 3
        assert row["removed_sample_count"] == 1

        # Verify preservation of the channel schema
        assert json.loads(row["channel_schema_json"]) == (
            build_channel_schema(sample_cleaning_result)
        )

        # Verify that SQLite rejects a duplicate recording
        with pytest.raises(sqlite3.IntegrityError):
            insert_recording(
                connection,
                sample_cleaning_result,
                track_id,
                vehicle_id,
                source_sha256
            )

    finally:
        connection.close()


def test_complete_storage_and_persistence(tmp_path, sample_cleaning_result):
    """Verify complete storage, source indices, missing values and persistence."""

    database_path = tmp_path / "telemetry.sqlite3"
    fingerprint = hashlib.sha256(b"complete recording").hexdigest()
    connection = connect_database(database_path)

    try:
        initialize_database(connection)
        recording_id = store_cleaned_recording(
            connection, sample_cleaning_result, fingerprint
        )
        assert not connection.in_transaction
    finally:
        connection.close()

    # Reopen the database to confirm the transaction was permanently committed
    connection = connect_database(database_path)
    try:
        verify_recording_storage(connection, recording_id)
        rows = connection.execute(
            """
            SELECT source_sample, session_time, throttle, gear,
                   on_pit_road, vehicle_speed, typeof(gear) AS gear_type
            FROM telemetry_samples
            WHERE recording_id = ? ORDER BY source_sample
            """,
            (recording_id,)
        ).fetchall()

        # The redundant sample retains its original index in removal history
        assert [row["source_sample"] for row in rows] == [0, 1, 3]
        assert [row["throttle"] for row in rows] == [0.4, 0.6, None]
        assert [row["gear"] for row in rows] == [1, 2, 2]
        assert all(row["gear_type"] == "integer" for row in rows)
        assert all(row["on_pit_road"] == 0 for row in rows)
        assert all(row["vehicle_speed"] is None for row in rows)

        # Verify each quality record against the actual cleaning output
        quality_rows = connection.execute(
            "SELECT * FROM sample_quality WHERE recording_id = ? ORDER BY source_sample",
            (recording_id,)
        ).fetchall()
        assert [row["source_sample"] for row in quality_rows] == [0, 1, 3]
        for row in quality_rows:
            source_quality = sample_cleaning_result.sample_quality.loc[row["source_sample"]]
            for column in ("segment_id", "eligible_for_analysis", "acquisition_gap"):
                assert row[column] == to_sql_value(source_quality[column])
            details = source_quality.drop(
                ["segment_id", "eligible_for_analysis", "acquisition_gap"]
            ).to_dict()
            assert json.loads(row["quality_details_json"]) == json.loads(
                serialize_json(details)
            )

        assert quality_rows[-1]["eligible_for_analysis"] == 0
        assert json.loads(quality_rows[-1]["quality_details_json"])["invalid_measurement"] is True

        removed = connection.execute(
            "SELECT source_sample, reason FROM removed_samples WHERE recording_id = ?",
            (recording_id,)
        ).fetchall()
        assert [tuple(row) for row in removed] == [(2, "redundant_sample")]
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

        # Verify preserved metadata, channel order, units and reports
        row = connection.execute(
            "SELECT * FROM recordings WHERE recording_id = ?", (recording_id,)
        ).fetchone()
        assert json.loads(row["metadata_json"]) == sample_cleaning_result.source_recording.metadata
        assert json.loads(row["channel_schema_json"]) == build_channel_schema(sample_cleaning_result)
        assert json.loads(row["source_quality_report_json"]) == json.loads(
            serialize_json(sample_cleaning_result.source_recording.quality_report)
        )
        assert json.loads(row["cleaning_report_json"]) == json.loads(
            serialize_json(sample_cleaning_result.cleaning_report)
        )
    finally:
        connection.close()


def test_complete_storage_duplicate_and_distinct_recordings(sample_cleaning_result):
    """Verify duplicate file prevention and reuse of track and vehicle IDs."""

    connection = connect_database(":memory:")
    try:
        initialize_database(connection)
        first_hash = hashlib.sha256(b"first recording").hexdigest()
        second_hash = hashlib.sha256(b"second recording").hexdigest()

        first_id = store_cleaned_recording(connection, sample_cleaning_result, first_hash)
        assert store_cleaned_recording(connection, sample_cleaning_result, first_hash) == first_id
        assert store_cleaned_recording(connection, sample_cleaning_result, first_hash.upper()) == first_id
        second_id = store_cleaned_recording(connection, sample_cleaning_result, second_hash)
        assert second_id != first_id

        # Different recordings can share the same track, vehicle and sample indices
        assert connection.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM tracks").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM vehicles").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM telemetry_samples").fetchone()[0] == 6
        assert connection.execute("SELECT COUNT(*) FROM sample_quality").fetchone()[0] == 6
        assert connection.execute("SELECT COUNT(*) FROM removed_samples").fetchone()[0] == 2
        assert not connection.in_transaction
    finally:
        connection.close()


def test_storage_rolls_back_partial_import(sample_cleaning_result):
    """Force a failure after metadata and telemetry were inserted."""

    connection = connect_database(":memory:")
    try:
        initialize_database(connection)
        # A temporary trigger simulates a database failure during quality insertion
        connection.executescript(
            """
            CREATE TEMP TRIGGER fail_quality_insert
            BEFORE INSERT ON sample_quality
            WHEN NEW.source_sample = 1
            BEGIN
                SELECT RAISE(ABORT, 'forced quality failure');
            END;
            """
        )
        fingerprint = hashlib.sha256(b"failed recording").hexdigest()

        with pytest.raises(sqlite3.IntegrityError, match="forced quality failure"):
            store_cleaned_recording(connection, sample_cleaning_result, fingerprint)

        # All related inserts, including track and vehicle registration, are undone
        for table in (
            "tracks", "vehicles", "recordings", "telemetry_samples",
            "sample_quality", "removed_samples"
        ):
            assert connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert not connection.in_transaction

        # The same recording can be successfully retried after the failure is resolved
        connection.execute("DROP TRIGGER fail_quality_insert")
        recording_id = store_cleaned_recording(connection, sample_cleaning_result, fingerprint)
        verify_recording_storage(connection, recording_id)
    finally:
        connection.close()


def test_storage_rejects_invalid_source_partition(sample_cleaning_result):
    """Reject overlap between retained and removed source indices."""

    connection = connect_database(":memory:")
    try:
        initialize_database(connection)
        sample_cleaning_result.removed_source_samples = [0]  # Already retained
        with pytest.raises(ValueError, match="partition the source"):
            store_cleaned_recording(
                connection, sample_cleaning_result, hashlib.sha256(b"overlap").hexdigest()
            )
        assert connection.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] == 0
        assert not connection.in_transaction
    finally:
        connection.close()


def test_storage_rejects_unknown_channels(sample_cleaning_result):
    """Prevent silently dropping a measurement not supported by SQL."""

    connection = connect_database(":memory:")
    try:
        initialize_database(connection)
        sample_cleaning_result.telemetry_df["unknown_channel"] = 1.0
        sample_cleaning_result.source_recording.channel_units["unknown_channel"] = "unit"
        with pytest.raises(ValueError, match="storage schema"):
            store_cleaned_recording(
                connection, sample_cleaning_result, hashlib.sha256(b"unknown").hexdigest()
            )
        assert connection.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM tracks").fetchone()[0] == 0
    finally:
        connection.close()


def test_import_ibt_recording_duplicate_file(tmp_path, monkeypatch, sample_cleaning_result):
    """Verify the complete import entry point and renamed-file detection."""

    original = tmp_path / "test.ibt"
    renamed = tmp_path / "renamed.ibt"
    database_path = tmp_path / "telemetry.sqlite3"
    original.write_bytes(b"representative IBT content")
    renamed.write_bytes(original.read_bytes())
    calls = []

    # Substitute a synthetic recording so the test does not require a real IBT file
    def fake_parse(file_path):
        calls.append(file_path)
        return sample_cleaning_result.source_recording

    monkeypatch.setattr(telemetry_storage, "parse_ibt", fake_parse)
    first_id = import_ibt_recording(original, database_path)
    second_id = import_ibt_recording(renamed, database_path)
    assert first_id == second_id
    assert calls == [original]  # The duplicate is detected before parsing

    connection = connect_database(database_path)
    try:
        verify_recording_storage(connection, first_id)
        assert connection.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] == 1
    finally:
        connection.close()


def test_import_rejects_file_changed_during_processing(tmp_path, monkeypatch, sample_cleaning_result):
    """Prevent associating stored telemetry with a stale file fingerprint."""

    source = tmp_path / "test.ibt"
    source.write_bytes(b"original IBT content")
    database_path = tmp_path / "telemetry.sqlite3"

    def fake_parse(file_path):
        file_path.write_bytes(b"changed IBT content")
        return sample_cleaning_result.source_recording

    monkeypatch.setattr(telemetry_storage, "parse_ibt", fake_parse)
    with pytest.raises(RuntimeError, match="changed during import"):
        import_ibt_recording(source, database_path)

    connection = connect_database(database_path)
    try:
        assert connection.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] == 0
    finally:
        connection.close()
