from pathlib import Path
import irsdk
import pandas as pd
import numpy as np
from pprint import pprint
from src.acquisition.telemetry_recording import TelemetryRecording

##########################
## Telemetry Extraction ##
##########################

# Locate the project's root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2] # Determines where the project is stored automatically

# Locate the raw telemetry directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Define the directory for processed telemetry files
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

##########################################
## Defining Required Telemetry Channels ##
##########################################

# Minimum channles required for core driver performance analysis
IRACING_CHANNEL_MAP = {
    #Timing and track position
    "SessionTime": "session_time",
    "Lap": "lap_number",
    "LapDist": "lap_distance",
    "LapDistPct": "lap_progress",
    "LapLastLapTime": "last_lap_time",
    # Driver inputs
    "Throttle": "throttle",
    "Brake": "brake",
    "SteeringWheelAngle": "steering_wheel_angle",
    #Vehicle performance
    "Speed": "vehicle_speed",
    "RPM": "engine_speed",
    "Gear": "gear",
    # Lap classification
    "OnPitRoad": "on_pit_road",
    "PlayerCarMyIncidentCount": "driver_incident_count"
}

# Define the application's standardized engineering units
STANDARDIZED_CHANNEL_UNITS = {  
    #Timint and track position
    "session_time": "s",
    "lap_number": "count",
    "lap_distance": "m",
    "lap_progress": "fraction",
    "last_lap_time": "s",

    # Driver inputs
    "throttle": "fraction",
    "brake": "fraction",
    "steering_wheel_angle": "rad",

    # Vehicle performance
    "vehicle_speed": "m/s",
    "engine_speed": "rpm",
    "gear": "gear_index",

    # Lap classification
    "on_pit_road": "bool",
    "driver_incident_count": "count"
}

# Define the engineering units of incoming iRacing measurements
# Keys correspond to channel names after channel name standardization
IRACING_SOURCE_UNITS = {
    "session_time": "s",
    "lap_number": "count",
    "lap_distance": "m",
    "lap_progress": "fraction",
    "last_lap_time": "s",

    "throttle": "fraction",
    "brake": "fraction",
    "steering_wheel_angle": "rad",

    "vehicle_speed": "m/s",
    "engine_speed": "rpm",
    "gear": "gear_index",

    "on_pit_road": "bool",
    "driver_incident_count": "count"
}

# Define supported engineering unit conversion factors
UNIT_CONVERSION_FACTORS = {
    # Vehicle speed conversions
     ("km/h", "m/s"): 1 / 3.6,
    ("mph", "m/s"): 0.44704,

    # Angular measurement conversions
    ("deg", "rad"): np.pi / 180,

    # Percentage conversions
    ("percent", "fraction"): 0.01,

    # Time conversions
    ("ms", "s"): 0.001,

    # Engine speed conversions
    ("rad/s", "rpm"): 60 / (2 * np.pi),

    # Distance conversion
    ("km", "m"): 1000.0,
    ("mi", "m"): 1609.344
    }
# Retrive the native iRacing channel names
IRACING_SUPPORTED_CHANNELS = list(IRACING_CHANNEL_MAP.keys())

# Retrive the standardized telemetry channel names
STANDARDIZED_CHANNELS = list(IRACING_CHANNEL_MAP.values())
# Define the standardized channels required for core performance analysis
REQUIRED_STANDARDIZED_CHANNELS = [
    "session_time",
    "lap_number",
    "lap_distance",
    "lap_progress",
    "throttle",
    "brake",
    "steering_wheel_angle",
    "vehicle_speed",
    "gear"
]

# Define channels that support additional engineering analyses
OPTIONAL_STANDARDIZED_CHANNELS = [
    "last_lap_time",
    "engine_speed",
    
    "on_pit_road",
    "driver_incident_count"
]

# Identify the native iRacing channels required for core analysis
IRACING_REQUIRED_CHANNELS = [
    native_name
    for native_name, standardized_name in IRACING_CHANNEL_MAP.items()
    if standardized_name in REQUIRED_STANDARDIZED_CHANNELS
]

# Identify the native iRacing channles supporting additional analysis
IRACING_OPTIONAL_CHANNELS = [
    native_name
    for native_name, standardized_name in IRACING_CHANNEL_MAP.items()
    if standardized_name in OPTIONAL_STANDARDIZED_CHANNELS
]

def validate_channel_schema(
        channel_names, 
        required_channels,
        supported_channels
):
    """Validate the required channels, supported channels and channel order."""

    # Conver the supplied channel collection into a list
    channel_names = list(channel_names)

    # Identify missing required channels
    missing_channels = [
        channel 
        for channel in required_channels
        if channel not in channel_names
    ]

    if missing_channels:
        raise RuntimeError(
            f"Required channels missing: {missing_channels}"
        )

    # Identify unsupported channels
    unsupported_channels = [
        channel
        for channel in channel_names
        if channel not in supported_channels
    ]

    if unsupported_channels:
        raise RuntimeError(
            f"Unsupported channels detected: {unsupported_channels}"
        )

    # Verify that channel names are unique
    if len(channel_names) != len(set(channel_names)):
        raise RuntimeError("Duplicate channel names detected.")

    # Determine the expected order of available channels
    expceted_channels = [
        channel 
        for channel in supported_channels
        if channel in channel_names
    ]

    # Verify that the expected channel order is preserved
    if channel_names != expceted_channels:
        raise RuntimeError("Telemetry channel order mismatch")

    return channel_names                                                        
    
def normalize_telemetry_units(telemetry_df, source_units):
    """Convert telemetry measurements to standardized engineering units."""
# Validate the available standardized telemetry channel schema
    available_channels = validate_channel_schema(
        telemetry_df.columns,
        REQUIRED_STANDARDIZED_CHANNELS,
        STANDARDIZED_CHANNELS
    )

    # Verify that source units exist for every available measurement
    missing_source_units = [
        channel 
        for channel in available_channels
        if channel not in source_units
    ]

    if missing_source_units:
        raise RuntimeError(
            f"Source unit definitions missing: {missing_source_units}"
        )

    # Verify that source unit definitions use supported channel names
    if not set(source_units).issubset(STANDARDIZED_CHANNELS):
        raise RuntimeError(
            "Source unit definijtions contain unsupported channels."
        )
    # Verify that all target engineering units are defined
    if set(STANDARDIZED_CHANNEL_UNITS) != set(STANDARDIZED_CHANNELS):
        raise RuntimeError(
            "Standardized engineering unit definitions are incomplete"
        )

    # Create a separate DataFrame for unit normalization
    normalized_df = telemetry_df.copy()

    # Display the engineering unit normalization results
    print("\nTelemetry engineering unit normalization:")
    print("-" * 60)
    # Normalize the engineering units of available telemetry channels
    for channel in available_channels:

        # Retrieve the original and target units
        source_unit = source_units[channel]
        target_unit = STANDARDIZED_CHANNEL_UNITS[channel]

        # Skip conversion if the measurement is already standardized
        if source_unit == target_unit:
            print(f"[PASS] {channel}: {target_unit} - No conversion required")
            continue

        # Construct the unit conversion lookup key
        conversion_key = (source_unit, target_unit)

        # Verify that the required conversion is supported
        if conversion_key not in UNIT_CONVERSION_FACTORS:
            raise RuntimeError(
                f"Unsupported unit conversion for {channel}: "
                f"{source_unit} -> {target_unit}"
            )

        # Retrieve the required conversion factor
        conversion_factor = UNIT_CONVERSION_FACTORS[conversion_key]

        # Convert the entire telemetry channel
        normalized_df[channel] = (
            normalized_df[channel] * conversion_factor
        )

        print(
            f"[PASS] {channel}: "
            f"{source_unit} -> {target_unit}"
        )
        

    # Verify that unit normalization preserved the DataFrame dimensions
    if normalized_df.shape != telemetry_df.shape:
        raise RuntimeError(
            "DataFrame dimensions changed during unit normalization"
        )

    # Verify that channel names and sample indexes were preserved
    if not normalized_df.columns.equals(telemetry_df.columns):
        raise RuntimeError(
            "Channel names changed during unit normalization"
        )

    if not normalized_df.index.equals(telemetry_df.index):
        raise RuntimeError(
            "Sample indexes changed during unit normalization."
        )

    print("-" * 60)
    print("Telemetry engineering unit normalization: PASSED")

    return normalized_df
    
#############################
## File discovery function ##
#############################

def discover_ibt_files(raw_data_dir):
    """Discover available IBT telemetry files."""

    # Find and sort all IBT telemetry files
    ibt_files = sorted(raw_data_dir.glob("*.ibt"))

    # Verify that at least one telemetry file exists
    if not ibt_files:
        raise FileNotFoundError(
            "No IBT telemetry fiels found in the raw data directory."
        )

    # Deisplay file discovery results
    print("Telemetry directory:", raw_data_dir)
    print("Number of IBT files:", len(ibt_files))
    for file in ibt_files:
        print("Found:", file.name)
    return ibt_files

#################################
## Channel validation function ##
#################################

def validate_ibt_channels(ibt):
    """Discover and validate required iRacing telemetry channells."""
    
    ##############################################
    ## Discovering Available Telemetry Channels ##
    ##############################################

    # Retrieve all available telemetry channel names
    channel_names = ibt.var_headers_names

    #Verify that telemetry channels were retrieved
    if not channel_names:
        raise RuntimeError(
            "No telemetry channels could be retrieved."
        )

    # Display the number of available channels
    print("\nNumber of telemetry channels:", len(channel_names))

    # Display each channel with its corresponding list number
    for index, channel in enumerate(sorted(channel_names), start=1):
        print(f"{index:03d}. {channel}")

    print("=" * 50)

    # Create lists to store missing and available channels
    missing_required_channels = []
    missing_optional_channels = []

    print("\nRequired channel validation")
    print("-" * 50)

    # Validate each required native iRacing channel
    for channel in IRACING_REQUIRED_CHANNELS:
        if channel in channel_names:
            print(f"[PASS] {channel}")
        else:
            print(f"[FAIL] {channel}")
            missing_required_channels.append(channel)

    print("-" * 50)

    # Stop execution if required telemetry channels are unavailable
    if missing_required_channels:
        raise RuntimeError(
            f"Required telemetry channels missing: "
            f"{missing_required_channels}"
        )

    print("\nOptional channel validation: ")
    print("-" * 50)

    # Identify missing optional telemestry channels
    for channel in IRACING_OPTIONAL_CHANNELS:
        if channel in channel_names:
            print(f"[PASS] {channel}")
        else:
            print(f"[WARNING] {channel} unavailable")
            missing_optional_channels.append(channel)
    print("-" * 50)

    # Select supported channels that exist in the telemetry recording
    selected_channels = [
        channel
        for channel in IRACING_CHANNEL_MAP
        if channel in channel_names
    ]

    # Display the channel validation summary
    print("\nChannel validation summary:")
    print("=" * 50)
    print("Required channels:", len(IRACING_REQUIRED_CHANNELS))
    print("Missing required channels:", len(missing_required_channels))
    print("Optional channels:", len(IRACING_OPTIONAL_CHANNELS))
    print("Missing optional channels:", len(missing_optional_channels))
    print("Selected channels:", len(selected_channels))
    print("=" * 50)
    print("Channel discovery and validation: PASSED")

    return selected_channels

def extract_telemetry(ibt, selected_channels):
    """Extract required telemetry measurements and verify sample alightment."""
    ############################################
    ## Extracting Required Telemetry Channels ##
    ############################################

    # Create an empty dictionary to store telemetry measurements
    telemetry_data = {}

    print("\nExtracting selected telemetry channels:")
    print("=" * 50)

    # Extract measurements from each required channel
    for channel in selected_channels:
        # Retrieve all recorded measurements for the current channel
        channel_data = ibt.get_all(channel)
        # Verify that measurements were succesfully retrieved
        if channel_data is None or len(channel_data) == 0:
            raise RuntimeError(
                f"No measurements retrieved for channel: {channel}"
            )
        # Store the measurements in teh telemetry dictionary
        telemetry_data[channel] = channel_data
        # Display the extraction results
        print(f"[PASS] {channel} - {len(channel_data)} samples")
    print("=" * 50)
    ##################################
    ## Extracting Telemetry Preview ##
    ##################################

    # Retrieve extracted speed measurements from the dictionary
    speed_data = telemetry_data["Speed"] 

    # Display basic information about the extracted data
    print("\nInitial telemetry preview:")
    print("Data type:", type(speed_data)) 
    print("Number of speed samples:", len(speed_data))

    # Display the first 10 recorded speed measurements 
    print("First 10 speed samples:", speed_data[:10])

    ##########################################
    ## Verifying Telemetry Sample Alignment ##
    ##########################################
    
    # Use the session time channel as the reference sample count for alignment verification
    sample_count = len(telemetry_data["SessionTime"])

    print("\nTelemetry sample count validation:")
    print("-" * 50)

    # Check that every channel contains the same number of samples
    for channel, measurement in telemetry_data.items():
        # Determine the number of samples in the current channel
        channel_sample_count = len(measurement)
        # Verify that teh sample count mathces the reference
        if channel_sample_count != sample_count:
            raise RuntimeError(
                f"Sample count mismatch for {channel}: "
                f"Expected {sample_count}, "
                f"Received {channel_sample_count}"
            )
        print(f"[PASS] {channel}: {channel_sample_count} samples")
    print("-" * 50)
    print("Telemetry sample count validation: PASSED")

    ##################################
    ## Telemetry Extraction Summary ##
    ##################################

    # Determine the number of extracted telemetry channels
    extracted_channel_count = len(telemetry_data)

    # Calculate the total number of extracted scalar measurements
    total_measurements = extracted_channel_count * sample_count

    # Display the final extraction summary
    print("\nTelemetry Extraction Summary")
    print("=" * 50)
    print("Extracted channels:", extracted_channel_count)
    print("Samples per channel:", sample_count)
    print("Total measurements:", total_measurements)
    print("=" * 50)
    print("\nTelemetry extraction: PASSED")

    return telemetry_data

def build_telemetry_dataframe(telemetry_data):
    """Construct and verify a DataFrame from extracted telemetry measurements."""

    # Validate the extracted native telemetry channel schema
    expected_channels = validate_channel_schema(
        telemetry_data.keys(),
        IRACING_REQUIRED_CHANNELS,
        IRACING_SUPPORTED_CHANNELS
    )

    # Determine the expected Dataframe dimensions
    sample_count = len(telemetry_data["SessionTime"])
    expected_channel_count = len(expected_channels)
    total_measurements = sample_count * expected_channel_count

    ######################################
    ## Constructing Telemetry Dataframe ##
    ######################################

    # Convert the telemetry dictionary into a Pandas DataFrame
    telemetry_df = pd.DataFrame(telemetry_data) # Putting the existing dictionary into the new DataFrame

    # Confirm that the DataFrame was constructed
    print("\nTelemetry DataFrame constructed successfully.")
    
    # Display the resulting data structure
    print("Data structure:", type(telemetry_df))

    #####################################
    ## Inspecting DataFrame Dimensions ##
    #####################################

    # Retrieve the number of rows and columns through tuple unpacking
    row_count, column_count = telemetry_df.shape

    # Determine the total number of DataFrame elements
    element_count = telemetry_df.size

    # Display the DataFrame dimensions
    print("\nTelemetry DataFrame Dimensions")
    print("=" * 50)
    print("Number of rows:", row_count)
    print("Number of columns:", column_count)
    print("Total elements:", element_count)
    print("DataFrame shape:", telemetry_df.shape)
    print("=" * 50)

    ####################################
    ## Inspecting Telemetry DataFrame ##
    ####################################

    # Display the first five recorded telemetry samples
    print("\nFirst five telemetry samples:")
    print(telemetry_df.head())

    # Display the final five recorded telemetry samples
    print("\nLast five telemetry samples:")
    print(telemetry_df.tail())

    #####################################
    ## Inspecting Telemetry Data Types ##
    #####################################

    # Display the inferred data type of each telemetry channel
    print("\nTelemetry Channel Data Types:")
    print("=" * 50)
    print(telemetry_df.dtypes)
    print("=" * 50)
    # Display the DataFrame structure, non-null counts and memory usage
    print("\nTelemetry DataFrame Information")
    telemetry_df.info()

    #######################################
    ## Validating DataFrame Construction ##
    #######################################
    
    print("\nDataFrame Construction Validation:")
    print("=" * 50)

    #Verify that all recorded telemetry samples were preserved
    if len(telemetry_df) != sample_count:
        raise RuntimeError(
            f"Row count mismatch: expected {sample_count}, "
            f"received {len(telemetry_df)}"
        )
    print("[PASS] Row count")

    # Verify that every requried telemetry channel was preserved
    if telemetry_df.shape[1] != expected_channel_count:
        raise RuntimeError(
            f"Column count mismatch: expected {expected_channel_count}, "
            f"received {telemetry_df.shape[1]}"
        )
    print("[PASS] Column count")

    # Verify that the total number of measurement cells was preserved
    if telemetry_df.size != total_measurements:
        raise RuntimeError("DataFrame element count mismatch.")
    print("[PASS] Total element count")

    # Verify that the channel names and order were preserved
    if telemetry_df.columns.tolist() != expected_channels:
        raise RuntimeError("DataFrame channel names or order mismatch.")
    print("[PASS] Channel names and order")

    #Verify that every original telemetry measurement was preserved
    for channel in expected_channels:

        # Construct a reference Series from the original measurements
        original_series = pd.Series(telemetry_data[channel])

        # Compare the DataFrame column with the original measurements
        if not telemetry_df[channel].equals(original_series):
            raise RuntimeError(
                f"Measurement mismatch detected in {channel}"
            )
    print("[PASS] Original measurements preserved")
    print("=" * 50)
    print("\nDataFrame construction and validation: PASSED")

    return telemetry_df

def read_ibt(file_path):
    """Read an iRacing IBT file and return a validated telemetry DataFrame."""

    # Convert teh supplied file path into a path object
    file_path = Path(file_path)

    # Verify that the telemetry file exists
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Telemetry file not found: {file_path}"
        )

    # Create the iRacing binary telemetry reader
    ibt = irsdk.IBT()

    try:
        # Open the telemetry file
        ibt.open(str(file_path))
        print("IBT telemetry file opened successfully.")

        # Validate the available telemetry channels
        selected_channels = validate_ibt_channels(ibt)

        # Extract measurements from the selected telemetry channels
        telemetry_data = extract_telemetry(
            ibt,
            selected_channels
        )

        # Construct the validated telemetry DataFrame
        telemetry_df = build_telemetry_dataframe(telemetry_data)

        return telemetry_df

    finally:

        # Release the telemetry file and associated resources
        ibt.close()
        print("\nIBT telemetry reader resources released.")

def read_ibt_session_info(file_path):
    """Retrieve structured session information from an iRacing IBT file."""

    # Convert the supplied file path into a Path object
    file_path = Path(file_path)

    # Verify tha tthe telemetry file exists
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Telemetry file not found: {file_path}"
        )

    # Create an iRacing session information reader
    session_reader = irsdk.IRSDK()

    try:
        # opern the recorded IBT file for session information access
        if not session_reader.startup(test_file=str(file_path)):
            raise RuntimeError(
                "Unable to initialize the session information reader."
            )

        # Retrieve the main session information sections
        session_info = {
            "WeekendInfo": session_reader["WeekendInfo"],
            "DriverInfo": session_reader["DriverInfo"],
            "SessionInfo": session_reader["SessionInfo"]
        }

        # Verify that session information was retrieved
        for section, data in session_info.items():
            if not isinstance(data, dict) or not data:
                raise RuntimeError(
                    f"Unable to retrieve session information: {section}"
                )

        # Return the retrieved session information
        return session_info

    finally:
        # Release the session information reader resources
        session_reader.shutdown()

def extract_track_info(session_info):
    """Extract track informoation from iRacing session MetaData."""

    # Retrieve the weekend information dictionary
    weekend_info = session_info["WeekendInfo"]

    # Construct a standardized track information dictionary
    track_info = {
        "track_name": weekend_info.get("TrackDisplayName"),
        "track_configuration": weekend_info.get("TrackConfigName"),
        "source_track_id": weekend_info.get("TrackID"),
        "track_length_raw": weekend_info.get("TrackLength")
    }

    # Verify that the track name was retrieved
    if not track_info["track_name"]:
        raise RuntimeError(
            "Unable to retrieve the track name."
        )
    return track_info

def extract_vehicle_info(session_info):
    """Extract the player's vehicle information"""

    # Retrieve the driver information dictionary
    driver_info = session_info["DriverInfo"]

    # Retrieve the player's car index and list of drivers
    player_car_idx = driver_info.get("DriverCarIdx")
    drivers = driver_info.get("Drivers")

    # Verify that player identification information exists
    if player_car_idx is None or not isinstance(drivers, list):
        raise RuntimeError(
            "Unable to retrieve player identification information."
        )

    # Locate teh player's entry in the driver list
    player_driver = None
    for driver in drivers:
        if driver.get("CarIdx") == player_car_idx:
            player_driver = driver
            break

    # Verify that the player's entry was found
    if player_driver is None: 
        raise RuntimeError(
            "Unable to identify the player's vehicle."
        )

    # Construct the standardized vehicle information dictionary
    vehicle_info = {
        "vehicle_name": player_driver.get("CarScreenName"),
        "source_vehicle_id": player_driver.get("CarID"),
        "source_vehicle_path": player_driver.get("CarPath"),
        "vehicle_class": player_driver.get("CarClassShortName") or None
    }

    # Verify that the vehicle name was retrieved
    if not vehicle_info["vehicle_name"]:
        raise RuntimeError(
            "Unable to retrieve the vehicle name"
        )

    return vehicle_info

def read_ibt_session_number(file_path):
    """Identify the session number associated with the recording."""

    # Create the iRacing binary telemetry reader
    ibt = irsdk.IBT()

    try:
        # Open the telemetry file
        ibt.open(str(file_path))

        # Retrive the recorded session numbers
        session_numbers = ibt.get_all("SessionNum")

        # Verify that session numbers were retrieved
        if session_numbers is None or len(session_numbers) == 0:
            raise RuntimeError(
                "Unable to retrieve recorded session numbers."
            )

        # Identify the unique session numbers
        unique_session_numbers = set(session_numbers)

        # Verify that teh recording contains only one session
        if len(unique_session_numbers) != 1:
            raise RuntimeError(
                "Multiple session numbers detected in the recording."
            )

        # Retrun the recorded session number
        return session_numbers[0]

    finally:
        # Release telemetry file resources
        ibt.close()

def extract_session_info(session_info, recorded_session_number):
    """Extract metadata for the recorded telemetry session."""

    # Retrieve teh event and session information
    weekend_info = session_info["WeekendInfo"]
    session_details = session_info["SessionInfo"]

    # Retrieve the list of available sessions
    sessions = session_details.get("Sessions")

    # Verify that session information exists
    if not isinstance(sessions, list) or not sessions:
        raise RuntimeError(
            "No session information was retreived."
        )

    # Locate the recorded session
    selected_session = None

    for session in sessions:
        if session.get("SessionNum") == recorded_session_number:
            selected_session = session
            break

    # Verify that the recorded session was identified
    if selected_session is None:
        raise RuntimeError(
            "Unable to identify the recorded session."
        )

    # Construct the standardized session metadata
    session_metadata = {
        "session_number": recorded_session_number,
        "session_type": selected_session.get("SessionType"),
        "session_name": selected_session.get("SessionName"),
        "event_type": weekend_info.get("EventType"),
        "source_session_id": weekend_info.get("SessionID"),
        "source_subsession_id": weekend_info.get("SubSessionID")
    }

    # Verify that the session type was retrieved
    if not session_metadata["session_type"]:
        raise RuntimeError(
            "Unable to retrieve the session type."
        )

    return session_metadata

def normalize_track_length(track_length_raw):
    """convert the reported track length into meters"""

    # Return None if track length information is unavailable
    if track_length_raw is None:
        return None

    # Verify the exptected track length representation
    if not isinstance(track_length_raw, str):
        raise RuntimeError(
            "Invalid track length representation."
        )

    # Separate the numerical measurement from its unit
    length_parts = track_length_raw.strip().split()

    # Verify that both a measurement and unit exist
    if len(length_parts) != 2:
        raise RuntimeError(
            f"Invalid track length format: {track_length_raw}"
        )

    # Retrieve the numerical measurement and source unit
    length_value = float(length_parts[0])
    source_unit = length_parts[1].lower()

    # Convert the track length into meters when necessary
    if source_unit == "m":
        track_length_m = length_value
    else:
        conversion_key = (source_unit, "m")

        if conversion_key not in UNIT_CONVERSION_FACTORS:
            raise RuntimeError(
                f"Unsupported track length unit: {source_unit}"
            )

        track_length_m = (
            length_value * UNIT_CONVERSION_FACTORS[conversion_key]
        )

    # Verify that teh standardized track length is valid
    if not np.isfinite(track_length_m) or track_length_m <= 0:
        raise RuntimeError(
            "Invalid standardized track length."
        )

    return track_length_m

def build_ibt_metadata(file_path):
    """Construct standardized metadata for an iRacing recording."""

    # Convert the supplied file path into a Path object
    file_path = Path(file_path)

    # Retrieve the origianl iRacing session information
    session_info = read_ibt_session_info(file_path)

    # Extract and standardize the track information
    track_info = extract_track_info(session_info)
    track_info["track_length_m"] = normalize_track_length(
        track_info["track_length_raw"]
    )

    # Extract the player's vehicle information
    vehicle_info = extract_vehicle_info(session_info)

    # Identify and extract the recorded session information
    recorded_session_number = read_ibt_session_number(file_path)
    session_metadata = extract_session_info(
        session_info,
        recorded_session_number
    )

    # Construct the complete standardized metadata dictionary
    metadata = {
        "simulator": "iRacing",
        "source_file_name": file_path.name,
        "track": track_info,
        "vehicle": vehicle_info,
        "session": session_metadata
    }

    return metadata

def standardize_channel_names(telemetry_df):
    """Convert native iRacing channel names into standardized telemetry name."""

    # Validate the available native telemetry channel schema
    native_channels = validate_channel_schema(
        telemetry_df.columns,
        IRACING_REQUIRED_CHANNELS,
        IRACING_SUPPORTED_CHANNELS
    )

    # Determine the exptected standardized channel names
    expected_standardized_channels = [
        IRACING_CHANNEL_MAP[channel]
        for channel in native_channels
    ]
    # Verify that standardized channel anmes are unique
    if len(set(STANDARDIZED_CHANNELS)) != len(STANDARDIZED_CHANNELS):
        raise RuntimeError(
            "Duplicate standardized telemetry channel names detected."
        )

    # Rename the telemetry DataFrame columns
    standardized_df = telemetry_df.rename(
        columns=IRACING_CHANNEL_MAP
    )

    # Verify the resulting channel names and order
    if standardized_df.columns.tolist() != expected_standardized_channels:
        raise RuntimeError(
            "Telemetry channel standardization failed."
        )

    # Construct the reserve channel mapping
    reverse_channel_map = {
        standardized_name: native_name
        for native_name, standardized_name in IRACING_CHANNEL_MAP.items()
    }

    # Resotre the original channel names for verification
    restored_df = standardized_df.rename(
        columns=reverse_channel_map
    )

    # Verify that all telemetry measurements were preserved
    pd.testing.assert_frame_equal(
        telemetry_df,
        restored_df,
        check_dtype=True,
        check_exact=True
    )

    # Display the implemented channel mapping
    print("\nTelemetry channel standardization:")
    print("-" * 50)
    for native_name in native_channels:
        print(f"{native_name} -> {IRACING_CHANNEL_MAP[native_name]}")
    print("-" * 50)
    print("Channel standardization: PASSED")
    print("Original measurement preservation: PASSED")

    return standardized_df

def export_telemetry_csv(
        telemetry_df,
        selected_file,
        processed_data_dir
):
    """Export telemetry measurements and verify the resulting CSV files"""
    ################################
    ## Exporting Telemetry to CSV ##
    ################################

    # Create the processed telemetry directory if it does not exist
    processed_data_dir.mkdir(parents=True, exist_ok=True)

    # Generate the CSV output path using the origianl telemetry filename
    output_file = processed_data_dir / f"{selected_file.stem}.csv"

    # Display the location of the processed telemetry file
    print("\nTelemetry output directory:", processed_data_dir)
    print("Telemetry output file:", output_file)

    # Confirm that the output directory exists
    print("Output directory exists:", processed_data_dir.is_dir())

    # Export the validated telemetry DataFrame to CSV
    telemetry_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8",
        mode="w"
    )

    # Report successful completion of the CSV export
    print("\nTelemetry CSV export successful.")
    print("Exported telemetry file:", output_file)

    ##################################
    ## Verifying Exported Telemetry ##
    ##################################
    
    # Verify that the exported CSV file exists
    if not output_file.is_file():
        raise FileNotFoundError("Exported telemetry file was not found.")
    print("\n[PASS] Exported telemetry file exists")

    # Retrieve the exported file size in bytes
    file_size_bytes = output_file.stat().st_size

    # Verify that the exported file is not empty
    if file_size_bytes == 0:
        raise RuntimeError("Exported telemetry file is empty.")
    print("[PASS] Exported telemetry file is not empty")
    print(f"Exported file size: {file_size_bytes:,} bytes")

    # Read the exported CSV and reconstruct the telemetry DataFrame
    exported_df = pd.read_csv(
        output_file,
        encoding="utf-8"
    )
    print("[PASS] Exported telemetry successfully reloaded")

    # Verify that teh reconstructed DataFrame matches the original
    pd.testing.assert_frame_equal(
        telemetry_df,
        exported_df,
        check_dtype=True,
        check_exact=True
    )
    print("[PASS] Exported telemetry matches original DataFrame")

    # Display verified telemetry dimensions
    print("\nExported tleemetry verification summary:")
    print("Verified samples:", exported_df.shape[0])
    print("Verified channels:", exported_df.shape[1])
    print("Verified measurements:", exported_df.size)
    print("\n Telemetry CSV export and verification: PASSED")

    return output_file, file_size_bytes

def validate_telemetry_quality(telemetry_df):
    """Evaluate the engineering quality of recorded telemetry"""

    # Validate the available standardized telemetry channels
    available_channels = validate_channel_schema(
        telemetry_df.columns,
        REQUIRED_STANDARDIZED_CHANNELS,
        STANDARDIZED_CHANNELS
    )

    # Identify unavailable optional telemetry channels
    missing_optional_channels = [
        channel 
        for channel in OPTIONAL_STANDARDIZED_CHANNELS
        if channel not in available_channels
    ]

    # Display optional telemetry availabilty
    print("\nOptional telemetry availability:")
    print("-" * 50)

    if missing_optional_channels:
        for channel in missing_optional_channels:
            print(f"[UNAVAILABLE] {channel}")
    else:
        print("[PASS] All optional channels available")
    print("-" * 50)

    ######################################
    ## Engineering Telemetry Validation ##
    ######################################

    # Retrive the recorded session timestamps
    session_time = telemetry_df["session_time"]

    # Ensure enough timestamps exist to calculate sampling intervals
    if len(session_time) < 2:
        raise RuntimeError("Insufficient timestamps for timing analysis.")

    # Verify that every recorded timestamps is finite
    if not np.isfinite(session_time).all():
        raise RuntimeError("Invalid timestamps detected.")

    # Calculate the elapsed time between consecutive samples
    sample_intervals = session_time.diff().iloc[1:]

    # Count timestamp irregularities
    duplicate_timestamp_count = (sample_intervals == 0).sum()
    backward_timestamp_count = (sample_intervals < 0).sum()
    print("Duplicate timestamps:", duplicate_timestamp_count)
    print("Backward timestamps:", backward_timestamp_count)

    # Warm the user if timestamp irregularities are detected
    if (sample_intervals <= 0).any():
        print("[WARNING] Duplicate or out-of-order timestamps detected.")

        # Display the affected sampling intervals
        print(sample_intervals[sample_intervals <= 0].to_string())

    # Calculate the total elapsed time between the first and last samples
    recording_duration = session_time.iloc[-1] - session_time.iloc[0]

    # Calculate the effective average sampline frequency
    if recording_duration > 0 and backward_timestamp_count == 0:
        actual_sample_rate = len(sample_intervals) / recording_duration
    else:
        actual_sample_rate = np.nan
        print("[WARNING] Reliable smapling frequency could not be established.")

    # Display telemetry timing statistics
    print("\nTelemetry timing analysis")
    print("-" * 50)
    print("Recorded timestamps:", len(session_time))
    print("Sampling intervals:", len(sample_intervals))
    print(f"Recording duration: {recording_duration:.3f} s")
    print(f"Actual sampling frequency: {actual_sample_rate:.4f} Hz")
    print("-" * 50)

    ##################################
    ## Sampling Interval Statistics ##
    ##################################

    # Define nominal sampling frequency and period
    NOMINAL_SAMPLE_RATE_HZ = 60.0
    nominal_sample_interval = 1 / NOMINAL_SAMPLE_RATE_HZ

    # Calculate descriptive statistics for the sampling intervals
    mean_interval = sample_intervals.mean()
    min_interval = sample_intervals.min()
    max_interval = sample_intervals.max()
    std_interval = sample_intervals.std(ddof=0)

    # Defin the acceptable sampling interval deviation
    INTERVAL_TOLERANCE_FRACTION = 0.10
    interval_tolerance = (
        nominal_sample_interval * INTERVAL_TOLERANCE_FRACTION
    )

    # Calculate the absolute deviation from the nominal interval
    interval_deviation = (
        sample_intervals - nominal_sample_interval
    ).abs()

    # Identify intervals outside the acceptable tolerance
    irregular_intervals = interval_deviation > interval_tolerance

    # Count the number of irregular intervals
    irregular_interval_count = irregular_intervals.sum()

    # Calculate the percentage of irregular sampling intervals
    irregular_interval_percentage = (
        irregular_interval_count / len(sample_intervals)
    )*100

    # Define the threshold for potential acquisition gaps
    gap_threshold = 1.5 * nominal_sample_interval

    # Count intervals exceeding the gap threshold
    gap_count = (sample_intervals > gap_threshold).sum()

    # Display sampling interval statistics in milliseconds
    print("\nSampling interval analysis:")
    print("-" * 50)
    print(f"Nominal interval: {nominal_sample_interval * 1000:.4f} ms")
    print(f"Mean interval: {mean_interval * 1000:.4f} ms")
    print(f"Minimum interval: {min_interval * 1000:.4f} ms")
    print(f"Maximum interval: {max_interval * 1000:.4f} ms")
    print(f"Standard deviation: {std_interval * 1000:.4f} ms")
    print("Irregular intervals:", irregular_interval_count)
    print(f"Irregular interval percentage: {irregular_interval_percentage:.4f}%")
    print("Potential acquisition gaps:", gap_count)
    print("-" * 50)

    ########################################
    ## Missing and Non-finite Measurements ##
    ########################################

    # Identify missing telemetry measurements
    missing_mask = telemetry_df.isna()

    # Count missing measurements in each telemetry channel
    missing_counts = missing_mask.sum(axis=0)

    # Calculating the total number of missing measurements
    total_missing_measurements = missing_counts.sum()

    # Identify positive and negative infinite measurements
    infinite_mask = np.isinf(telemetry_df)

    # Count infinite measurements in each telemetry channel
    infinite_counts = infinite_mask.sum(axis=0)

    # Calculate the total number of infinite measurements
    total_infinite_measurements = infinite_counts.sum()

    # Combine missing and infinite measurement masks
    invalid_measurement_mask = missing_mask | infinite_mask

    # Count invalid measurements in each channel
    invalid_counts = invalid_measurement_mask.sum(axis=0)

    # Calculate the total number of invalid measurements
    total_invalid_measurements = invalid_counts.sum()

    # Count samples containing at least one invalid measurement
    invalid_sample_count = invalid_measurement_mask.any(axis=1).sum()

    # Calculate the percentage of invalid telemetry measurements
    invalid_measurement_percentage = (
        total_invalid_measurements / telemetry_df.size
    ) * 100

    # Construct a channel-by-channel measurement quality summary
    measurement_quality_df = pd.DataFrame({
        "Missing": missing_counts,
        "Infinite": infinite_counts,
        "Invalid": invalid_counts
    })

    # Display the measurement quality summary
    print("\nMeasurement quality analysis:")
    print("-" * 50)
    print(measurement_quality_df.to_string())
    print("-" * 50)
    print("Missing measurements:", total_missing_measurements)
    print("Infinite measurements:", total_infinite_measurements)
    print("Total invalid measurements:", total_invalid_measurements)
    print("Affected samples:", invalid_sample_count)
    print(f"Invalid measurement percentage: {invalid_measurement_percentage:.4f}%")

    # Report whether invalid measurements were detected
    if total_invalid_measurements > 0:
        print("[WARNING] Invalid telemetry measurements detected.")
    else:
        print("[PASS] No missing or infinite measurements detected.")
    print("-" * 50)

    #######################################
    ## Physical measurement range checks ##
    #######################################

    # Define preliminary measurement ranges for the toyota GR86
    TELEMETRY_RANGES = {
        "throttle": (0.0, 1.0),
        "brake": (0.0, 1.0),
        "vehicle_speed": (0.0, 100.0),
        "engine_speed": (0.0, 10000.0),
        "gear": (-1, 6)
    }

    # Define tolerances for floating-point boundary comparisons
    RANGE_TOLERANCES = {
        "throttle": 1e-6,
        "brake": 1e-6
    }

    # Create a list to store channel range validation results
    range_validation_results = []

    # Evaluate each channel against its defined measurement range
    for channel, (lower_limit, upper_limit) in TELEMETRY_RANGES.items():

        # Skip range validation for unavailable optional channells
        if channel not in available_channels:
            print(f"[SKIPPED] {channel}: Channel unavailable")
            continue

        # Retrive only finite, non-missing measurements
        finite_values = telemetry_df.loc[
            ~invalid_measurement_mask[channel],
            channel
        ]

        # Retrive the numerical tolerance for the current channel
        range_tolerance = RANGE_TOLERANCES.get(channel, 0.0)

        # Evaluate measurements against tolerance-adjusted limits
        below_limit = finite_values < (lower_limit - range_tolerance)
        above_limit = finite_values > (upper_limit + range_tolerance)

        # Combine both range violation conditions
        range_violation_mask = below_limit | above_limit

        # Count measurements outside the permitted range
        range_violation_count = range_violation_mask.sum()

        # Store the range validation results for the current channel
        range_validation_results.append({
            "Channel": channel,
            "Lower limit": lower_limit,
            "Upper limit": upper_limit,
            "Measured minimum": finite_values.min(),
            "Measured maximum": finite_values.max(),
            "Finite checked": len(finite_values),
            "Out of range": range_violation_count,
            "Tolerance": range_tolerance
        })

    # Construct a DataFrame from the channel validation results
    range_quality_df = pd.DataFrame(
        range_validation_results  
    ).set_index("Channel")

    # Calculate the total number of phsyical range violations
    total_range_violations = range_quality_df["Out of range"].sum()

    # Display the physical measurement range analysis
    print("\nPhysical measurement range analysis:")
    print("-" * 50)
    print(range_quality_df.to_string())
    print("-" * 50)
    print("Channels evaluated:", len(range_quality_df))
    print("Total range violations:", total_range_violations)

    # Report whether physical range violations were detected
    if total_range_violations > 0:
        print("[WARNING] Physical measurement range violations detected.")
    elif (range_quality_df["Finite checked"] == 0).any():
        print("[WARNING] A channel has no finite measurements to evaluate.")
    else: 
        print("[PASS] All evaluated finite measurements are within range.")
    print("-" * 50)

    ###############################
    ## Telemetry Quality Summary ##
    ###############################

    # Evaluate the results fo teh engineering validation checks
    quality_checks = {
        "Timestamp order": (
            duplicate_timestamp_count == 0
            and backward_timestamp_count == 0
        ),
        "Sampling interval consistency": irregular_interval_count == 0,
        "Acquisition gaps": gap_count == 0,
        "Sampling frequency available": np.isfinite(actual_sample_rate),
        "Measurement completeness": total_missing_measurements == 0,
        "No infinite measurements": total_infinite_measurements == 0,
        "Physical measurement ranges": (
            total_range_violations == 0
            and (range_quality_df["Finite checked"] > 0).all()
        )
    }

    # Determine whether all engineering quality checks have passed
    all_quality_checks_passed = all(quality_checks.values())

    # Display engineering quality metrics
    print("\nTelemetry quality metrics:")
    print("-" * 60)
    print("Duplicate timestamps:", duplicate_timestamp_count)
    print("Backward timestamps:", backward_timestamp_count)
    print("Irregular sampling intervals:", irregular_interval_count)
    print(f"Irregular interval percentage: {irregular_interval_percentage:.4f}%")
    print("Potential acquisition gaps:", gap_count)
    print("Missing measurements:", total_missing_measurements)
    print("Infinite measurements:", total_infinite_measurements)
    print("Samples with invalid measurements:", invalid_sample_count)
    print("Physical range violations:", total_range_violations)
    print("-" * 60)

    # Display the status of each engineering validation check
    print("\nEngineering validation results:")
    print("-" * 60)
    for check_name, check_passed in quality_checks.items():
        status = "PASS" if check_passed else "WARNING"
        print(f"[{status}] {check_name}")
    print("-" * 60)

    # Return the engineering quality validation results
    return {
        "checks": quality_checks,
        "all_passed": all_quality_checks_passed,
        "recording_duration": recording_duration,
        "missing_optional_channels": missing_optional_channels,
        "range_checked_channels": range_quality_df.index.tolist()
    }

def main():
    """Execute the standalone telemetry acquisition pipeline."""

    # Display the project directory
    print("Project directory:", PROJECT_ROOT)

    # Discover and select a telemetry recording
    ibt_files = discover_ibt_files(RAW_DATA_DIR)
    selected_file = ibt_files[0]
    print("\nSelected telemetry file:", selected_file.name)

    # Parse the selected IBT file into a standardized recording object
    recording = parse_ibt(selected_file)

    # Display standardized recording metadata
    print("\nTelemetry Recording Metadata: ")
    print("-" * 50)
    print(recording.metadata)
    print("-" * 50)

    # Export and verify the standardized telemetry CSV
    output_file, file_size_bytes = export_telemetry_csv(
        recording.telemetry_df,
        selected_file,
        PROCESSED_DATA_DIR
    )

    # Retrieve recording dimensions from the calculated properties
    sample_count = recording.sample_count
    extracted_channel_count = recording.channel_count
    total_measurements = recording.measurement_count

    # Retireve final engineering quality results
    recording_duration = recording.quality_report["recording_duration"]
    all_quality_checks_passed = recording.quality_report["all_passed"]

    # Display the final acquisition summary
    print("\nFinal telemetry acquisition summary:")
    print("=" * 60)
    print("Source file:", selected_file.name)
    print("Exported file:", output_file.name)
    print("Recorded samples:", sample_count)
    print("Extracted channels:", extracted_channel_count)
    print("Total measurements:", total_measurements)
    print(f"Exported file size: {file_size_bytes:,} bytes")
    print(f"Net timestamp span: {recording_duration:.3f} s")
    print("=" * 60)

    # Report the overall acquisition and engineering quality status
    print("\nOverall telemetry status:")
    print("=" * 60)
    print("Acquisition and CSV verification: PASSED")
    if all_quality_checks_passed:
        print("Telemetry quality: ALL IMPLEMENTED CHECKS PASSED")
    else:
        print("Telemetry quality: REVIEW REQUIRED")
        print("Data cleaning may be required before performance analysis.")
    print("=" * 60)

def parse_ibt(file_path: str | Path) -> TelemetryRecording:
    """Parse an iRacing IBT recording into a standardized telemetry object."""

    # Convert the supplied file path into a Path object
    file_path = Path(file_path)

    # Verify that the supplied file exists
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Telemetry file not found: {file_path}"
        )

    # Verify that the supplied file uses the supported extensions
    if file_path.suffix.lower() != ".ibt":
        raise ValueError(
            f"Unsupported telemetry file format: {file_path.suffix}"
        )

    # Acquire telemetry using native iRacing channel names
    raw_telemetry_df = read_ibt(file_path)

    # Convert native channel names into standardized names
    named_telemetry_df = standardize_channel_names(
        raw_telemetry_df
    )

    # Normalize the engineering units of available measurements
    telemetry_df = normalize_telemetry_units(
        named_telemetry_df,
        IRACING_SOURCE_UNITS
    )

    # Extract standardized recording metadata
    metadata = build_ibt_metadata(file_path)

    # Evaluate engineering telemetry quality
    quality_report = validate_telemetry_quality(telemetry_df)

    # Retriee engineering units for available telemetry channels
    channel_units = {
        channel: STANDARDIZED_CHANNEL_UNITS[channel]
        for channel in telemetry_df.columns
    }

    # Construct the standardized telemetry recording object
    recording = TelemetryRecording(
        telemetry_df=telemetry_df,
        metadata=metadata,
        channel_units=channel_units,
        quality_report=quality_report
    )

    return recording

# Execute the acquisition pipeline only when run directly
if __name__ == "__main__":
    main()