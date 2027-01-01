-- Enable enforcement of foreign key relationships
PRAGMA foreign_keys = ON;

-- Store unique track configurations
CREATE TABLE IF NOT EXISTS tracks (
    track_id INTEGER PRIMARY KEY,

    track_key TEXT NOT NULL UNIQUE, -- Internal track identity

    source_track_id INTEGER, -- Original iRacing track ID
    track_name TEXT NOT NULL,
    track_configuration TEXT,
    track_length_m REAL CHECK (track_length_m > 0)
);

-- Store unique vehicles
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id INTEGER PRIMARY KEY,
    vehicle_key TEXT NOT NULL UNIQUE, -- Internal vehicle identity
    source_vehicle_id INTEGER,
    source_vehicle_path TEXT,
    vehicle_name TEXT NOT NULL,
    vehicle_class TEXT
);

-- Store recording metadata and cleaning information
CREATE TABLE IF NOT EXISTS recordings(
    recording_id INTEGER PRIMARY KEY,

    -- Reference the associated track and vehicle
    track_id INTEGER NOT NULL,
    vehicle_id INTEGER NOT NULL,

    -- Store recording indentification
    simulator TEXT NOT NULL,
    source_file_name TEXT NOT NULL,
    source_sha256 TEXT NOT NULL UNIQUE , -- File fingerprint for duplicate detection

    -- Store session metadata
    session_number INTEGER NOT NULL,
    session_type TEXT NOT NULL,
    session_name TEXT,
    event_type TEXT,
    source_session_id INTEGER,
    source_subsession_id INTEGER,

    -- Store sample counts
    source_sample_count INTEGER NOT NULL CHECK (source_sample_count > 0),
    retained_sample_count INTEGER NOT NULL CHECK (retained_sample_count > 0),
    removed_sample_count INTEGER NOT NULL CHECK (removed_sample_count >= 0),

    -- Preserve structured recording information
    metadata_json TEXT NOT NULL,
    channel_schema_json TEXT NOT NULL,
    source_quality_report_json TEXT NOT NULL,
    cleaning_report_json TEXT NOT NULL,

    -- Enforce sample conservation
    CHECK (
        source_sample_count = retained_sample_count + removed_sample_count
    ),

    -- Establish relationships with the parent tables
    FOREIGN KEY (track_id) REFERENCES tracks(track_id),
    FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id)
);

-- Store cleaned standardized telemetry measurements
CREATE TABLE IF NOT EXISTS telemetry_samples (
    recording_id INTEGER NOT NULL,
    source_sample INTEGER NOT NULL CHECK (source_sample >= 0),

    -- Timing and track position
    session_time REAL,
    lap_number INTEGER,
    lap_distance REAL,
    lap_progress REAL,
    last_lap_time REAL,

    -- Driver inputs
    throttle REAL,
    brake REAL,
    steering_wheel_angle REAL,

    -- Vehicle performance
    vehicle_speed REAL,
    engine_speed REAL,
    gear INTEGER,

    -- Lap classification 
    on_pit_road INTEGER, -- Represent Boolean values with 0 and 1
    driver_incident_count INTEGER,

    -- Uniquely identify each sample within its recording
    PRIMARY KEY (recording_id, source_sample),

    -- Associate telemetry samples with their parent recording
    FOREIGN KEY (recording_id)
        REFERENCES recordings(recording_id)
        ON DELETE CASCADE
);

-- Storage sample-level quality and validation information
CREATE TABLE IF NOT EXISTS sample_quality (
    recording_id INTEGER NOT NULL,
    source_sample INTEGER NOT NULL,

    -- Idenify the continuous telemetry segment
    segment_id INTEGER, -- Allows NULL for samples without a valid segment

    -- Store commonly queried quality flags
    eligible_for_analysis INTEGER NOT NULL
        CHECK (eligible_for_analysis IN (0, 1)),
    acquisition_gap INTEGER NOT NULL
        CHECK (acquisition_gap IN (0, 1)),

    -- Preserve additional sample_level quality information
    quality_details_json TEXT NOT NULL,

    -- Uniquely identify the quality information for each sample
    PRIMARY KEY (recording_id, source_sample),

    -- Associate quality information with an existing telemetry sample
    FOREIGN KEY (recording_id, source_sample)
        REFERENCES telemetry_samples(recording_id, source_sample)
        ON DELETE CASCADE
);

-- Preserve information about samples removed during cleaning
CREATE TABLE IF NOT EXISTS removed_samples (
    recording_id INTEGER NOT NULL,

    -- Store the original index of the removed sample
    source_sample INTEGER NOT NULL CHECK (source_sample >= 0),

    -- Document why the sample was removed
    reason TEXT NOT NULL,

    -- Uniqualy identify each removed sample 
    PRIMARY KEY (recording_id, source_sample),

    -- Associate the removed sample with its origianl recording
    FOREIGN KEY (recording_id)
        REFERENCES recordings(recording_id)
        ON DELETE CASCADE
); 

-- Improve recording lookups by tack and vehicle combination
CREATE INDEX IF NOT EXISTS idx_recordings_track_vehicle
    ON recordings (track_id, vehicle_id);

