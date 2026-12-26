import pandas as pd
import numpy as np

NOMINAL_SAMPLE_RATE_HZ = 60.0
INTERVAL_TOLERANCE_FRACTION = 0.10
GAP_THRESHOLD_FACTOR = 1.5

def prepare_cleaning_data(
        telemetry_df: pd.DataFrame
) -> pd.DataFrame:
    """Prepare standardized telemetry for data cleaning."""

    # Create an independent copy of the telemetry
    cleaning_df = telemetry_df.copy(deep=True)

    # Establish a consistent source sample index
    cleaning_df = cleaning_df.reset_index(drop=True)
    cleaning_df.index.name = "source_sample"

    return cleaning_df

def analyze_timestamp_quality(
    cleaning_df: pd.DataFrame
) -> pd.DataFrame:
    """Identify sample-level timestamp quality problems."""

    ##################################
    ## Calculate sampling intervals ##
    ##################################

    # Retrieve recorded timestamps
    session_time = cleaning_df["session_time"]

    # Identify invalid timestamps
    invalid_timestamp = ~np.isfinite(session_time)

    # Execute invalid timestamps from interval calculations
    valid_time = session_time.mask(invalid_timestamp)

    # Calculate consecutive sampling intervals
    sample_intervals = valid_time.diff()

    #######################################
    ## Identify timestamp irregularities ##
    #######################################

    # Identify duplicate and backware timestamps
    duplicate_timestamp = sample_intervals == 0
    backward_timestamp = sample_intervals < 0

    # Calculate nominal sampling interval
    nominal_interval = 1 / NOMINAL_SAMPLE_RATE_HZ

    # Calculate acceptable interval deviation
    interval_tolerance = (
        nominal_interval * INTERVAL_TOLERANCE_FRACTION
    )

    # Identify irregular sampling intervals
    irregular_interval = (
        (sample_intervals - nominal_interval).abs()
        > interval_tolerance
    )

    #################################
    ## Compare consecutive samples ##
    #################################

    # Shift measurements by one sample
    previous_samples = cleaning_df.shift(1)

    # Compare consecutive measurements
    matching_measurements = (
        cleaning_df.eq(previous_samples)
        | (
            cleaning_df.isna()
            & previous_samples.isna()
        )
    )

    # Identify samples with completely matching measurements
    identical_samples = (
        matching_measurements.fillna(False).all(axis=1)
    )

    # Identify redundant consecutive samples
    redundant_sample = (
        duplicate_timestamp & identical_samples
    )

    #################################
    ## Construct the quality flags ##
    #################################

    # Construct sample-level timestamp quality flags
    timestamp_quality = pd.DataFrame({
        "sample_interval": sample_intervals,
        "invalid_timestamp": invalid_timestamp,
        "duplicate_timestamp": duplicate_timestamp,
        "backward_timestamp": backward_timestamp,
        "irregular_interval": irregular_interval,
        "redundant_sample": redundant_sample
    })

    return timestamp_quality

def remove_redundant_samples(
        cleaning_df: pd.DataFrame
) -> pd.DataFrame:
    """Remove redundant consecutive telemetry samples."""

    timestamp_quality = analyze_timestamp_quality(
        cleaning_df
    )

    cleaned_df = cleaning_df.loc[
        ~timestamp_quality["redundant_sample"]
    ].copy()

    return cleaned_df

def analyze_missing_data(
    cleaning_df: pd.DataFrame
) -> pd.DataFrame:
    """Identify missing and non-finite measurements"""

    ##############################
    ## Create measurement masks ##
    ##############################

    # Identify missing measurements
    missing_mask = cleaning_df.isna()

    # Identify infinite measurements
    infinite_mask = np.isinf(cleaning_df)

    # Combine invalid measurement condijtions
    invalid_mask = missing_mask | infinite_mask

    ##########################################
    ## Construct sample quality information ##
    ##########################################

    # Construct sample-level measurement quality flags
    measurement_quality = pd.DataFrame({
        "missing_measurement_count": missing_mask.sum(axis=1),
        "infinite_measurement_count": infinite_mask.sum(axis=1),
        "invalid_measurement": invalid_mask.any(axis=1)
    })

    return measurement_quality

def analyze_discontinuities(
    cleaning_df: pd.DataFrame
) -> pd.DataFrame:
    """Identify continuous telemetry segments."""

    ###################
    ## Gap detection ##
    ###################
     
    # Retrieve sample-level timestamp quality
    timestamp_quality = analyze_timestamp_quality(
        cleaning_df
    )

    # Calculate the acquisition gap threshold
    nominal_interval = 1 / NOMINAL_SAMPLE_RATE_HZ
    gap_threshold = (
        nominal_interval * GAP_THRESHOLD_FACTOR
    )

    # Identify acquisition gaps
    acquisition_gap = (
        timestamp_quality["sample_interval"]
        > gap_threshold
    )

    ###################################
    ## Identify ambiguous timestamps ##
    ###################################
    
    # Identify conflicting duplicate timestamps
    conflicting_duplicate = (
        timestamp_quality["duplicate_timestamp"]
        & ~timestamp_quality["redundant_sample"]
    )

    # Flag both samples involved in the conflict
    ambiguous_timestamp = (
        conflicting_duplicate
        | conflicting_duplicate.shift(
            -1, fill_value=False
        )
    )

    #################################
    ## Identify segment boudnaries ##
    #################################

    # Retrieve invalid timestamp flags
    invalid_timestamp = timestamp_quality[
        "invalid_timestamp"
    ]

    # Identify samples following invalid timestamps
    previous_invalid = invalid_timestamp.shift(
        1, fill_value=True
    )

    # Identify the start of each continuous segment
    segment_start = (
        ~invalid_timestamp
        & (
            previous_invalid
            | acquisition_gap
            | timestamp_quality["backward_timestamp"]
            | timestamp_quality["duplicate_timestamp"]
        )
    )

    ################################
    ## Assign segment identifiers ##
    ################################

    # Assign zero-based segment identifiers
    segment_id = segment_start.cumsum() - 1

    # Exclude invalid timestamps from valid segments
    segment_id = segment_id.mask(
        invalid_timestamp
    ).astype("Int64")

    # Construct discontinuity quality information
    discontinuity_quality = pd.DataFrame({
        "acquisition_gap": acquisition_gap,
        "ambiguous_timestamp": ambiguous_timestamp,
        "segment_start": segment_start,
        "segment_id": segment_id
    })

    return discontinuity_quality