import pandas as pd
import numpy as np
from src.acquisition.telemetry_recording import (
    TelemetryRecording # Input object for the cleaning pipeline
)

from src.processing.cleaning_result import (
    CleaningResult # Output object for the cleaning pipeline
)
from src.telemetry_limits import (
    TELEMETRY_RANGES,
    RANGE_TOLERANCES
)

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

def analyze_physical_ranges(
    cleaning_df: pd.DataFrame
) -> pd.DataFrame:
    """Identify sample-level measurement range problems."""

    # Initialize the range quality DataFrame
    range_quality = pd.DataFrame(
        index=cleaning_df.index 
    )

    # Initialize per-sample counters
    range_violation_count = pd.Series(
        0, index=cleaning_df.index, dtype="int64"
    )

    boundary_correction_count = pd.Series(
        0, index=cleaning_df.index, dtype="int64"
    )

    # Evaluate channels with defined measurement limits
    for channel, (lower, upper) in TELEMETRY_RANGES.items():

        # Skip unavailable channels
        if channel not in cleaning_df.columns:
            continue

        # Retrieve measurements and tolerance
        values = cleaning_df[channel]
        tolerance = RANGE_TOLERANCES.get(
            channel, 0.0
        )

        # Identify finite measurements
        finite_mask = np.isfinite(values).fillna(False)

        # Identify measurements outside nominal imits
        outside_nominal = (
            (values < lower) | (values > upper)
        )

        # Identify measurements outside tolerated limits
        outside_tolerance = (
            (values < lower - tolerance) | (values > upper + tolerance)
        )

        # Identify significant range violations
        range_violation = (
            finite_mask & outside_tolerance
        )

        # Identify correctable boundary errors
        boundary_correction = (
            finite_mask & outside_nominal & ~outside_tolerance
        )

        # Store channel speciifc quality flags
        range_quality[
            f"{channel}_range_violation"
        ] = range_violation

        range_quality[
            f"{channel}_boundary_correction"
        ] = boundary_correction

        # Update per-sample counters
        range_violation_count += (
            range_violation.astype(int)
        )

        boundary_correction_count += (
            boundary_correction.astype(int)
        )

    # Store overall sample-level quality information
    range_quality["range_violation_count"] = (
        range_violation_count
    )

    range_quality["boundary_correction_count"] = (
        boundary_correction_count
    )

    range_quality ["range_violation"] = (
        range_violation_count > 0
    )

    return range_quality

def correct_measurement_boundaries(
    cleaning_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correct minor numerical boundary errors."""

    # Identify measurement ragne problems
    range_quality = analyze_physical_ranges(
        cleaning_df
    )

    # Preserve the origianl measurements
    corrected_df = cleaning_df.copy(deep=True)

    # Evaluate channels with correction tolerances
    for channel in RANGE_TOLERANCES:
        if channel not in corrected_df.columns:
            continue

        # Retreive measurement limts
        lower, upper = TELEMETRY_RANGES[channel]

        # Retrieve correctable sample flags
        correction_mask = range_quality[
            f"{channel}_boundary_correction"
        ]

        # Correct only approved boundary errors
        corrected_df.loc[correction_mask, channel] = (
            corrected_df.loc[correction_mask, channel]
            .clip(lower=lower, upper=upper)
        )

    return corrected_df, range_quality

def build_cleaning_report(
    source_sample_count: int,
    sample_quality: pd.DataFrame,
    removed_source_samples: list[int]
) -> dict:
    """Summarize the results of telemetry cleaning."""

    # Count the number of remaining samples
    retained_sample_count = len(sample_quality)

    # Count samples that satisfy our basic eligibility checks
    eligible_sample_count = int(
        sample_quality["eligible_for_analysis"].sum()
    )

    return {
        # Original number of recorded samples
        "source_sample_count": source_sample_count,

        # Number of samples remaining after cleaning
        "retained_sample_count": retained_sample_count,

        # Number of redundant samples removed
        "removed_redundant_sample_count": len(
            removed_source_samples
        ),

        # Number of remaining duplicate timestamp intervals
        "remaining_duplicate_timestamp_count": int(
            sample_quality["duplicate_timestamp"].sum()
        ),

        # Number of backward timestamp intervals
        "backward_timestamp_count": int(
            sample_quality["backward_timestamp"].sum()
        ),

        # Number of identified recording gaps
        "acquisition_gap_count": int(
            sample_quality["acquisition_gap"].sum()
        ),

        # Number of distinct valid timestamp segments
        "segment_count": int(
            sample_quality["segment_id"].nunique()
        ),

        # Number of samples containing non-finite measurements
        "invalid_measurement_sample_count": int(
            sample_quality["invalid_measurement"].sum()
        ),

        # Total significant physical range violations
        "range_violation_count": int(
            sample_quality["range_violation_count"].sum()
        ),

        # Total minor numerical corrections performed
        "boundary_correction_count": int(
            sample_quality["boundary_correction_count"].sum()
        ),

        # Number of samples eligible for basic analysis
        "eligible_sample_count": eligible_sample_count,

        # Number of retained samples with unresolved problems
        "ineligible_sample_count": (
            retained_sample_count - eligible_sample_count
        )
    }

def clean_recording(
    recording: TelemetryRecording
) -> CleaningResult:
    """Execute the complete telemetry cleaning pipeline."""

    # Create an independent working copy of the telemetry
    prepared_df = prepare_cleaning_data(
        recording.telemetry_df
    )

    # Remove confirmed redundant consecutive samples
    deduplicated_df = remove_redundant_samples(
        prepared_df
    )

    # Identify which origianl sample indicies were removed
    removed_source_samples = (
        prepared_df.index.difference(
            deduplicated_df.index,
            sort=False
        ).tolist()
    )

    # Recalculate timestamp quality after removing duplicates
    timestamp_quality = analyze_timestamp_quality(
        deduplicated_df
    )

    # Identify continuous recording segments
    discontinuity_quality = analyze_discontinuities(
        deduplicated_df
    )

    # Identify missing and infinite measurements
    measurement_quality = analyze_missing_data(
        deduplicated_df
    )

    # Correct minor numerical errors and retain range flags
    corrected_df, range_quality = (
        correct_measurement_boundaries(
            deduplicated_df
        )
    )

    # Combine all quality DataFrames by sample index
    sample_quality = pd.concat(
        [
            timestamp_quality,
            discontinuity_quality,
            measurement_quality,
            range_quality    
        ],
        axis=1
    )

     # Identify samples containing unresolved quality problems
    unresolved_problems = (
        sample_quality["invalid_timestamp"]
        | sample_quality["ambiguous_timestamp"]
        | sample_quality["invalid_measurement"]
        | sample_quality["range_violation"]
    )

    # Mark samples without unresolved problems as eligible
    sample_quality["eligible_for_analysis"] = (
        ~unresolved_problems
    )

    # Produce the recording-level cleaning summary
    cleaning_report = build_cleaning_report(
        recording.sample_count,
        sample_quality,
        removed_source_samples
    )

    # Package the results into a single object
    result = CleaningResult(
        source_recording=recording,
        telemetry_df=corrected_df,
        sample_quality=sample_quality,
        removed_source_samples=removed_source_samples,
        cleaning_report=cleaning_report
    )

    # Return the completed cleaning result
    return result
