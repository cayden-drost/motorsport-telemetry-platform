import pandas as pd

from src.processing.telemetry_cleaner import (
    prepare_cleaning_data,
    analyze_timestamp_quality,
    remove_redundant_samples,
    analyze_missing_data,
    analyze_discontinuities,
    analyze_physical_ranges,
    correct_measurement_boundaries,
    clean_recording
)
from src.acquisition.telemetry_recording import TelemetryRecording

def test_prepare_cleaning_data():

    telemetry_df = pd.DataFrame({
        "session_time": [0.0, 0.0167, 0.0167],
        "throttle": [0.5, 0.6, 0.7]
    })

    cleaning_df = prepare_cleaning_data(telemetry_df)

    assert cleaning_df is not telemetry_df
    assert cleaning_df.index.name == "source_sample"
    assert cleaning_df.index.tolist() == [0, 1, 2]

    # Modify the cleaning copy
    cleaning_df.loc[0, "throttle"] = 0.9

    # Verify the original remains unchanged
    assert telemetry_df.loc[0, "throttle"] == 0.5

def test_analyze_timestamp_quality():

    telemetry_df = pd.DataFrame({
        "session_time": [
            0.0,
            1 / 60,
            1 / 60,
            1 / 60,
            0.0
        ],
        "throttle": [
            0.5, 0.6, 0.6, 0.8, 0.9
        ]
    })

    quality = analyze_timestamp_quality(
        telemetry_df
    )

    assert quality["duplicate_timestamp"].sum() == 2
    assert quality["backward_timestamp"].sum() == 1
    assert quality["irregular_interval"].sum() == 3
    assert quality["redundant_sample"].sum() == 1

def test_remove_redundant_samples():

    telemetry_df = pd.DataFrame({
        "session_time": [
            0.0, 1 / 60, 1 / 60, 1 / 60
        ],
        "throttle": [
            0.5, 0.6, 0.6, 0.8
        ]
    })

    cleaned_df = remove_redundant_samples(
        telemetry_df
    )

    assert len(telemetry_df) == 4
    assert len(cleaned_df) == 3

    assert cleaned_df.index.tolist() == [
        0, 1, 3
    ]

def test_analyze_missing_data():

    telemetry_df = pd.DataFrame({
        "session_time": [0.0, 1 / 60, 2 / 60],
        "throttle": [0.5, float("nan"), 0.8],
        "vehicle_speed": [30.0, 31.0, float("inf")]
    })

    quality = analyze_missing_data(telemetry_df)

    assert quality["missing_measurement_count"].tolist() == [
        0, 1, 0
    ]

    assert quality["infinite_measurement_count"].tolist() == [
        0, 0, 1
    ]

    assert quality["invalid_measurement"].tolist() == [
        False, True, True
    ]

def test_analyze_discontinuities():

    telemetry_df = pd.DataFrame({
        "session_time": [
            0.0,
            1 / 60,
            4 / 60,
            5 / 60,
            0.0,
            float("nan"),
            1 / 60,
            1 / 60,
            2 / 60
        ],
        "throttle": [
            0.1, 0.2, 0.3,
            0.4, 0.5, 0.6,
            0.7, 0.8, 0.9
        ]
    })

    quality = analyze_discontinuities(
        telemetry_df
    )

    assert quality["acquisition_gap"].sum() == 1
    assert quality["segment_start"].sum() == 5
    assert quality["ambiguous_timestamp"].sum() == 2

    assert pd.isna(quality.loc[5, "segment_id"])

    assert quality["segment_id"].dropna().tolist() == [
        0, 0, 1, 1, 2, 3, 4, 4
    ]

def test_analyze_physical_ranges():

    telemetry_df = pd.DataFrame({
        "throttle": [
            0.5, -5e-7, 1.2, float("nan")
        ],
        "brake": [
            0.0, 1.0000005, 0.0, float("inf")
        ],
        "gear": [1, 2, 7, 3]
    })

    quality = analyze_physical_ranges(
        telemetry_df
    )

    assert quality["range_violation_count"].tolist() == [
        0, 0, 2, 0
    ]

    assert quality["boundary_correction_count"].tolist() == [
        0, 2, 0, 0
    ]

    assert quality.loc[2, "gear_range_violation"]

def test_correct_measurement_boundaries():

    telemetry_df = pd.DataFrame({
        "throttle": [-5e-7, 1.0000005, 1.2],
        "brake": [1.0000005, -5e-7, 0.5]
    })

    corrected_df, quality = (
        correct_measurement_boundaries(
            telemetry_df
        )
    )

    assert corrected_df["throttle"].tolist() == [
        0.0, 1.0, 1.2
    ]

    assert corrected_df["brake"].tolist() == [
        1.0, 0.0, 0.5
    ]

    # Verify original measurements are preserved
    assert telemetry_df.loc[0, "throttle"] == -5e-7

    # Verify significant violations remain flagged
    assert quality.loc[2, "range_violation"]

def test_clean_recording():

    # Create telemetry containing several quality problems
    telemetry_df = pd.DataFrame({
        "session_time": [
            0.0,
            1 / 60,
            1 / 60,
            4 / 60,
            5 / 60,
            6 / 60
        ],
        "throttle": [
            0.4, 0.6, 0.6,
            1.0000005, 1.2, float("nan")
        ]
    })

    # Preserve the original data for comparison
    original_df = telemetry_df.copy(deep=True)

    # Construct a synthetic standardized recording
    recording = TelemetryRecording(
        telemetry_df=telemetry_df,

        # Supply the required metadata structure
        metadata={
            "simulator": "iRacing",
            "source_file_name": "test.ibt",
            "track": {},
            "vehicle": {},
            "session": {}
        },

        # Define units for the synthetic channels
        channel_units={
            "session_time": "s",
            "throttle": "fraction"
        },

        # Supply the required original quality-report structure
        quality_report={
            "checks": {},
            "all_passed": False,
            "recording_duration": 0.1,
            "missing_optional_channels": [],
            "range_checked_channels": ["throttle"]
        }
    )

    # Execute the cleaning pipeline
    result = clean_recording(recording)

    # Verify that the redundant sample was removed
    assert result.removed_source_samples == [2]

    # Verify that the original source indices were preserved
    assert result.telemetry_df.index.tolist() == [
        0, 1, 3, 4, 5
    ]

    # Verify that the minor boundary error was corrected
    assert result.telemetry_df.loc[3, "throttle"] == 1.0

    # Verify that the significant error remains unchanged
    assert result.telemetry_df.loc[4, "throttle"] == 1.2

    # Verify that the original telemetry remains unchanged
    pd.testing.assert_frame_equal(
        recording.telemetry_df,
        original_df
    )

        # Retrieve the cleaning summary
    report = result.cleaning_report

    # Verify sample conservation
    assert report["source_sample_count"] == 6
    assert report["retained_sample_count"] == 5

    # Verify cleaning operations
    assert report["removed_redundant_sample_count"] == 1
    assert report["boundary_correction_count"] == 1

    # Verify identified quality problems
    assert report["acquisition_gap_count"] == 1
    assert report["segment_count"] == 2
    assert report["range_violation_count"] == 1
    assert report["invalid_measurement_sample_count"] == 1

    # Verify overall sample eligibility
    assert report["eligible_sample_count"] == 3
    assert report["ineligible_sample_count"] == 2