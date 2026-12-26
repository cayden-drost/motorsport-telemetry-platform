import pandas as pd

from src.processing.telemetry_cleaner import (
    prepare_cleaning_data,
    analyze_timestamp_quality,
    remove_redundant_samples,
    analyze_missing_data,
    analyze_discontinuities
)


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