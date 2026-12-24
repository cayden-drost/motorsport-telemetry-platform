import pytest

from src.acquisition.ibt_reader import (
    IRACING_REQUIRED_CHANNELS,
    IRACING_OPTIONAL_CHANNELS,
    validate_ibt_channels,
    extract_telemetry,
    build_telemetry_dataframe,
    standardize_channel_names,
    normalize_telemetry_units,
    IRACING_SOURCE_UNITS,
    validate_telemetry_quality
)


# Create a simulated IBT reader for controlled validation
class MockIBT:

    def __init__(self, channel_names):
        self.var_headers_names = channel_names

    def get_all(self, channel):
        return [0, 1] if channel in self.var_headers_names else None


def test_missing_optional_channels():

    # Simulate an IBT recording containing only required channels
    ibt = MockIBT(IRACING_REQUIRED_CHANNELS.copy())

    # Validate and extract the available telemetry channels
    selected_channels = validate_ibt_channels(ibt)
    telemetry_data = extract_telemetry(ibt, selected_channels)

    # Verify that all required channels were extracted
    assert set(telemetry_data) == set(IRACING_REQUIRED_CHANNELS)

    # Verify that unavailable optional channels were excluded
    assert not set(telemetry_data) & set(IRACING_OPTIONAL_CHANNELS)


def test_missing_required_channel():

    # Simulate a recording with a missing required gear channel
    channel_names = [
        channel
        for channel in IRACING_REQUIRED_CHANNELS
        if channel != "Gear"
    ]

    ibt = MockIBT(channel_names)

    # Verify that validation rejects the recording
    with pytest.raises(RuntimeError, match="Gear"):
        validate_ibt_channels(ibt)

def test_partial_channel_standardization():

    # Simulate required channels and one available optional channel
    ibt = MockIBT(IRACING_REQUIRED_CHANNELS + ["RPM"])

    # Validate and extract available telemetry
    selected_channels = validate_ibt_channels(ibt)
    telemetry_data = extract_telemetry(ibt, selected_channels)

    # Assign synthetic speed measurements in km/h
    telemetry_data["Speed"] = [90.0, 180.0]

    # Construct and standardize the telemetry DataFrame
    raw_df = build_telemetry_dataframe(telemetry_data)
    named_df = standardize_channel_names(raw_df)

    # Define the units of the synthetic measurements
    source_units = IRACING_SOURCE_UNITS.copy()
    source_units["vehicle_speed"] = "km/h"

    # Normalize the available telemetry measurements
    normalized_df = normalize_telemetry_units(
        named_df,
        source_units
    )

    # Verify the expected DataFrame dimensions
    assert normalized_df.shape == (2, 10)

    # Verify that available measurements were preserved
    assert "engine_speed" in normalized_df.columns
    assert "gear" in normalized_df.columns

    # Verify that unavailable channels were excluded
    assert "last_lap_time" not in normalized_df.columns
    assert "on_pit_road" not in normalized_df.columns
    assert "driver_incident_count" not in normalized_df.columns

    # Verify speed conversion from km/h to m/s
    assert normalized_df["vehicle_speed"].tolist() == pytest.approx(
        [25.0, 50.0]
    )

    # Verify that original measurements were not modified
    assert named_df["vehicle_speed"].tolist() == [90.0, 180.0]

@pytest.mark.parametrize(
    "include_rpm, expected_pass",
    [
        (False, True),
        (True, False)
    ]
)
def test_optional_channel_quality(include_rpm, expected_pass):

    # Define the available native telemetry channels
    channel_names = IRACING_REQUIRED_CHANNELS.copy()

    if include_rpm:
        channel_names.append("RPM")

    # Simulate the telemetry recording
    ibt = MockIBT(channel_names)

    selected_channels = validate_ibt_channels(ibt)
    telemetry_data = extract_telemetry(ibt, selected_channels)

    # Generate timestamps representing 60 Hz sampling
    telemetry_data["SessionTime"] = [0.0, 1 / 60]

    # Assign an invalid engine speed when the channel exists
    if include_rpm:
        telemetry_data["RPM"] = [1000.0, 20000.0]

    # Construct and standardize the telemetry measurements
    raw_df = build_telemetry_dataframe(telemetry_data)
    named_df = standardize_channel_names(raw_df)

    normalized_df = normalize_telemetry_units(
        named_df,
        IRACING_SOURCE_UNITS
    )

    # Evaluate engineering telemetry quality
    quality_report = validate_telemetry_quality(normalized_df)

    # Verify the expected quality validation result
    assert quality_report["all_passed"] == expected_pass

    # Verify whether engine speed was evaluated
    assert (
        "engine_speed" in quality_report["range_checked_channels"]
    ) == include_rpm

    # Verify whether engine speed was reported as unavailable
    assert (
        "engine_speed" in quality_report["missing_optional_channels"]
    ) == (not include_rpm)