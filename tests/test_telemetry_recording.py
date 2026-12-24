import pandas as pd
import pytest

from src.acquisition.telemetry_recording import TelemetryRecording

from src.acquisition.ibt_reader import (
    REQUIRED_STANDARDIZED_CHANNELS,
    OPTIONAL_STANDARDIZED_CHANNELS,
    STANDARDIZED_CHANNEL_UNITS
)


def make_recording_inputs():
    """Construct synthetic inputs for data container testing."""

    # Construct synthetic standardized telemetry
    telemetry_df = pd.DataFrame({
        channel: [0, 0]
        for channel in REQUIRED_STANDARDIZED_CHANNELS
    })

    # Construct synthetic recording metadata
    metadata = {
        "simulator": "iRacing",
        "source_file_name": "synthetic.ibt",
        "track": {"track_name": "Synthetic Track"},
        "vehicle": {"vehicle_name": "Synthetic Vehicle"},
        "session": {"session_number": 0}
    }

    # Retrieve units for the available telemetry channels
    channel_units = {
        channel: STANDARDIZED_CHANNEL_UNITS[channel]
        for channel in telemetry_df.columns
    }

    # Simulate a recording with a timestamp quality warning
    quality_report = {
        "checks": {"Timestamp order": False},
        "all_passed": False,
        "recording_duration": 0.0,
        "missing_optional_channels": OPTIONAL_STANDARDIZED_CHANNELS.copy(),
        "range_checked_channels": [
            "throttle",
            "brake",
            "vehicle_speed",
            "gear"
        ]
    }

    return {
        "telemetry_df": telemetry_df,
        "metadata": metadata,
        "channel_units": channel_units,
        "quality_report": quality_report
    }

def test_telemetry_recording():

    # Construct reusable synthetic recording inputs
    inputs = make_recording_inputs()

    # Initialize the telemetry recording object
    recording = TelemetryRecording(**inputs)

    # Verify the calculated recording dimensions
    assert recording.sample_count == 2
    assert recording.channel_count == 9
    assert recording.measurement_count == 18

    # Verify available channel names
    assert recording.available_channels == (
        inputs["telemetry_df"].columns.tolist()
    )

    # Verify that the original objects were retained
    assert recording.telemetry_df is inputs["telemetry_df"]
    assert recording.metadata is inputs["metadata"]
    assert recording.channel_units is inputs["channel_units"]
    assert recording.quality_report is inputs["quality_report"]

    # Verify that quality warnings do not prevent object construction
    assert recording.quality_report["all_passed"] is False

@pytest.mark.parametrize(
    "field, invalid_value, expected_message",
    [
        ("telemetry_df", pd.DataFrame(), "empty"),
        ("metadata", {}, "metadata"),
        ("channel_units", {}, "units"),
        ("quality_report", {}, "quality report")
    ]
)
def test_invalid_recording_structure(
    field,
    invalid_value,
    expected_message
):

    # Construct valid recording inputs
    inputs = make_recording_inputs()

    # Replace one valid input with an invalid value
    inputs[field] = invalid_value

    # Verify that the invalid recording structure is rejected
    with pytest.raises(ValueError, match=expected_message):
        TelemetryRecording(**inputs)