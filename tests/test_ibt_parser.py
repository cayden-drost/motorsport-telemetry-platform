import pandas as pd
import pytest

from src.acquisition import ibt_reader
from src.acquisition.telemetry_recording import TelemetryRecording

@pytest.mark.parametrize(
    "session_times, expected_quality",
    [
        ([0.0, 1 / 60], True),
        ([0.0, 0.0], False)
    ]
)
def test_parse_ibt(
    tmp_path,
    monkeypatch,
    session_times,
    expected_quality
):

    # Create a temporary placeholder IBT file
    source_file = tmp_path / "synthetic.ibt"
    source_file.touch()

    # Construct synthetic native telemetry measurements
    telemetry_data = {
        channel: [0, 0]
        for channel in ibt_reader.IRACING_REQUIRED_CHANNELS
    }

    telemetry_data["SessionTime"] = session_times
    telemetry_data["Speed"] = [20.0, 21.0]
    telemetry_data["Gear"] = [2, 2]

    raw_df = pd.DataFrame(telemetry_data)

    # Construct synthetic recording metadata
    metadata = {
        "simulator": "iRacing",
        "source_file_name": source_file.name,
        "track": {"track_name": "Synthetic Track"},
        "vehicle": {"vehicle_name": "Synthetic Vehicle"},
        "session": {"session_number": 0}
    }

    # Define a simulated native telemetry acquisition function
    def fake_read_ibt(file_path):
        assert file_path == source_file
        return raw_df

    # Define a simulated metadata acquisition function
    def fake_build_ibt_metadata(file_path):
        assert file_path == source_file
        return metadata

    # Temporarily replace the functions that read actual IBT data
    monkeypatch.setattr(
        ibt_reader,
        "read_ibt",
        fake_read_ibt
    )

    monkeypatch.setattr(
        ibt_reader,
        "build_ibt_metadata",
        fake_build_ibt_metadata
    )

    # Redirect the processed data directory to a temporary location
    processed_dir = tmp_path / "processed"

    monkeypatch.setattr(
        ibt_reader,
        "PROCESSED_DATA_DIR",
        processed_dir
    )

    # Execute the reusable parser
    recording = ibt_reader.parse_ibt(str(source_file))

    # Verify the returned data structure
    assert isinstance(recording, TelemetryRecording)

    # Verify that measurements were preserved
    assert recording.sample_count == 2
    assert recording.channel_count == 9
    assert recording.measurement_count == 18

    assert recording.telemetry_df["vehicle_speed"].tolist() == [
        20.0,
        21.0
    ]

    # Verify that metadata and unit definitions were preserved
    assert recording.metadata == metadata
    assert recording.channel_units["vehicle_speed"] == "m/s"

    # Verify that unavailable optional channels were excluded
    assert "engine_speed" not in recording.available_channels
    assert "engine_speed" not in recording.channel_units

    # Verify the expected engineering quality result
    assert recording.quality_report["all_passed"] == expected_quality

    # Verify that the parser did not export a CSV
    assert not processed_dir.exists()


def test_parse_missing_file(tmp_path):

    # Define a path to a nonexistent IBT file
    missing_file = tmp_path / "missing.ibt"

    # Verify that the parser rejects the missing file
    with pytest.raises(
        FileNotFoundError,
        match="Telemetry file not found"
    ):
        ibt_reader.parse_ibt(missing_file)


def test_parse_unsupported_file(tmp_path):

    # Create a file with an unsupported extension
    unsupported_file = tmp_path / "telemetry.txt"
    unsupported_file.touch()

    # Verify that the parser rejects the unsupported format
    with pytest.raises(
        ValueError,
        match="Unsupported telemetry file format"
    ):
        ibt_reader.parse_ibt(unsupported_file)