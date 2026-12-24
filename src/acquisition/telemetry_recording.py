from dataclasses import dataclass
import pandas as pd

@dataclass(eq=False)
class TelemetryRecording:
    """Container for standardized iRacing telemetry and recording information."""

    telemetry_df: pd.DataFrame
    metadata: dict
    channel_units: dict[str, str]
    quality_report: dict

    def __post_init__(self):
        """Validate the structure of the telemetry recording."""
        
        # Verify the telemetry measurement data type
        if not isinstance(self.telemetry_df, pd.DataFrame):
            raise TypeError(
                "Telemetry measurements must be a Pandas DataFrame."
            )

        # Verify that telemetry measurements are available
        if self.telemetry_df.empty:
            raise ValueError("Telemetry DataFrame is empty.")

        # Verify that recording information uses dictionaries
        if not isinstance(self.metadata, dict):
            raise TypeError("Recording metadata must be a dictionary.")

        if not isinstance(self.channel_units, dict):
            raise TypeError("Channel units must be a dictionary.")

        if not isinstance(self.quality_report, dict):
            raise TypeError("The quality report must be a dictionary.")

        # Define the required metadata structure
        required_metadata_keys = {
            "simulator",
            "source_file_name",
            "track",
            "vehicle",
            "session"
        }

        # Verify that required metadata categories exist
        if not required_metadata_keys.issubset(self.metadata):
            raise ValueError("Recording metadata is incomplete.")

        # Verify engineering units correspond available channels
        if set(self.channel_units) != set(self.telemetry_df.columns):
            raise ValueError(
                "Channel units do not match available telemetry channels."
            )

        # Define the required quality report structure
        required_quality_keys = {
            "checks",
            "all_passed",
            "recording_duration",
            "missing_optional_channels",
            "range_checked_channels"
        }

        # Verify that the engineering quality report is complete
        if not required_quality_keys.issubset(self.quality_report):
            raise ValueError("The quality report is incomplete")

    @property
    def sample_count(self) -> int:
        """Return the number of recorded telemetry samples."""
        return self.telemetry_df.shape[0]

    @property
    def channel_count(self) -> int:
        """Return the number of available telemetry channels."""
        return self.telemetry_df.shape[1]

    @property
    def measurement_count(self) -> int:
        """Return the total number of recorded measurement cells."""
        return self.sample_count * self.channel_count

    @property
    def available_channels(self) -> list[str]:
        """Return the available standardized telemetry channel names."""
        return self.telemetry_df.columns.tolist()