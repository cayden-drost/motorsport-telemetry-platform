from dataclasses import dataclass # generate class methods
import pandas as pd
from src.acquisition.telemetry_recording import (
    TelemetryRecording # Import the origianl recording object
)

@dataclass(eq=False) # Generate class methods without automatic equality comparison
class CleaningResult: # Define the cleaning result object
    """Container for cleaned telemetry and quality information"""

    # Retain access to the origianl standardized recording
    source_recording: TelemetryRecording

    # Store the cleaned telemetry measurements
    telemetry_df: pd.DataFrame

    # Store sample-level quality flags
    sample_quality: pd.DataFrame

    # Store the origianl indices of removed samples
    removed_source_samples: list[int]

    # Store overall cleaning statistics
    cleaning_report: dict

    def __post_init__(self):
        """Validate the cleaning result structure."""

        # Verify telemetry and quality flags have matching indicies
        if not self.telemetry_df.index.equals(
            self.sample_quality.index 
        ): 
            raise ValueError(
                "Telemetry and quality indices do not match."
            )

        # Calculate the number of accounted-for samples
        accounted_samples = (
            len(self.telemetry_df)
            + len(self.removed_source_samples)
        )

        # Verify that no samples were lost unexpectedly
        if accounted_samples != self.source_recording.sample_count:
            raise ValueError(
                "Cleaned and removed sample counts do not match source"
            )