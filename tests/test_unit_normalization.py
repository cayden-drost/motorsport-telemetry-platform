import numpy as np
import pandas as pd

from src.acquisition.ibt_reader import (
    STANDARDIZED_CHANNELS,
    IRACING_SOURCE_UNITS,
    normalize_telemetry_units
)

def test_unit_conversion():

    # Construct a synthetic telemetry dataset
    test_data = {
        channel: [0]
        for channel in STANDARDIZED_CHANNELS
    }

    test_data["vehicle_speed"] = [180.0]
    test_data["throttle"] = [75.0]
    test_data["steering_wheel_angle"] = [180.0]
    test_data["lap_progress"] = [50.0]

    telemetry_df = pd.DataFrame(test_data)

    # Define the units used by the synthetic dataset
    source_units = IRACING_SOURCE_UNITS.copy()

    source_units["vehicle_speed"] = "km/h"
    source_units["throttle"] = "percent"
    source_units["steering_wheel_angle"] = "deg"
    source_units["lap_progress"] = "percent"

    # Normalize the synthetic measurements
    normalized_df = normalize_telemetry_units(
        telemetry_df,
        source_units
    )

    # Verify the expected conversion measurements
    assert np.isclose(normalized_df["vehicle_speed"].iloc[0], 50.0)
    assert np.isclose(normalized_df["throttle"].iloc[0], 0.75)
    assert np.isclose(normalized_df["steering_wheel_angle"].iloc[0], np.pi)
    assert np.isclose(normalized_df["lap_progress"].iloc[0], 0.5)

    # Verify that the original measurements were not modified
    assert telemetry_df["vehicle_speed"].iloc[0] == 180.0
    assert telemetry_df["throttle"].iloc[0] == 75.0