# Define preliminary measurement ranges
TELEMETRY_RANGES = {
    "throttle": (0.0, 1.0),
    "brake": (0.0, 1.0),
    "vehicle_speed": (0.0, 100.0),
    "engine_speed": (0.0, 10000.0),
    "gear": (-1, 6),
    "lap_progress": (0.0, 1.0)
}

# Define floating-point boundary tolerances
RANGE_TOLERANCES = {
    "throttle": 1e-6,
    "brake": 1e-6
}