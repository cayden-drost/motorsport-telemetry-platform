# motorsport-telemetry-platform
Motorsport telemetry processing, driver performance analysis, vehicle dynamics and automated engineering recommendations.
## Development Status

Current version: v0.1.0

Phase 1 — Development Environment and Telemetry Acquisition

### Implemented Features

- Automatic iRacing IBT file discovery.
- Required telemetry channel validation and extraction.
- Pandas DataFrame construction and validation.
- CSV export and round-trip integrity verification.
- Timestamp and sampling interval analysis.
- Missing and non-finite measurement detection.
- Physical measurement range validation.
- Consolidated telemetry quality reporting.

### Initial Reference Dataset

- Vehicle: Toyota GR86
- Circuit: Lime Rock Park Grand Prix
- Recorded samples: 22,325
- Extracted channels: 13
- Total measurements: 290,225
- Nominal sampling frequency: 60 Hz

### Current Limitations

- iRacing IBT support only.
- Processes the first discovered IBT file.
- Preliminary GR86-specific measurement limits.
- Telemetry cleaning and lap analysis are not yet implemented.
- Additional automated and multi-dataset testing is required.

### Running the Acquisition Module

From the project root with the virtual environment activated:

    python src/acquisition/ibt_reader.py