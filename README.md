# Motorsport Driver Telemetry & Performance Analysis Platform

An iRacing telemetry processing and performance engineering platform
designed to support driver performance analysis, vehicle dynamics,
setup comparison and automated engineering recommendations.

## Development Status

Current version: v0.2.0

Phase 1 — Environment and Telemetry Acquisition: Complete

Phase 2 — Telemetry File Parser: Complete

Phase 3 — Data Cleaning, Validation and SQL Storage: Next

## Implemented Features

### Telemetry Acquisition

- Automatic iRacing IBT file discovery.
- Required and optional telemetry channel validation.
- Telemetry measurement extraction.
- Sample count and measurement integrity verification.
- Pandas DataFrame construction.
- CSV export and round-trip integrity verification.

### Telemetry Parsing

- Standardized telemetry channel names.
- Engineering unit normalization.
- Track, vehicle and session metadata extraction.
- Dynamic handling of available telemetry channels.
- Reusable channel schema validation.
- Structured TelemetryRecording data container.
- Reusable parse_ibt() interface.

### Engineering Quality Assessment

- Timestamp and sampling interval analysis.
- Acquisition gap detection.
- Missing and non-finite measurement detection.
- Preliminary physical measurement range validation.
- Optional channel availability reporting.
- Consolidated engineering quality reporting.

## Reference Dataset

| Parameter | Value |
|---|---|
| Simulator | iRacing |
| Vehicle | Toyota GR86 |
| Circuit | Lime Rock Park Grand Prix |
| Track length | 2,336 m |
| Recorded samples | 22,325 |
| Extracted channels | 13 |
| Total measurements | 290,225 |
| Nominal sampling frequency | 60 Hz |

## Running the Application

From the project root with the virtual environment activated:

```powershell
python -m src.acquisition.ibt_reader
```

## Reusable Parser Interface

```python
from pathlib import Path
from src.acquisition.ibt_reader import parse_ibt

recording = parse_ibt(Path("data/raw/example.ibt"))

telemetry = recording.telemetry_df
metadata = recording.metadata
units = recording.channel_units
quality = recording.quality_report
```

The parser returns a structured telemetry recording without
automatically exporting measurements to a CSV file.

## Automated Testing

```powershell
python -m pytest tests -q
```

Phase 2 validation baseline:

- 15 automated tests passed.
- Real iRacing reference dataset successfully parsed.
- All 290,225 reference measurement cells preserved exactly.
- Existing timestamp quality warnings correctly retained.
- Additional integration and resource-management tests deferred.

## Current Limitations

- Supports iRacing IBT files only.
- Standalone execution processes the first discovered IBT file.
- Physical measurement limits are preliminary and GR86-specific.
- Recordings spanning multiple session numbers are unsupported.
- Data cleaning, lap analysis and SQL storage are not yet implemented.
- Additional automated and multi-dataset testing is required.