import sqlite3
from pathlib import Path

import pytest


# Establish the path to the SQL schema
SCHEMA_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "storage"
    / "schema.sql"
)


def test_database_schema_creation():
    """Verify that all required database tables are created."""

    # Create a temporary database in memory
    connection = sqlite3.connect(":memory:")

    try:
        # Load and execute the SQL schema
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        connection.executescript(schema_sql)

        # Retrieve the names of all created tables
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()

        table_names = {row[0] for row in rows}

        # Define the required database tables
        expected_tables = {
            "tracks",
            "vehicles",
            "recordings",
            "telemetry_samples",
            "sample_quality",
            "removed_samples",
        }

        # Verify that all required tables exist
        assert expected_tables.issubset(table_names)

        # Verify that foreign key enforcement is enabled
        foreign_keys_enabled = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]

        assert foreign_keys_enabled == 1

    finally:
        # Close the database even if a test fails
        connection.close()


def test_foreign_key_enforcement():
    """Verify that telemetry requires an existing recording."""

    # Create an isolated temporary database
    connection = sqlite3.connect(":memory:")

    try:
        # Load the database schema
        connection.executescript(
            SCHEMA_PATH.read_text(encoding="utf-8")
        )

        # Verify that a sample with no parent recording is rejected
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO telemetry_samples (
                    recording_id,
                    source_sample
                )
                VALUES (?, ?)
                """,
                (999, 0),  # Recording 999 does not exist
            )

    finally:
        connection.close()


