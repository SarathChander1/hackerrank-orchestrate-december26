
import sqlite3
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"

FILES = [
    "ab_tests.sqlite",
    "delivery_report.sqlite",
    "outcome_reports.sqlite",
    "secondary_reports.sqlite",
]

for filename in FILES:
    path = DATASET_DIR / filename

    print("\n" + "=" * 80)
    print(f"DATABASE: {filename}")
    print("=" * 80)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    with sqlite3.connect(path) as conn:
        cursor = conn.cursor()

        tables = cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name
        """).fetchall()

        for (table_name,) in tables:
            print(f"\nTABLE: {table_name}")

            columns = cursor.execute(
                f'PRAGMA table_info("{table_name}")'
            ).fetchall()

            print("COLUMNS:")
            print([column[1] for column in columns])

            rows = cursor.execute(
                f'SELECT * FROM "{table_name}" LIMIT 3'
            ).fetchall()

            print("SAMPLE ROWS:")
            for row in rows:
                print(row)
