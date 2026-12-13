import sqlite3
from pathlib import Path

DB = Path("../dataset/delivery_report.sqlite")

conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row

print("DATABASE:", DB.resolve())

tables = conn.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
""").fetchall()

for table in tables:
    table_name = table["name"]
    print(f"\n{'=' * 70}")
    print("TABLE:", table_name)

    schema = conn.execute(
        f'PRAGMA table_info("{table_name}")'
    ).fetchall()

    print("COLUMNS:", [row["name"] for row in schema])

    columns = [row["name"] for row in schema]

    if "delivery_id" in columns:
        rows = conn.execute(
            f'SELECT * FROM "{table_name}" '
            'WHERE delivery_id IN (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                "delivery_2372",
                "delivery_2373",
                "delivery_1314",
                "delivery_1315",
                "delivery_1316",
                "delivery_814",
                "delivery_815",
                "delivery_543",
                "delivery_544",
            )
        ).fetchall()

        for row in rows:
            print(dict(row))

conn.close()