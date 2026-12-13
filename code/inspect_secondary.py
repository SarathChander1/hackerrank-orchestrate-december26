
import sqlite3

db_path = "../dataset/secondary_reports.sqlite"

connection = sqlite3.connect(db_path)
connection.row_factory = sqlite3.Row

query = """
SELECT
    delivery_id,
    metric,
    numerator,
    denominator,
    window_days,
    reported_on,
    settles_on
FROM secondary_reports
WHERE delivery_id IN (?, ?)
ORDER BY delivery_id, metric, window_days, reported_on
"""

rows = connection.execute(
    query,
    ("delivery_543", "delivery_544")
).fetchall()

print("=" * 90)
print("SECONDARY REPORTS FOR A/B TEST: ab-test_41")
print("=" * 90)

for row in rows:
    print(dict(row))

print(f"\nTotal records: {len(rows)}")

connection.close()
