
import sqlite3

connection = sqlite3.connect("../dataset/ab_tests.sqlite")
connection.row_factory = sqlite3.Row

query = """
SELECT
    comparison_id,
    arm_id,
    delivery_id,
    assignment_method,
    changed_element,
    held_fixed,
    reported_on
FROM ab_tests
WHERE comparison_id = ?
ORDER BY arm_id, delivery_id
"""

rows = connection.execute(query, ("ab-test_41",)).fetchall()

print("=" * 90)
print("A/B EXPERIMENT DESIGN")
print("=" * 90)

for row in rows:
    print(dict(row))

print(f"\nTotal assignments: {len(rows)}")

connection.close()
