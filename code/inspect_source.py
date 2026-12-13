
import sqlite3
from pathlib import Path
from collections import defaultdict

from config import DATASET_DIR

DATASET_DIR = Path(DATASET_DIR)


def read_db(db_name, query, params=()):
    path = DATASET_DIR / db_name
    if not path.exists():
        print(f"Missing database: {path}")
        return []

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(query, params)]


print("\n========== MISSING SCOPE REFERENCES ==========")

scopes = read_db(
    "case_scopes.sqlite",
    "SELECT scope_id FROM case_scopes"
)
known_scopes = {r["scope_id"] for r in scopes}

deliveries = read_db(
    "delivery_report.sqlite",
    "SELECT delivery_id, scope_id, ad_id, delivery_date "
    "FROM delivery_report"
)

missing = [d for d in deliveries if d["scope_id"] not in known_scopes]

print("Missing scope references:", len(missing))
for row in missing[:15]:
    print(row)


print("\n========== A/B SOURCE DUPLICATES ==========")

arms = read_db(
    "ab_tests.sqlite",
    """
    SELECT comparison_id, arm_id, delivery_id,
           assignment_method, changed_element,
           held_fixed, reported_on
    FROM ab_tests
    ORDER BY comparison_id, arm_id
    """
)

arm_groups = defaultdict(list)
comparison_groups = defaultdict(list)

for row in arms:
    arm_groups[(row["comparison_id"], row["arm_id"])].append(row)
    comparison_groups[row["comparison_id"]].append(row)

duplicate_arms = {
    key: rows for key, rows in arm_groups.items()
    if len(rows) > 1
}

print("Total A/B rows:", len(arms))
print("Unique comparisons:", len(comparison_groups))
print("Repeated comparison+arm keys:", len(duplicate_arms))

for key, rows in list(duplicate_arms.items())[:20]:
    print("\nDuplicate key:", key)
    for row in rows:
        print(" ", row)


print("\n========== CAMPAIGNS WITHOUT BRIEFS ==========")

ads = read_db(
    "ads.sqlite",
    "SELECT DISTINCT campaign_id, brand FROM ads"
)

campaign_briefs = {
    p.stem.lower()
    for p in (DATASET_DIR / "campaign_briefs").glob("*.md")
}

campaign_brands = defaultdict(set)
for ad in ads:
    campaign_brands[ad["campaign_id"]].add(
        str(ad["brand"]).strip()
    )

for campaign_id, brands in sorted(campaign_brands.items()):
    matched = [
        brand for brand in brands
        if brand.lower() in campaign_briefs
    ]

    if not matched:
        print(campaign_id, "brands:", sorted(brands))

print("\nAvailable brief filenames:")
print(sorted(campaign_briefs))
