
import json
import sqlite3
from pathlib import Path

from vlm_inspector import VLMInspector


DATASET_DIR = Path("../dataset").resolve()
AD_ID = "ad_52"
DELIVERY_ID = "delivery_187"
AS_OF = "2026-12-12"

# Read the actual ad media path.
ads_db = sqlite3.connect(DATASET_DIR / "ads.sqlite")
ads_db.row_factory = sqlite3.Row

ad_row = ads_db.execute(
    "SELECT ad_id, media_path, brand FROM ads WHERE ad_id = ?",
    (AD_ID,),
).fetchone()

ads_db.close()

if ad_row is None:
    raise RuntimeError(f"Ad not found: {AD_ID}")

ad = dict(ad_row)

# Read video-segment evidence for one delivery.
video_db = sqlite3.connect(
    DATASET_DIR / "video_segment_metrics.sqlite"
)
video_db.row_factory = sqlite3.Row

segment_rows = video_db.execute(
    """
    SELECT
        segment_report_id,
        delivery_id,
        segment_start_ms,
        segment_end_ms,
        playbacks_at_start,
        playbacks_at_end,
        cta_clicks,
        reported_on
    FROM video_segment_metrics
    WHERE delivery_id = ?
      AND reported_on <= ?
    ORDER BY segment_start_ms
    """,
    (DELIVERY_ID, AS_OF),
).fetchall()

video_db.close()

segments = [dict(row) for row in segment_rows]

print("VIDEO INSPECTION TEST")
print("=" * 65)
print("Ad:", AD_ID)
print("Brand:", ad["brand"])
print("Delivery:", DELIVERY_ID)
print("As-of:", AS_OF)
print("Eligible segments:", len(segments))

inspector = VLMInspector(
    dataset_dir=DATASET_DIR,
    max_video_frames=6,
)

print("\nFIRST INSPECTION")
result = inspector.inspect_ad(
    ad=ad,
    video_segments=segments,
)

print(json.dumps(result, indent=2, ensure_ascii=False))

print("\nSECOND INSPECTION — CACHE TEST")
cached_result = inspector.inspect_ad(
    ad=ad,
    video_segments=segments,
)

for asset in cached_result.get("assets", []):
    print("Asset status:", asset.get("status"))

    for frame in asset.get("frames", []):
        print(
            "Timestamp:",
            frame.get("timestamp_ms"),
            "Cache hit:",
            frame.get("cache_hit"),
        )
