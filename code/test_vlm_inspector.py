
import json
from pathlib import Path

from vlm_inspector import VLMInspector


DATASET_DIR = Path("../dataset").resolve()
MEDIA_DIR = DATASET_DIR / "media"

image_extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    path
    for path in MEDIA_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in image_extensions
]

if not images:
    raise RuntimeError("No image assets found.")

image_path = images[0]
relative_media_path = image_path.relative_to(
    DATASET_DIR
).as_posix()

inspector = VLMInspector(
    dataset_dir=DATASET_DIR,
)

ad = {
    "ad_id": "test_ad",
    "media_path": relative_media_path,
}

result = inspector.inspect_ad(ad)

print("\nCREATIVE INSPECTION RESULT")
print("=" * 65)
print(json.dumps(result, indent=2, ensure_ascii=False))

print("\nCACHE FILE:")
print(inspector.cache_path)

# Also verify that ads without media are handled safely.
no_media_result = inspector.inspect_ad({
    "ad_id": "test_no_media",
    "media_path": None,
})

print("\nNO-MEDIA TEST:")
print(no_media_result)
