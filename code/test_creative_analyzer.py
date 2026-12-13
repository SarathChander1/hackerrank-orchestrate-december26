
import json

from creative_analyzer import analyze_creative_inspection


# Test using the actual structure produced by your video inspector.
sample_video_inspection = {
    "ad_id": "ad_52",
    "status": "inspected",
    "assets": [
        {
            "media_path": (
                "media/barnes-and-noble/"
                "calico-critters-cozy-cottage-1540755104503237.mp4"
            ),
            "inspection_type": "video",
            "status": "inspected",
            "frames": [
                {
                    "timestamp_ms": 3370,
                    "status": "inspected",
                    "observations": {
                        "visible_text": [
                            "Actual product may differ in design and specifications"
                        ],
                        "visual_weaknesses": [
                            "Disclaimer text at the bottom is small and hard to read"
                        ],
                        "suggestions": [
                            "Make disclaimer text more legible or place it against a higher contrast background"
                        ],
                    },
                }
            ],
        }
    ],
}

recommendations = analyze_creative_inspection(
    sample_video_inspection
)

print("CREATIVE RECOMMENDATIONS")
print("=" * 65)
print(json.dumps(
    recommendations,
    indent=2,
    ensure_ascii=False,
))

# Basic output validation.
assert len(recommendations) == 1

recommendation = recommendations[0]

assert recommendation["ad_variant_id"] == "ad_52"
assert recommendation["element"] == "text_readability"
assert recommendation["reference"]["timestamp_ms"] == 3370
assert recommendation["reference"]["media_path"].endswith(".mp4")

print("\nTEST 1: Video recommendation — PASS")

# Test an ad with no media.
empty_result = analyze_creative_inspection({
    "ad_id": "ad_without_media",
    "status": "no_media",
    "assets": [],
})

assert empty_result == []

print("TEST 2: No-media handling — PASS")

# Test an image inspection.
sample_image_inspection = {
    "ad_id": "test_image_ad",
    "status": "inspected",
    "assets": [
        {
            "media_path": "media/example/creative.jpg",
            "inspection_type": "image",
            "status": "inspected",
            "observations": {
                "visible_text": ["Visit Today"],
                "visual_weaknesses": [
                    "The address text is small and difficult to read"
                ],
                "suggestions": [
                    "Increase the address font size"
                ],
            },
        }
    ],
}

image_recommendations = analyze_creative_inspection(
    sample_image_inspection
)

assert len(image_recommendations) == 1
assert image_recommendations[0]["element"] == "text_readability"

print("TEST 3: Image recommendation — PASS")
