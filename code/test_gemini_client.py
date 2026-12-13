
from pathlib import Path

from gemini_client import GeminiClient


MEDIA_DIR = Path("../dataset/media")

image_extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    path
    for path in MEDIA_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in image_extensions
]

if not images:
    raise RuntimeError("No image assets found.")

image_path = images[0]

gemini = GeminiClient()

prompt = """
Inspect this advertising creative.

Return a JSON object with exactly these keys:

{
    "main_subject": "string",
    "visible_text": ["string"],
    "brand": "string or unknown",
    "main_message": "string",
    "visible_cta": "string or none",
    "visual_strengths": ["string"],
    "visual_weaknesses": ["string"],
    "suggestions": ["string"]
}

Rules:
- Analyze the actual image.
- Do not invent text or brand details.
- Separate visible observations from suggestions.
- If something is unclear, explicitly say unknown.
- Do not make claims about advertising performance.
"""

result = gemini.generate_json(
    prompt=prompt,
    image_paths=[image_path],
)

print("\nIMAGE:", image_path)
print("\nSTRUCTURED ANALYSIS:")
print(result["data"])

print("\nMODEL:", result["model"])
print("TOKEN USAGE:", result["usage"])
