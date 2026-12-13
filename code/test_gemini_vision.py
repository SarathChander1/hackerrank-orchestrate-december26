
import os
from pathlib import Path

from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
MEDIA_DIR = Path("../dataset/media")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY is not configured.")

if not MEDIA_DIR.exists():
    raise FileNotFoundError(f"Media directory not found: {MEDIA_DIR.resolve()}")

# Find the first available image.
extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    path for path in MEDIA_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in extensions
]

if not images:
    raise RuntimeError("No image assets found.")

image_path = images[0]

print(f"Inspecting: {image_path}")

client = genai.Client(api_key=api_key)

image_part = types.Part.from_bytes(
    data=image_path.read_bytes(),
    mime_type={
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }[image_path.suffix.lower()],
)

prompt = """
You are inspecting an advertising creative for a marketing analysis system.

Analyze the actual image and return:

1. Main visual subject and objects.
2. Visible text and headline.
3. Brand identity, if visibly identifiable.
4. Main message communicated.
5. Call-to-action, if visible.
6. Layout, colors and visual hierarchy.
7. Potential creative strengths.
8. Potential creative weaknesses.
9. Specific improvement suggestions.

Do not invent text or brand details that cannot be seen.
Clearly distinguish observations from suggestions.
"""

response = client.models.generate_content(
    model=MODEL,
    contents=[prompt, image_part],
)

print("\n" + "=" * 65)
print("GEMINI CREATIVE INSPECTION")
print("=" * 65)
print(response.text)
