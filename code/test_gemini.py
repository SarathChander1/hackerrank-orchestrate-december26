
import os
from google import genai

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY is not configured.")

client = genai.Client(api_key=api_key)

print("Gemini connection initialized.")

print("\nAvailable models:")
for model in client.models.list():
    name = getattr(model, "name", None)
    if name:
        print(name)
