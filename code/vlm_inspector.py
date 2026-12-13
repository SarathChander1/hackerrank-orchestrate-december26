
from __future__ import annotations

import hashlib
import json
import tempfile

from pathlib import Path
from typing import Any, Mapping, Sequence

from gemini_client import GeminiClient


PROMPT_VERSION = "creative-inspection-v1"
MAX_VIDEO_FRAMES = 6

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


IMAGE_PROMPT = """
You are inspecting an actual advertising creative for a marketing analysis system.

Analyze only what is visible in the supplied image.

Return one JSON object with exactly these keys:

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
- Do not invent text, brand details, or objects.
- Distinguish visible observations from suggestions.
- If something cannot be identified, say unknown.
- Do not make claims about campaign performance.
- Do not assume a CTA exists if one is not visible.
"""


VIDEO_FRAME_PROMPT = """
You are inspecting a frame from an advertising video.

The frame timestamp is supplied in the prompt.

Return one JSON object with exactly these keys:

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
- Analyze only what is visible in this frame.
- Do not infer motion or events from a single frame.
- Do not invent text or brand details.
- Do not make claims about campaign performance.
- If something cannot be identified, say unknown.
"""


class VLMInspector:
    """
    Inspects ad image and video assets using Gemini.

    The inspector does not make budget decisions.
    It returns creative observations for a later evidence analyzer.

    Cache keys include the media content hash, model and prompt version.
    """

    def __init__(
        self,
        gemini: GeminiClient | None = None,
        dataset_dir: str | Path = "../dataset",
        cache_path: str | Path = "../output/creative_inspection_cache.json",
        max_video_frames: int = MAX_VIDEO_FRAMES,
    ) -> None:

        self.gemini = gemini or GeminiClient()
        self.dataset_dir = Path(dataset_dir).resolve()
        self.cache_path = Path(cache_path).resolve()
        self.max_video_frames = max(1, max_video_frames)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = self._load_cache()

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}

        try:
            data = json.loads(
                self.cache_path.read_text(encoding="utf-8")
            )
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        temporary_path = self.cache_path.with_suffix(".tmp")

        temporary_path.write_text(
            json.dumps(
                self.cache,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        temporary_path.replace(self.cache_path)

    def _cache_key(
        self,
        content_hash: str,
        inspection_type: str,
        timestamp_ms: int | None = None,
    ) -> str:

        raw_key = "|".join(
            [
                content_hash,
                self.gemini.model,
                PROMPT_VERSION,
                inspection_type,
                str(timestamp_ms),
            ]
        )

        return hashlib.sha256(
            raw_key.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _file_hash(path: Path) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def _resolve_media_path(self, raw_path: str) -> Path:
        path = Path(raw_path.strip())

        if path.is_absolute():
            return path.resolve()

        # Dataset media paths normally look like:
        # media/brand/creative.jpg
        return (self.dataset_dir / path).resolve()

    @staticmethod
    def _split_media_paths(value: Any) -> list[str]:
        if value is None:
            return []

        if isinstance(value, (list, tuple)):
            return [
                str(item).strip()
                for item in value
                if str(item).strip()
            ]

        return [
            line.strip()
            for line in str(value).splitlines()
            if line.strip()
        ]

    def _inspect_image(
        self,
        image_path: Path,
    ) -> dict[str, Any]:

        content_hash = self._file_hash(image_path)

        cache_key = self._cache_key(
            content_hash,
            "image",
        )

        if cache_key in self.cache:
            return {
                **self.cache[cache_key],
                "cache_hit": True,
            }

        result = self.gemini.generate_json(
            prompt=IMAGE_PROMPT,
            image_paths=[image_path],
        )

        inspection = {
            "inspection_type": "image",
            "status": "inspected",
            "observations": result["data"],
            "model": result["model"],
            "usage": result["usage"],
            "cache_hit": False,
        }

        self.cache[cache_key] = inspection
        self._save_cache()

        return inspection

    @staticmethod
    def _select_video_timestamps(
        video_segments: Sequence[Mapping[str, Any]],
        duration_ms: int,
        max_frames: int,
    ) -> list[int]:

        timestamps = []

        # Prefer the midpoint of recorded video segments.
        for segment in video_segments:
            start = segment.get("segment_start_ms")
            end = segment.get("segment_end_ms")

            if start is None or end is None:
                continue

            try:
                start = int(start)
                end = int(end)
            except (TypeError, ValueError):
                continue

            if start < 0 or end <= start:
                continue

            midpoint = (start + end) // 2

            if midpoint < duration_ms:
                timestamps.append(midpoint)

        timestamps = sorted(set(timestamps))

        if not timestamps:
            # Fallback: sample evenly across the video.
            if duration_ms <= 0:
                return [0]

            count = min(max_frames, 3)

            timestamps = [
                int(duration_ms * fraction)
                for fraction in (
                    (index + 1) / (count + 1)
                    for index in range(count)
                )
            ]

        if len(timestamps) > max_frames:
            # Keep samples distributed across the timeline.
            indexes = [
                round(
                    index * (len(timestamps) - 1)
                    / (max_frames - 1)
                )
                for index in range(max_frames)
            ] if max_frames > 1 else [0]

            timestamps = [
                timestamps[index]
                for index in sorted(set(indexes))
            ]

        return timestamps

    def _extract_video_frame(
        self,
        video_path: Path,
        timestamp_ms: int,
    ) -> Path:

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is not installed. "
                "Install it using: "
                "python -m pip install opencv-python-headless"
            ) from exc

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        try:
            capture.set(
                cv2.CAP_PROP_POS_MSEC,
                timestamp_ms,
            )

            success, frame = capture.read()

            if not success or frame is None:
                raise RuntimeError(
                    f"Could not extract frame at {timestamp_ms}ms"
                )

            temporary_file = tempfile.NamedTemporaryFile(
                suffix=".jpg",
                delete=False,
            )

            frame_path = Path(temporary_file.name)
            temporary_file.close()

            if not cv2.imwrite(str(frame_path), frame):
                frame_path.unlink(missing_ok=True)
                raise RuntimeError("Failed to save extracted frame.")

            return frame_path

        finally:
            capture.release()

    def _inspect_video(
        self,
        video_path: Path,
        video_segments: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:

        try:
            import cv2
        except ImportError:
            return {
                "inspection_type": "video",
                "status": "unavailable",
                "reason": (
                    "OpenCV is not installed. "
                    "Install opencv-python-headless."
                ),
                "frames": [],
            }

        content_hash = self._file_hash(video_path)

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            capture.release()
            return {
                "inspection_type": "video",
                "status": "unavailable",
                "reason": "Could not open video file.",
                "frames": [],
            }

        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)

            duration_ms = (
                int((frame_count / fps) * 1000)
                if fps and fps > 0
                else 0
            )
        finally:
            capture.release()

        timestamps = self._select_video_timestamps(
            video_segments=video_segments,
            duration_ms=duration_ms,
            max_frames=self.max_video_frames,
        )

        inspected_frames = []

        for timestamp_ms in timestamps:
            cache_key = self._cache_key(
                content_hash,
                "video_frame",
                timestamp_ms,
            )

            if cache_key in self.cache:
                cached = self.cache[cache_key]

                inspected_frames.append({
                    **cached,
                    "cache_hit": True,
                })
                continue

            frame_path = None

            try:
                frame_path = self._extract_video_frame(
                    video_path,
                    timestamp_ms,
                )

                prompt = (
                    VIDEO_FRAME_PROMPT
                    + f"\nFrame timestamp: {timestamp_ms} ms "
                    + f"({timestamp_ms / 1000:.2f} seconds)."
                )

                result = self.gemini.generate_json(
                    prompt=prompt,
                    image_paths=[frame_path],
                )

                frame_result = {
                    "timestamp_ms": timestamp_ms,
                    "status": "inspected",
                    "observations": result["data"],
                    "model": result["model"],
                    "usage": result["usage"],
                    "cache_hit": False,
                }

                self.cache[cache_key] = frame_result
                self._save_cache()

                inspected_frames.append(frame_result)

            except Exception as exc:
                inspected_frames.append({
                    "timestamp_ms": timestamp_ms,
                    "status": "unavailable",
                    "reason": str(exc),
                })

            finally:
                if frame_path is not None:
                    frame_path.unlink(missing_ok=True)

        successful = sum(
            frame.get("status") == "inspected"
            for frame in inspected_frames
        )

        status = (
            "inspected"
            if successful == len(inspected_frames)
            else "partial" if successful else "unavailable"
        )

        return {
            "inspection_type": "video",
            "status": status,
            "duration_ms": duration_ms,
            "fps": fps,
            "frames": inspected_frames,
        }

    def inspect_ad(
        self,
        ad: Mapping[str, Any],
        video_segments: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Inspect all media assets associated with one ad.

        Expected ad fields:
            ad_id
            media_path

        video_segments should contain only records associated with
        this ad's relevant deliveries and already filtered by as_of.
        """

        ad_id = ad.get("ad_id", "unknown")
        raw_paths = self._split_media_paths(
            ad.get("media_path")
        )

        if not raw_paths:
            return {
                "ad_id": ad_id,
                "status": "no_media",
                "assets": [],
                "message": "This ad has no associated media asset.",
            }

        assets = []

        for raw_path in raw_paths:
            path = self._resolve_media_path(raw_path)

            if not path.exists() or not path.is_file():
                assets.append({
                    "media_path": raw_path,
                    "status": "unavailable",
                    "reason": "Media file does not exist.",
                })
                continue

            extension = path.suffix.lower()

            try:
                if extension in IMAGE_EXTENSIONS:
                    inspection = self._inspect_image(path)

                elif extension in VIDEO_EXTENSIONS:
                    inspection = self._inspect_video(
                        path,
                        video_segments or [],
                    )

                else:
                    assets.append({
                        "media_path": raw_path,
                        "status": "unsupported",
                        "reason": f"Unsupported format: {extension}",
                    })
                    continue

                assets.append({
                    "media_path": raw_path,
                    **inspection,
                })

            except Exception as exc:
                assets.append({
                    "media_path": raw_path,
                    "status": "unavailable",
                    "reason": str(exc),
                })

        successful = sum(
            asset.get("status") == "inspected"
            for asset in assets
        )

        if successful == len(assets) and assets:
            status = "inspected"
        elif successful:
            status = "partial"
        else:
            status = "unavailable"

        return {
            "ad_id": ad_id,
            "status": status,
            "assets": assets,
        }
