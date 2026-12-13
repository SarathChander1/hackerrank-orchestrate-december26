
from __future__ import annotations

from typing import Any, Mapping, Sequence


def _classify_element(text: str) -> str:
    """Identify the creative element being discussed."""

    value = text.lower()

    if any(word in value for word in (
        "headline", "title", "opening text", "main message"
    )):
        return "headline"

    if any(word in value for word in (
        "cta", "call to action", "button", "visit today",
        "order now", "get directions"
    )):
        return "call_to_action"

    if any(word in value for word in (
        "address", "location", "font", "readability",
        "disclaimer", "small text", "legibility"
    )):
        return "text_readability"

    if any(word in value for word in (
        "layout", "clutter", "crowded", "composition",
        "background", "visual hierarchy"
    )):
        return "visual_layout"

    if any(word in value for word in (
        "product", "subject", "branding", "brand", "logo"
    )):
        return "product_or_brand_presentation"

    return "creative_presentation"


def _clean_strings(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []

    return [
        str(value).strip()
        for value in values
        if value is not None and str(value).strip()
    ]


def _make_recommendation(
    ad_id: str,
    media_path: str,
    asset: Mapping[str, Any],
    weakness: str,
    suggestion: str,
    frame: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one recommendation with a traceable media reference."""

    observations = (
        frame.get("observations", {})
        if frame is not None
        else asset.get("observations", {})
    )

    if not isinstance(observations, Mapping):
        observations = {}

    reference: dict[str, Any] = {
        "media_path": media_path,
        "media_type": asset.get("inspection_type"),
        "observed_weakness": weakness,
        "visible_text": _clean_strings(
            observations.get("visible_text")
        ),
    }

    if frame is not None:
        timestamp = frame.get("timestamp_ms")
        reference["timestamp_ms"] = timestamp
        reference["timestamp_start_ms"] = timestamp
        reference["timestamp_end_ms"] = timestamp

    return {
        "ad_variant_id": ad_id,
        "element": _classify_element(
            weakness + " " + suggestion
        ),
        "proposed_change": suggestion,
        "reference": reference,
    }


def analyze_creative_inspection(
    inspection: Mapping[str, Any],
    max_recommendations: int = 5,
) -> list[dict[str, Any]]:
    """
    Convert VLM inspection observations into structured recommendations.

    Only inspected assets and frames are considered.
    No performance or causal claims are generated here.
    """

    ad_id = str(inspection.get("ad_id", "unknown"))

    if inspection.get("status") == "no_media":
        return []

    assets = inspection.get("assets", [])

    if not isinstance(assets, Sequence) or isinstance(
        assets, (str, bytes)
    ):
        return []

    recommendations = []
    seen = set()

    for asset in assets:
        if not isinstance(asset, Mapping):
            continue

        if asset.get("status") not in {"inspected", "partial"}:
            continue

        media_path = str(asset.get("media_path", ""))

        if not media_path:
            continue

        inspection_type = asset.get("inspection_type")

        # Image inspection.
        if inspection_type == "image":
            observations = asset.get("observations", {})

            if not isinstance(observations, Mapping):
                continue

            weaknesses = _clean_strings(
                observations.get("visual_weaknesses")
            )
            suggestions = _clean_strings(
                observations.get("suggestions")
            )

            for index, weakness in enumerate(weaknesses):
                if index < len(suggestions):
                    suggestion = suggestions[index]
                elif suggestions:
                    suggestion = suggestions[0]
                else:
                    continue

                key = (
                    media_path,
                    weakness.lower(),
                    suggestion.lower(),
                )

                if key in seen:
                    continue

                seen.add(key)

                recommendations.append(
                    _make_recommendation(
                        ad_id=ad_id,
                        media_path=media_path,
                        asset=asset,
                        weakness=weakness,
                        suggestion=suggestion,
                    )
                )

        # Video inspection.
        elif inspection_type == "video":
            frames = asset.get("frames", [])

            if not isinstance(frames, Sequence):
                continue

            for frame in frames:
                if not isinstance(frame, Mapping):
                    continue

                if frame.get("status") != "inspected":
                    continue

                observations = frame.get(
                    "observations", {}
                )

                if not isinstance(observations, Mapping):
                    continue

                weaknesses = _clean_strings(
                    observations.get("visual_weaknesses")
                )
                suggestions = _clean_strings(
                    observations.get("suggestions")
                )

                for index, weakness in enumerate(weaknesses):
                    if index < len(suggestions):
                        suggestion = suggestions[index]
                    elif suggestions:
                        suggestion = suggestions[0]
                    else:
                        continue

                    timestamp = frame.get("timestamp_ms")

                    key = (
                        media_path,
                        timestamp,
                        weakness.lower(),
                        suggestion.lower(),
                    )

                    if key in seen:
                        continue

                    seen.add(key)

                    recommendations.append(
                        _make_recommendation(
                            ad_id=ad_id,
                            media_path=media_path,
                            asset=asset,
                            weakness=weakness,
                            suggestion=suggestion,
                            frame=frame,
                        )
                    )

        if len(recommendations) >= max_recommendations:
            return recommendations[:max_recommendations]

    return recommendations[:max_recommendations]
