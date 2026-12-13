
from __future__ import annotations

from typing import Any

from creative_analyzer import analyze_creative_inspection


def _selected_ad_ids(allocations: list[dict[str, Any]]) -> list[str]:
    """Return unique ad IDs from the final optimizer allocation."""

    result = []
    seen = set()

    for allocation in allocations or []:
        ad_id = str(allocation.get("ad_variant_id") or "").strip()

        if ad_id and ad_id not in seen:
            seen.add(ad_id)
            result.append(ad_id)

    return result


def _get_ad(subgraph, ad_id: str) -> dict[str, Any] | None:
    """Find the ad node in the case-specific graph."""

    node_id = f"ad:{ad_id}"

    if subgraph.has_node(node_id):
        attrs = dict(subgraph.nodes[node_id])
        if attrs.get("type") == "Ad":
            return attrs

    # Fallback in case a graph uses a different node identifier.
    for _, attrs in subgraph.nodes(data=True):
        if (
            attrs.get("type") == "Ad"
            and str(attrs.get("ad_id")) == ad_id
        ):
            return dict(attrs)

    return None


def _get_video_segments(
    subgraph,
    ad_id: str,
) -> list[dict[str, Any]]:
    """
    Collect video segment reports for deliveries of this ad.

    The supplied subgraph has already been filtered by the request's
    as_of date. Do not query the unfiltered master graph here.
    """

    segments = {}
    delivery_nodes = []

    for node_id, attrs in subgraph.nodes(data=True):
        if (
            attrs.get("type") == "Delivery"
            and str(attrs.get("ad_id")) == ad_id
        ):
            delivery_nodes.append(node_id)

    for delivery_node in delivery_nodes:
        for _, target, _, edge in subgraph.out_edges(
            delivery_node,
            keys=True,
            data=True,
        ):
            if edge.get("relation") != "HAS_VIDEO_SEGMENT":
                continue

            if not subgraph.has_node(target):
                continue

            report = dict(subgraph.nodes[target])

            if report.get("type") != "VideoSegmentReport":
                continue

            report_id = str(
                report.get("segment_report_id")
                or report.get("source_id")
                or target
            )

            # Deduplicate repeated references to the same source record.
            segments[report_id] = report

    return sorted(
        segments.values(),
        key=lambda item: (
            int(item.get("segment_start_ms") or 0),
            int(item.get("segment_end_ms") or 0),
            str(item.get("delivery_id") or ""),
        ),
    )


def _nearest_video_segment(
    segments: list[dict[str, Any]],
    timestamp_ms: int,
) -> dict[str, Any] | None:
    """Find the segment whose midpoint is closest to a frame timestamp."""

    best = None
    best_distance = None

    for segment in segments:
        try:
            start = int(segment.get("segment_start_ms"))
            end = int(segment.get("segment_end_ms"))
        except (TypeError, ValueError):
            continue

        if end <= start:
            continue

        midpoint = (start + end) // 2
        distance = abs(midpoint - timestamp_ms)

        if best_distance is None or distance < best_distance:
            best = segment
            best_distance = distance

    return best


def inspect_allocated_creatives(
    subgraph,
    allocations: list[dict[str, Any]],
    inspector,
    max_total_recommendations: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, int]]:
    """
    Inspect the media of allocated ads and return recommendations,
    supporting evidence references, and usage counters.

    `subgraph` must be the as_of-filtered case graph.
    """

    recommendations = []
    evidence = []
    seen_recommendations = set()

    stats = {
        "selected_ads": 0,
        "ads_with_media": 0,
        "assets_inspected": 0,
        "frames_inspected": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "inspection_errors": 0,
    }

    ad_ids = _selected_ad_ids(allocations)
    stats["selected_ads"] = len(ad_ids)

    for ad_id in ad_ids:
        if len(recommendations) >= max_total_recommendations:
            break

        ad = _get_ad(subgraph, ad_id)

        if not ad:
            print(
                f"VLM warning: selected ad {ad_id} "
                "was not found in the case graph."
            )
            continue

        media_path = ad.get("media_path")

        if not media_path or not str(media_path).strip():
            continue

        stats["ads_with_media"] += 1
        segments = _get_video_segments(subgraph, ad_id)

        try:
            inspection = inspector.inspect_ad(
                ad=ad,
                video_segments=segments,
            )
        except Exception as exc:
            stats["inspection_errors"] += 1
            print(f"VLM warning for {ad_id}: {exc}")
            continue

        # Count successful asset/frame inspections and token usage.
        for asset in inspection.get("assets", []):
            if asset.get("status") in {"inspected", "partial"}:
                if asset.get("inspection_type") == "image":
                    stats["assets_inspected"] += 1

                elif asset.get("inspection_type") == "video":
                    stats["assets_inspected"] += 1

                    for frame in asset.get("frames", []):
                        if frame.get("status") == "inspected":
                            stats["frames_inspected"] += 1

            observations = []

            if asset.get("inspection_type") == "image":
                observations.append(asset.get("usage", {}))

            elif asset.get("inspection_type") == "video":
                observations.extend(
                    frame.get("usage", {})
                    for frame in asset.get("frames", [])
                    if frame.get("status") == "inspected"
                )

            for usage in observations:
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "total_tokens",
                ):
                    stats[key] += int(usage.get(key) or 0)

        ad_recommendations = analyze_creative_inspection(
            inspection,
            max_recommendations=5,
        )

        for recommendation in ad_recommendations:
            if len(recommendations) >= max_total_recommendations:
                break

            key = (
                recommendation.get("ad_variant_id"),
                recommendation.get("element"),
                recommendation.get("proposed_change"),
                str(recommendation.get("reference")),
            )

            if key in seen_recommendations:
                continue

            seen_recommendations.add(key)
            recommendations.append(recommendation)

            reference = recommendation.get("reference") or {}
            timestamp = reference.get("timestamp_ms")

            evidence.append({
                "source_id": ad_id,
                "detail": (
                    "Gemini visual inspection of the allocated ad "
                    f"creative asset: {reference.get('media_path', media_path)}."
                ),
            })

            # For video recommendations, cite the segment report that
            # identifies the inspected portion of the video.
            if timestamp is not None and segments:
                try:
                    timestamp_ms = int(timestamp)
                except (TypeError, ValueError):
                    timestamp_ms = None

                if timestamp_ms is not None:
                    segment = _nearest_video_segment(
                        segments,
                        timestamp_ms,
                    )

                    if segment:
                        segment_id = str(
                            segment.get("segment_report_id")
                            or segment.get("source_id")
                            or ""
                        )

                        if segment_id:
                            evidence.append({
                                "source_id": segment_id,
                                "detail": (
                                    f"Video segment associated with "
                                    f"{ad_id}, covering "
                                    f"{segment.get('segment_start_ms')}–"
                                    f"{segment.get('segment_end_ms')} ms; "
                                    f"the inspected frame was at "
                                    f"{timestamp_ms} ms."
                                ),
                            })

    # Deduplicate evidence while preserving order.
    unique_evidence = []
    seen_evidence = set()

    for item in evidence:
        key = (item["source_id"], item["detail"])

        if key not in seen_evidence:
            seen_evidence.add(key)
            unique_evidence.append(item)

    return recommendations, unique_evidence, stats
