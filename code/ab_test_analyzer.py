
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _date_text(value: Any) -> str:
    return "" if value is None else str(value)[:10]


def _meets_limit(
    value: float | None,
    operator: str | None,
    limit: float | None,
) -> bool | None:
    if value is None or operator is None or limit is None:
        return None

    if operator == "<=":
        return value <= limit
    if operator == "<":
        return value < limit
    if operator == ">=":
        return value >= limit
    if operator == ">":
        return value > limit
    if operator in {"=", "=="}:
        return value == limit

    return None


def _latest_reports(
    subgraph,
    delivery_node: str,
    relation: str,
    report_type: str,
    cutoff: str,
) -> list[dict[str, Any]]:
    """Return the latest published report for each metric/event."""

    latest: dict[str, dict[str, Any]] = {}

    for _, target, _, edge in subgraph.out_edges(
        delivery_node,
        keys=True,
        data=True,
    ):
        if edge.get("relation") != relation:
            continue

        if not subgraph.has_node(target):
            continue

        report = dict(subgraph.nodes[target])

        if report.get("type") != report_type:
            continue

        reported_on = _date_text(report.get("reported_on"))

        # A report without a publication date cannot support
        # a point-in-time decision.
        if not reported_on or reported_on > cutoff:
            continue

        if report_type == "OutcomeReport":
            key = str(report.get("event", ""))
        else:
            key = (
                f"{report.get('metric', '')}:"
                f"{report.get('window_days', '')}"
            )

        if not key.strip(":"):
            continue

        previous = latest.get(key)

        if previous is None or (
            reported_on > _date_text(previous.get("reported_on"))
        ):
            latest[key] = report

    return list(latest.values())


def _format_arm_finding(
    arm_id: str,
    delivery_ids: list[str],
    spend: float,
    outcome_count: float | None,
    primary_status: str,
    secondary_value: float | None,
    secondary_status: str,
    secondary_metric: str,
    operator: str,
    limit: float | None,
    meets_limit: bool | None,
) -> str:
    delivery_text = ", ".join(delivery_ids)

    if outcome_count is None:
        primary_text = (
            f"qualifying outcomes unavailable ({primary_status})"
        )
        cost_text = "cost per outcome unavailable"
    else:
        primary_text = (
            f"{outcome_count:g} qualifying outcomes "
            f"({primary_status})"
        )
        cost_text = (
            f"${spend / outcome_count:.2f} per outcome"
            if outcome_count > 0
            else "cost per outcome unavailable because outcomes were zero"
        )

    if secondary_value is None:
        secondary_text = (
            f"{secondary_metric} unavailable ({secondary_status})"
        )
    else:
        secondary_text = (
            f"{secondary_metric}={secondary_value:.2f}% "
            f"({secondary_status})"
        )

    if meets_limit is True:
        guardrail_text = f"passes {operator} {limit:g}%"
    elif meets_limit is False:
        guardrail_text = f"fails {operator} {limit:g}%"
    else:
        guardrail_text = "guardrail result cannot yet be established"

    return (
        f"{arm_id}: deliveries [{delivery_text}], "
        f"spend ${spend:.2f}, {primary_text}, {cost_text}; "
        f"{secondary_text}, {guardrail_text}."
    )


def analyze_ab_tests(
    subgraph,
    request: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """
    Analyze case-specific A/B tests already filtered by SubgraphExtractor.

    Returns:
        comparisons: objects suitable for comparisons_json
        evidence: source_id/detail objects for evidence_refs_json
    """

    cutoff = _date_text(request.get("as_of"))
    success_event = str(request.get("success_event") or "").strip()
    secondary_metric = str(
        request.get("secondary_metric") or ""
    ).strip()

    operator = str(
        request.get("secondary_operator") or ""
    ).strip()

    limit = _as_float(request.get("secondary_limit_pct"))

    deliveries: dict[str, tuple[str, dict[str, Any]]] = {}

    for node_id, attrs in subgraph.nodes(data=True):
        if attrs.get("type") != "Delivery":
            continue

        delivery_id = str(attrs.get("delivery_id") or "")
        if delivery_id:
            deliveries[delivery_id] = (node_id, dict(attrs))

    assignments_by_comparison: dict[
        str, dict[str, list[dict[str, Any]]]
    ] = defaultdict(lambda: defaultdict(list))

    for _, attrs in subgraph.nodes(data=True):
        if attrs.get("type") != "ABTestAssignment":
            continue

        reported_on = _date_text(attrs.get("reported_on"))

        if not reported_on or reported_on > cutoff:
            continue

        comparison_id = str(attrs.get("comparison_id") or "")
        arm_id = str(attrs.get("arm_id") or "")
        delivery_id = str(attrs.get("delivery_id") or "")

        if not comparison_id or not arm_id:
            continue

        if delivery_id not in deliveries:
            continue

        assignments_by_comparison[comparison_id][arm_id].append(
            dict(attrs)
        )

    comparisons: list[dict[str, Any]] = []
    evidence: list[dict[str, str]] = []

    for comparison_id, arms in sorted(
        assignments_by_comparison.items()
    ):
        if len(arms) < 2:
            continue

        arm_findings: list[str] = []
        arm_ids: list[str] = []
        varied: set[str] = set()
        held_fixed: set[str] = set()
        comparison_evidence: list[dict[str, str]] = []

        for arm_id, assignments in sorted(arms.items()):
            arm_ids.append(arm_id)

            unique_assignments: dict[str, dict[str, Any]] = {}

            for assignment in assignments:
                delivery_id = str(assignment.get("delivery_id"))
                unique_assignments[delivery_id] = assignment

                changed = str(
                    assignment.get("changed_element") or ""
                ).strip()
                fixed = str(
                    assignment.get("held_fixed") or ""
                ).strip()

                if changed:
                    varied.add(changed)
                if fixed:
                    held_fixed.add(fixed)

                source_id = str(
                    assignment.get("source_id") or ""
                )

                if source_id:
                    comparison_evidence.append({
                        "source_id": source_id,
                        "detail": (
                            f"{comparison_id} / {arm_id}: "
                            "A/B assignment and experimental design."
                        ),
                    })

            delivery_ids = sorted(unique_assignments)
            total_spend = 0.0
            outcome_total = 0.0
            outcome_records = 0
            outcome_pending = False
            outcome_missing = False

            secondary_numerator = 0.0
            secondary_denominator = 0.0
            secondary_records = 0
            secondary_pending = False
            secondary_missing = False

            for delivery_id in delivery_ids:
                delivery_node, delivery = deliveries[delivery_id]

                spend = _as_float(delivery.get("spend_usd"))
                if spend is not None:
                    total_spend += spend

                # Primary outcome: use only the requested success event.
                outcome_reports = _latest_reports(
                    subgraph,
                    delivery_node,
                    "HAS_OUTCOME_REPORT",
                    "OutcomeReport",
                    cutoff,
                )

                matching_outcomes = [
                    report
                    for report in outcome_reports
                    if str(report.get("event", "")).strip()
                    == success_event
                ]

                if not matching_outcomes:
                    outcome_missing = True
                else:
                    for report in matching_outcomes:
                        count = _as_float(report.get("count"))

                        if count is None:
                            outcome_missing = True
                            continue

                        outcome_records += 1
                        outcome_total += count

                        if report.get("availability_status") != "confirmed":
                            outcome_pending = True

                        report_id = str(
                            report.get("source_id")
                            or report.get("report_id")
                            or ""
                        )

                        if report_id:
                            comparison_evidence.append({
                                "source_id": report_id,
                                "detail": (
                                    f"{comparison_id} / {arm_id}: "
                                    f"{success_event}={count:g} "
                                    f"for {delivery_id}."
                                ),
                            })

                # Secondary metric: pool counts, never average rates.
                secondary_reports = _latest_reports(
                    subgraph,
                    delivery_node,
                    "HAS_SECONDARY_REPORT",
                    "SecondaryReport",
                    cutoff,
                )

                matching_secondary = [
                    report
                    for report in secondary_reports
                    if str(report.get("metric", "")).strip()
                    == secondary_metric
                ]

                if not matching_secondary:
                    secondary_missing = True
                else:
                    for report in matching_secondary:
                        numerator = _as_float(
                            report.get("numerator")
                        )
                        denominator = _as_float(
                            report.get("denominator")
                        )

                        if (
                            numerator is None
                            or denominator is None
                            or denominator <= 0
                        ):
                            secondary_missing = True
                            continue

                        secondary_records += 1
                        secondary_numerator += numerator
                        secondary_denominator += denominator

                        if report.get("availability_status") != "confirmed":
                            secondary_pending = True

                        report_id = str(
                            report.get("source_id")
                            or report.get("report_id")
                            or ""
                        )

                        if report_id:
                            comparison_evidence.append({
                                "source_id": report_id,
                                "detail": (
                                    f"{comparison_id} / {arm_id}: "
                                    f"{metric if (metric := secondary_metric) else 'secondary metric'} "
                                    f"had {numerator:g}/{denominator:g} "
                                    f"for {delivery_id}."
                                ),
                            })

            primary_status = (
                "unavailable"
                if outcome_records == 0
                else "pending"
                if outcome_pending or outcome_missing
                else "confirmed"
            )

            outcome_value = (
                outcome_total if outcome_records > 0 else None
            )

            secondary_status = (
                "unavailable"
                if secondary_records == 0
                else "pending"
                if secondary_pending or secondary_missing
                else "confirmed"
            )

            secondary_value = (
                100.0 * secondary_numerator / secondary_denominator
                if secondary_records > 0 and secondary_denominator > 0
                else None
            )

            meets_limit = _meets_limit(
                secondary_value,
                operator,
                limit,
            )

            arm_findings.append(
                _format_arm_finding(
                    arm_id=arm_id,
                    delivery_ids=delivery_ids,
                    spend=total_spend,
                    outcome_count=outcome_value,
                    primary_status=primary_status,
                    secondary_value=secondary_value,
                    secondary_status=secondary_status,
                    secondary_metric=secondary_metric,
                    operator=operator,
                    limit=limit,
                    meets_limit=meets_limit,
                )
            )

        if not comparison_evidence:
            continue

        finding = (
            f"Primary event: {success_event}. "
            + " ".join(arm_findings)
        )

        comparisons.append({
            "status": "analyzed",
            "comparison_id": comparison_id,
            "arms": arm_ids,
            "varied": sorted(varied),
            "held_fixed": sorted(held_fixed),
            "finding": finding,
        })

        evidence.extend(comparison_evidence)

    # Remove duplicate evidence records while preserving order.
    seen: set[tuple[str, str]] = set()
    unique_evidence: list[dict[str, str]] = []

    for item in evidence:
        key = (item["source_id"], item["detail"])
        if key not in seen:
            seen.add(key)
            unique_evidence.append(item)

    return comparisons, unique_evidence
