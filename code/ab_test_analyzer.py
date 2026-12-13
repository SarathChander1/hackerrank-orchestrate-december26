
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
    """Select the latest report per event or metric/window."""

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

        if not reported_on or reported_on > cutoff:
            continue

        if report_type == "OutcomeReport":
            key = str(report.get("event", "")).strip()
        else:
            key = (
                f"{str(report.get('metric', '')).strip()}:"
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


def _randomization_assessment(
    assignment_methods: list[str],
) -> tuple[str, str]:
    """Assess whether assignment descriptions explicitly indicate randomization."""

    if not assignment_methods:
        return (
            "not_established",
            "No assignment method was recorded.",
        )

    normalized = [method.lower() for method in assignment_methods]

    random_terms = ("random", "randomized", "randomly")
    nonrandom_terms = (
        "non-random",
        "nonrandom",
        "not randomized",
        "not random",
        "manual assignment",
        "geographic split",
    )

    has_random = any(
        any(term in method for term in random_terms)
        for method in normalized
    )

    has_nonrandom = any(
        any(term in method for term in nonrandom_terms)
        for method in normalized
    )

    if has_random and not has_nonrandom:
        return (
            "randomization_reported",
            "Assignment descriptions explicitly report random allocation. "
            "This supports a randomized comparison, but does not establish "
            "statistical significance or eliminate every possible bias.",
        )

    if has_nonrandom:
        return (
            "not_randomized_or_unclear",
            "Assignment descriptions indicate a non-random or potentially "
            "non-random allocation method. Treat arm differences as "
            "observational rather than causal.",
        )

    return (
        "not_established",
        "The assignment descriptions do not establish random allocation.",
    )


def _format_arm_finding(
    arm_id: str,
    delivery_ids: list[str],
    spend: float,
    outcome_count: float | None,
    primary_status: str,
    secondary_numerator: float | None,
    secondary_denominator: float | None,
    secondary_value: float | None,
    secondary_window: str | None,
    secondary_status: str,
    secondary_metric: str,
    operator: str,
    limit: float | None,
    meets_limit: bool | None,
) -> str:
    if outcome_count is None:
        primary_text = (
            f"qualifying outcomes unavailable ({primary_status})"
        )
        cost_text = "cost per outcome unavailable"
    else:
        primary_text = (
            f"{outcome_count:g} qualifying outcomes ({primary_status})"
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
            f"from {secondary_numerator:g}/{secondary_denominator:g} "
            f"({secondary_status})"
        )

        if secondary_window:
            secondary_text += f", {secondary_window}-day window"

    if meets_limit is True:
        guardrail_text = f"passes {operator} {limit:g}%"
    elif meets_limit is False:
        guardrail_text = f"fails {operator} {limit:g}%"
    else:
        guardrail_text = "guardrail result cannot yet be established"

    return (
        f"{arm_id}: deliveries [{', '.join(delivery_ids)}], "
        f"spend ${spend:.2f}, {primary_text}, {cost_text}; "
        f"{secondary_text}, {guardrail_text}."
    )


def analyze_ab_tests(
    subgraph,
    request: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:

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
        assignment_methods: list[str] = []
        comparison_evidence: list[dict[str, str]] = []
        arm_results: list[dict[str, Any]] = []

        for arm_id, assignments in sorted(arms.items()):
            arm_ids.append(arm_id)

            unique_assignments: dict[str, dict[str, Any]] = {}

            for assignment in assignments:
                delivery_id = str(assignment.get("delivery_id") or "")
                unique_assignments[delivery_id] = assignment

                changed = str(
                    assignment.get("changed_element") or ""
                ).strip()
                fixed = str(
                    assignment.get("held_fixed") or ""
                ).strip()
                method = str(
                    assignment.get("assignment_method") or ""
                ).strip()

                if changed:
                    varied.add(changed)
                if fixed:
                    held_fixed.add(fixed)
                if method:
                    assignment_methods.append(method)

                source_id = str(
                    assignment.get("source_id") or ""
                )

                if source_id:
                    comparison_evidence.append({
                        "source_id": source_id,
                        "detail": (
                            f"{comparison_id}/{arm_id}: "
                            "assignment method and experimental design."
                        ),
                    })

            delivery_ids = sorted(unique_assignments)

            total_spend = 0.0
            outcome_total = 0.0
            outcome_records = 0
            outcome_pending = False
            outcome_missing = False

            secondary_groups: dict[
                int | None, dict[str, Any]
            ] = {}

            for delivery_id in delivery_ids:
                delivery_node, delivery = deliveries[delivery_id]

                spend = _as_float(delivery.get("spend_usd"))
                if spend is not None:
                    total_spend += spend

                outcome_reports = _latest_reports(
                    subgraph,
                    delivery_node,
                    "HAS_OUTCOME_REPORT",
                    "OutcomeReport",
                    cutoff,
                )

                matching_outcomes = [
                    report for report in outcome_reports
                    if str(report.get("event", "")).strip()
                    == success_event
                ]

                if not matching_outcomes:
                    outcome_missing = True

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
                                f"{comparison_id}/{arm_id}: "
                                f"{success_event}={count:g} "
                                f"for {delivery_id}."
                            ),
                        })

                secondary_reports = _latest_reports(
                    subgraph,
                    delivery_node,
                    "HAS_SECONDARY_REPORT",
                    "SecondaryReport",
                    cutoff,
                )

                matching_secondary = [
                    report for report in secondary_reports
                    if str(report.get("metric", "")).strip()
                    == secondary_metric
                ]

                if not matching_secondary:
                    continue

                for report in matching_secondary:
                    numerator = _as_float(report.get("numerator"))
                    denominator = _as_float(report.get("denominator"))
                    window = _as_float(report.get("window_days"))

                    if (
                        numerator is None
                        or denominator is None
                        or denominator <= 0
                    ):
                        continue

                    window_key = (
                        int(window) if window is not None else None
                    )

                    group = secondary_groups.setdefault(
                        window_key,
                        {
                            "numerator": 0.0,
                            "denominator": 0.0,
                            "records": 0,
                            "pending": False,
                            "missing": False,
                        },
                    )

                    group["numerator"] += numerator
                    group["denominator"] += denominator
                    group["records"] += 1

                    if report.get("availability_status") != "confirmed":
                        group["pending"] = True

                    report_id = str(
                        report.get("source_id")
                        or report.get("report_id")
                        or ""
                    )

                    if report_id:
                        comparison_evidence.append({
                            "source_id": report_id,
                            "detail": (
                                f"{comparison_id}/{arm_id}: "
                                f"{secondary_metric} "
                                f"{numerator:g}/{denominator:g}, "
                                f"{window_key}-day window, "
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

            # Only pool a single common reporting window.
            # Different windows are not directly comparable.
            valid_groups = [
                (window, group)
                for window, group in secondary_groups.items()
                if group["records"] > 0
            ]

            selected_window = None
            selected_group = None

            if len(valid_groups) == 1:
                selected_window, selected_group = valid_groups[0]
            elif len(valid_groups) > 1:
                selected_group = None

            if selected_group is None:
                secondary_numerator = None
                secondary_denominator = None
                secondary_value = None
                secondary_status = (
                    "unavailable"
                    if not valid_groups
                    else "incomparable_reporting_windows"
                )
                meets_limit = None
            else:
                secondary_numerator = selected_group["numerator"]
                secondary_denominator = selected_group["denominator"]
                secondary_value = (
                    100.0 * secondary_numerator
                    / secondary_denominator
                )
                secondary_status = (
                    "pending"
                    if selected_group["pending"]
                    else "confirmed"
                )
                meets_limit = _meets_limit(
                    secondary_value,
                    operator,
                    limit,
                )

            arm_results.append({
                "arm_id": arm_id,
                "delivery_ids": delivery_ids,
                "spend_usd": round(total_spend, 2),
                "primary": {
                    "name": success_event,
                    "value": outcome_value,
                    "unit": "outcomes",
                    "status": primary_status,
                },
                "cost_per_outcome_usd": (
                    round(total_spend / outcome_value, 2)
                    if outcome_value is not None and outcome_value > 0
                    else None
                ),
                "secondary": {
                    "name": secondary_metric,
                    "numerator": secondary_numerator,
                    "denominator": secondary_denominator,
                    "value": (
                        round(secondary_value, 4)
                        if secondary_value is not None
                        else None
                    ),
                    "unit": "percent",
                    "window_days": selected_window,
                    "status": secondary_status,
                    "operator": operator,
                    "limit": limit,
                    "meets_limit": meets_limit,
                },
            })

            arm_findings.append(
                _format_arm_finding(
                    arm_id=arm_id,
                    delivery_ids=delivery_ids,
                    spend=total_spend,
                    outcome_count=outcome_value,
                    primary_status=primary_status,
                    secondary_numerator=secondary_numerator,
                    secondary_denominator=secondary_denominator,
                    secondary_value=secondary_value,
                    secondary_window=(
                        str(selected_window)
                        if selected_window is not None
                        else None
                    ),
                    secondary_status=secondary_status,
                    secondary_metric=secondary_metric,
                    operator=operator,
                    limit=limit,
                    meets_limit=meets_limit,
                )
            )

        if not comparison_evidence:
            continue

        randomization_status, randomization_note = (
            _randomization_assessment(assignment_methods)
        )

        finding = (
            f"Primary event: {success_event}. "
            + " ".join(arm_findings)
            + f" Assignment assessment: {randomization_status}. "
            + randomization_note
            + " Results are descriptive; statistical significance "
            "has not been established."
        )

        comparisons.append({
            "status": "analyzed",
            "comparison_id": comparison_id,
            "arms": arm_ids,
            "varied": sorted(varied),
            "held_fixed": sorted(held_fixed),
            "assignment_methods": assignment_methods,
            "randomization_status": randomization_status,
            "arm_results": arm_results,
            "finding": finding,
        })

        evidence.extend(comparison_evidence)

    seen: set[tuple[str, str]] = set()
    unique_evidence: list[dict[str, str]] = []

    for item in evidence:
        key = (item["source_id"], item["detail"])
        if key not in seen:
            seen.add(key)
            unique_evidence.append(item)

    return comparisons, unique_evidence
