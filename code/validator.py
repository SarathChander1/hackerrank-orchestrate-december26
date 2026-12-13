
"""Independent validation for campaign budget allocations."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping


def _number(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric; received {value!r}")

    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite; received {value!r}")

    return result


def _candidate_key(ad_id: Any, scope_id: Any) -> tuple[str, str]:
    return str(ad_id).strip(), str(scope_id).strip()


def validate_allocation(
    allocation: Mapping[str, Any],
    budget_usd: float,
    candidate_diagnostics: list[dict[str, Any]],
    testing_only_max_budget: float = 10.0,
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """
    Independently validate an optimizer allocation.

    Raises ValueError when any hard constraint is violated.
    Returns a validation summary when all checks pass.
    """

    errors: list[str] = []

    budget = _number(budget_usd, "budget_usd")
    if budget < 0:
        errors.append("Requested budget cannot be negative.")

    allocated_reported = _number(
        allocation.get("total_allocated", 0.0),
        "total_allocated",
    )
    unallocated_reported = _number(
        allocation.get("unallocated", 0.0),
        "unallocated",
    )

    if allocated_reported < -tolerance:
        errors.append("Reported total_allocated is negative.")

    if unallocated_reported < -tolerance:
        errors.append("Reported unallocated budget is negative.")

    # Build an independent lookup from optimizer candidate diagnostics.
    candidates: dict[tuple[str, str], dict[str, Any]] = {}

    for candidate in candidate_diagnostics:
        key = _candidate_key(
            candidate.get("ad_variant_id"),
            candidate.get("scope_id"),
        )

        if not all(key):
            errors.append(f"Candidate has a missing ad/scope identifier: {candidate}")
            continue

        if key in candidates:
            errors.append(f"Duplicate candidate diagnostic: {key}")
            continue

        candidates[key] = candidate

    rows = allocation.get("allocations", [])
    if not isinstance(rows, list):
        errors.append("allocation.allocations must be a list.")
        rows = []

    pair_allocations: dict[tuple[str, str], float] = defaultdict(float)
    scope_allocations: dict[str, float] = defaultdict(float)
    total_allocated = 0.0
    testing_allocated = 0.0
    allocated_pairs = set()

    for index, item in enumerate(rows):
        if not isinstance(item, Mapping):
            errors.append(f"Allocation row {index} is not an object.")
            continue

        ad_id = item.get("ad_variant_id")
        scope = item.get("scope")

        if not isinstance(scope, Mapping):
            errors.append(f"Allocation row {index} has no valid scope object.")
            continue

        scope_id = scope.get("scope_id")
        key = _candidate_key(ad_id, scope_id)

        if not all(key):
            errors.append(f"Allocation row {index} has missing ad_variant_id or scope_id.")
            continue

        try:
            amount = _number(item.get("allocation_usd"), f"allocation row {index} amount")
        except ValueError as exc:
            errors.append(str(exc))
            continue

        if amount < -tolerance:
            errors.append(f"Negative allocation for {key}: {amount}.")
            continue

        if amount <= tolerance:
            errors.append(f"Allocation row {index} contains a zero or negligible allocation.")
            continue

        if key in allocated_pairs:
            errors.append(f"Duplicate allocation rows for {key}.")
        allocated_pairs.add(key)

        candidate = candidates.get(key)
        if candidate is None:
            errors.append(f"Allocated placement {key} is absent from candidate diagnostics.")
            continue

        status = str(candidate.get("status", "")).strip().lower()
        if candidate.get("scope_eligible") is not True:
            errors.append(
                f"Placement {key} does not have confirmed scope eligibility."
            )
            continue
        if status not in {"eligible", "testing_only"}:
            errors.append(
                f"Placement {key} is not spend-eligible; status={status!r}."
            )
            continue

        if status == "testing_only":
            testing_allocated += amount

        # Validate the placement-level cap, which is the lower of the
        # scope cap and exact ad/scope AdLimit cap.
        placement_cap = candidate.get("placement_cap_usd")
        if placement_cap is not None:
            cap = _number(placement_cap, f"placement cap for {key}")
            if amount - cap > tolerance:
                errors.append(
                    f"Placement cap exceeded for {key}: "
                    f"allocated={amount:.2f}, cap={cap:.2f}."
                )
        max_spend = candidate.get("max_spend_usd")

        if max_spend is not None:
            cap = _number(max_spend, f"effective max spend for {key}")
            if amount - cap > tolerance:
                errors.append(
                    f"Effective candidate cap exceeded for {key}: "
                    f"allocated={amount:.2f}, cap={cap:.2f}."
        )
        ad_limit_cap = candidate.get("ad_limit_cap_usd")
        if ad_limit_cap is not None:
            cap = _number(ad_limit_cap, f"ad limit cap for {key}")
            if amount - cap > tolerance:
                errors.append(
                    f"AdLimit exceeded for {key}: "
                    f"allocated={amount:.2f}, cap={cap:.2f}."
                )

        scope_cap = candidate.get("scope_cap_usd")
        if scope_cap is not None:
            cap = _number(scope_cap, f"scope cap for {key}")
            if amount - cap > tolerance:
                errors.append(
                    f"Scope cap individually exceeded for {key}: "
                    f"allocated={amount:.2f}, cap={cap:.2f}."
                )

        pair_allocations[key] += amount
        scope_allocations[key[1]] += amount
        total_allocated += amount

    # Shared scope caps must be checked across ALL ads allocated in a scope.
    scope_caps: dict[str, float] = {}

    for key, candidate in candidates.items():
        raw_cap = candidate.get("scope_cap_usd")
        if raw_cap is None:
            continue

        cap = _number(raw_cap, f"scope cap for {key}")
        scope_id = key[1]

        if scope_id in scope_caps and abs(scope_caps[scope_id] - cap) > tolerance:
            errors.append(
                f"Inconsistent scope cap diagnostics for scope {scope_id}: "
                f"{scope_caps[scope_id]} vs {cap}."
            )
        else:
            scope_caps[scope_id] = cap

    for scope_id, amount in scope_allocations.items():
        cap = scope_caps.get(scope_id)
        if cap is not None and amount - cap > tolerance:
            errors.append(
                f"Shared scope cap exceeded for {scope_id}: "
                f"combined allocation={amount:.2f}, cap={cap:.2f}."
            )

    # The testing budget is a GLOBAL ceiling across testing-only placements.
    test_cap = _number(testing_only_max_budget, "testing_only_max_budget")
    if test_cap < 0:
        errors.append("Testing-only budget cap cannot be negative.")
    elif testing_allocated - test_cap > tolerance:
        errors.append(
            f"Testing-only budget exceeded: "
            f"allocated={testing_allocated:.2f}, cap={test_cap:.2f}."
        )

    # Independently reconcile the allocation rows and reported totals.
    if abs(total_allocated - allocated_reported) > tolerance:
        errors.append(
            f"Allocation rows sum to {total_allocated:.2f}, "
            f"but optimizer reports {allocated_reported:.2f}."
        )

    if abs(total_allocated + unallocated_reported - budget) > tolerance:
        errors.append(
            f"Budget reconciliation failed: allocated rows "
            f"{total_allocated:.2f} + unallocated "
            f"{unallocated_reported:.2f} != budget {budget:.2f}."
        )

    if abs(allocated_reported + unallocated_reported - budget) > tolerance:
        errors.append(
            "Optimizer-reported allocation and unallocated values "
            "do not reconcile to the requested budget."
        )

    if total_allocated - budget > tolerance:
        errors.append(
            f"Total allocation exceeds requested budget: "
            f"{total_allocated:.2f} > {budget:.2f}."
        )

    if errors:
        raise ValueError(
            "ALLOCATION VALIDATION FAILED:\n- "
            + "\n- ".join(errors)
        )

    return {
        "valid": True,
        "requested_budget_usd": round(budget, 2),
        "allocated_usd": round(total_allocated, 2),
        "unallocated_usd": round(unallocated_reported, 2),
        "allocated_pairs": len(allocated_pairs),
        "testing_only_allocated_usd": round(testing_allocated, 2),
        "testing_only_budget_cap_usd": round(test_cap, 2),
        "checks_passed": [
            "non_negative_allocations",
            "candidate_eligibility",
            "placement_caps",
            "ad_limit_caps",
            "shared_scope_caps",
            "testing_only_global_budget",
            "allocation_row_reconciliation",
            "reported_budget_reconciliation",
        ],
    }
