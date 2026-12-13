
import math
from collections import defaultdict


def validate_fixed_option_selection(
    selected_option_ids,
    available_options,
    budget_usd,
    secondary_limit_pct=None,
    market_uninstall_cap_pct=None,
    executed_components=None,
    tolerance=0.01,
):
    """
    Validate a selection of fixed, indivisible booking options.

    Parameters
    ----------
    selected_option_ids:
        List of selected option IDs.

    available_options:
        Full option catalogue returned by constraint_parser.

    budget_usd:
        Total available budget.

    secondary_limit_pct:
        Maximum combined uninstall percentage.

    market_uninstall_cap_pct:
        Maximum uninstall percentage per market.

    executed_components:
        Optional actual execution records. Each record should contain:
        option_id, market, ad_variant_id, spend_usd.

        If supplied, these must exactly match the full components
        of the selected fixed options.
    """

    violations = []
    warnings = []

    # ---------------------------------------------------------
    # 1. Basic input validation
    # ---------------------------------------------------------

    try:
        budget = float(budget_usd)
    except (TypeError, ValueError):
        return {
            "valid": False,
            "violations": ["Invalid budget value."],
            "warnings": [],
            "metrics": {},
        }

    if not math.isfinite(budget) or budget < 0:
        return {
            "valid": False,
            "violations": ["Budget must be a finite, non-negative number."],
            "warnings": [],
            "metrics": {},
        }

    if len(selected_option_ids) != len(set(selected_option_ids)):
        violations.append("Duplicate option IDs were selected.")

    option_lookup = {
        option["option_id"]: option
        for option in available_options
    }

    unknown_ids = [
        option_id
        for option_id in selected_option_ids
        if option_id not in option_lookup
    ]

    if unknown_ids:
        violations.append(
            f"Unknown option IDs selected: {unknown_ids}"
        )

    selected_options = [
        option_lookup[option_id]
        for option_id in selected_option_ids
        if option_id in option_lookup
    ]

    # ---------------------------------------------------------
    # 2. Validate indivisible bookings and calculate spend
    # ---------------------------------------------------------

    total_spend = 0.0
    total_installs = 0
    total_uninstalls = 0

    market_metrics = defaultdict(
        lambda: {
            "spend_usd": 0.0,
            "installs": 0,
            "uninstalls": 0,
        }
    )

    expected_components = []

    for option in selected_options:
        option_id = option["option_id"]
        components = option.get("components", [])

        if not components:
            violations.append(
                f"{option_id}: option has no booking components."
            )
            continue

        component_spend = 0.0

        for component in components:
            try:
                spend = float(component["spend_usd"])
                installs = int(component.get("projected_installs", 0))
                uninstalls = int(component.get("projected_uninstalls", 0))
            except (TypeError, ValueError, KeyError):
                violations.append(
                    f"{option_id}: invalid component values."
                )
                continue

            if (
                not math.isfinite(spend)
                or spend <= 0
                or installs < 0
                or uninstalls < 0
                or uninstalls > installs
            ):
                violations.append(
                    f"{option_id}: invalid spend or projection values."
                )
                continue

            component_spend += spend

            market = component.get("market", "Unknown")

            market_metrics[market]["spend_usd"] += spend
            market_metrics[market]["installs"] += installs
            market_metrics[market]["uninstalls"] += uninstalls

            total_installs += installs
            total_uninstalls += uninstalls

            expected_components.append({
                "option_id": option_id,
                "market": market,
                "ad_variant_id": component["ad_variant_id"],
                "spend_usd": round(spend, 2),
            })

        declared_spend = float(option["total_spend_usd"])

        if abs(component_spend - declared_spend) > tolerance:
            violations.append(
                f"{option_id}: component spend "
                f"(${component_spend:.2f}) does not match "
                f"declared option spend (${declared_spend:.2f})."
            )

        total_spend += declared_spend

    # ---------------------------------------------------------
    # 3. Budget validation
    # ---------------------------------------------------------

    unallocated_budget = budget - total_spend

    if total_spend > budget + tolerance:
        violations.append(
            f"Selected options cost ${total_spend:.2f}, "
            f"exceeding the ${budget:.2f} budget."
        )

    # ---------------------------------------------------------
    # 4. Conflict validation
    # ---------------------------------------------------------

    selected_ids = set(selected_option_ids)

    for option in selected_options:
        option_id = option["option_id"]

        for conflicting_id in option.get("conflicts_with", []):
            if conflicting_id in selected_ids and option_id < conflicting_id:
                violations.append(
                    f"Conflicting options selected together: "
                    f"{option_id} and {conflicting_id}."
                )

    # ---------------------------------------------------------
    # 5. Market-level uninstall guardrail
    # ---------------------------------------------------------

    market_results = {}

    for market, values in market_metrics.items():
        installs = values["installs"]
        uninstalls = values["uninstalls"]

        rate = (
            (uninstalls / installs) * 100
            if installs > 0
            else None
        )

        market_results[market] = {
            "spend_usd": round(values["spend_usd"], 2),
            "installs": installs,
            "uninstalls": uninstalls,
            "uninstall_rate_pct": (
                round(rate, 4) if rate is not None else None
            ),
        }

        if installs == 0 and uninstalls > 0:
            violations.append(
                f"{market}: uninstalls reported without installs."
            )

        if (
            market_uninstall_cap_pct is not None
            and rate is not None
            and rate > float(market_uninstall_cap_pct) + 1e-9
        ):
            violations.append(
                f"{market}: uninstall rate {rate:.2f}% "
                f"exceeds the {market_uninstall_cap_pct}% market cap."
            )

    # ---------------------------------------------------------
    # 6. Combined secondary guardrail
    # ---------------------------------------------------------

    combined_rate = (
        (total_uninstalls / total_installs) * 100
        if total_installs > 0
        else None
    )

    if (
        secondary_limit_pct is not None
        and combined_rate is not None
        and combined_rate > float(secondary_limit_pct) + 1e-9
    ):
        violations.append(
            f"Combined uninstall rate {combined_rate:.2f}% "
            f"exceeds the {secondary_limit_pct}% secondary limit."
        )

    if (
        secondary_limit_pct is not None
        and total_installs == 0
        and selected_options
    ):
        violations.append(
            "Cannot verify the combined uninstall limit: "
            "no projected installs are available."
        )

    # ---------------------------------------------------------
    # 7. Verify actual execution is not prorated
    # ---------------------------------------------------------

    if executed_components is not None:

        def component_key(component):
            return (
                component["option_id"],
                str(component["market"]).strip().lower(),
                str(component["ad_variant_id"]).strip().lower(),
                round(float(component["spend_usd"]), 2),
            )

        expected = sorted(
            component_key(component)
            for component in expected_components
        )

        actual = sorted(
            component_key(component)
            for component in executed_components
        )

        if expected != actual:
            violations.append(
                "Executed bookings do not match the complete "
                "selected fixed options. Partial, missing, or "
                "additional components were detected."
            )

    # ---------------------------------------------------------
    # 8. Final report
    # ---------------------------------------------------------

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "warnings": warnings,
        "metrics": {
            "selected_option_ids": list(selected_option_ids),
            "total_spend_usd": round(total_spend, 2),
            "unallocated_budget_usd": round(
                max(0.0, unallocated_budget), 2
            ),
            "budget_overrun_usd": round(
                max(0.0, -unallocated_budget), 2
            ),
            "budget_usd": round(budget, 2),
            "combined_installs": total_installs,
            "combined_uninstalls": total_uninstalls,
            "combined_uninstall_rate_pct": (
                round(combined_rate, 4)
                if combined_rate is not None
                else None
            ),
            "market_metrics": market_results,
            "indivisible_booking_check": (
                "passed" if executed_components is not None
                and not any(
                    "Executed bookings" in v for v in violations
                )
                else "not_checked" if executed_components is None
                else "failed"
            ),
        },
    }
