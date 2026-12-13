
"""
Parses explicit booking and experiment constraints from marketing requests.

This module extracts constraints only. It does NOT make allocation decisions.
The optimizer and independent validator must enforce the returned constraints.
"""

from __future__ import annotations

import re
from typing import Any, Optional


MONEY_RE = r"\$\s*([\d,]+(?:\.\d+)?)"
PERCENT_RE = r"(\d+(?:\.\d+)?)\s*%"


def _add_option_conflicts(options):
    """
    Add symmetric conflicts between options that book the same
    market + ad variant.

    Example:
      Seattle standalone conflicts with the bundle because both
      book Seattle/ad_13.
    """
    option_keys = {}

    for option in options:
        option_id = option["option_id"]
        keys = set()

        for component in option.get("components", []):
            market = str(component.get("market", "")).strip().lower()
            ad_id = str(component.get("ad_variant_id", "")).strip().lower()

            if market and ad_id:
                keys.add((market, ad_id))

        option_keys[option_id] = keys

    for option in options:
        option_id = option["option_id"]
        conflicts = []

        for other in options:
            other_id = other["option_id"]

            if other_id == option_id:
                continue

            # Shared market + ad booking means these options overlap.
            if option_keys[option_id] & option_keys[other_id]:
                conflicts.append(other_id)

        option["conflicts_with"] = sorted(conflicts)

    return options
def _number(value: str) -> float:
    return float(value.replace(",", ""))


def _find_money(pattern: str, text: str) -> Optional[float]:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    return _number(match.group(1)) if match else None


def _find_percentage(pattern: str, text: str) -> Optional[float]:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    return float(match.group(1)) if match else None


def _parse_fixed_options(question: str) -> list[dict[str, Any]]:
    """
    Extracts the fixed standalone and bundled booking options.

    Supported format:
      Seattle video: spend $60 on ad_13 in Seattle ...
      Boston text: spend $60 on ad_12 in Boston ...
      Two-market bundle: spend $42 on Seattle ad_13 ...
          and $58 on Boston ad_12 ...

    Bundle spend is calculated from its component spends.
    """

    options: list[dict[str, Any]] = []

    standalone_specs = [
        {
            "name": "seattle_video",
            "pattern": (
                r"Seattle video:\s*spend\s*" + MONEY_RE +
                r"\s*on\s*(ad_[A-Za-z0-9_-]+)\s*in\s*Seattle"
                r"\s*for\s*(\d+)\s*qualifying orders?"
                r"\s*from\s*(\d+)\s*installs?"
                r"\s*with\s*(\d+)\s*expected uninstalls?"
            ),
            "market": "Seattle",
        },
        {
            "name": "boston_text",
            "pattern": (
                r"Boston text:\s*spend\s*" + MONEY_RE +
                r"\s*on\s*(ad_[A-Za-z0-9_-]+)\s*in\s*Boston"
                r"\s*for\s*(\d+)\s*qualifying orders?"
                r"\s*from\s*(\d+)\s*installs?"
                r"\s*with\s*(\d+)\s*expected uninstalls?"
            ),
            "market": "Boston",
        },
    ]

    # Standalone options
    for spec in standalone_specs:
        match = re.search(
            spec["pattern"],
            question,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if not match:
            continue

        spend, ad_id, outcomes, installs, uninstalls = match.groups()

        spend_value = _number(spend)
        outcome_value = int(outcomes)

        options.append({
            "option_id": spec["name"],
            "option_type": "standalone",
            "components": [{
                "market": spec["market"],
                "ad_variant_id": ad_id,
                "spend_usd": spend_value,
                "projected_outcomes": outcome_value,
                "projected_installs": int(installs),
                "projected_uninstalls": int(uninstalls),
            }],
            "total_spend_usd": spend_value,
            "projected_outcomes": outcome_value,
        })

    # Bundle: the first amount belongs to the Seattle component,
    # NOT to the entire bundle.
    
    
    # Bundle: the first amount belongs to the Seattle component,
    # NOT to the entire bundle.

    bundle_pattern = (
        r"Two-market bundle:\s*"
        r"spend\s*" + MONEY_RE +
        r"\s*on\s*Seattle\s*(ad_[A-Za-z0-9_-]+)"
        r"\s*for\s*(\d+)\s*qualifying orders?"
        r"\s*and\s*" + MONEY_RE +
        r"\s*on\s*Boston\s*(ad_[A-Za-z0-9_-]+)"
        r"\s*for\s*(\d+)"
        r"(?:\s*qualifying orders?)?"
    )


    bundle_match = re.search(
        bundle_pattern,
        question,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if bundle_match:
        (
            seattle_spend,
            seattle_ad,
            seattle_outcomes,
            boston_spend,
            boston_ad,
            boston_outcomes,
        ) = bundle_match.groups()

        # Extract market-specific bundle projections.
        metrics_pattern = (
            r"bundle\s+projects?\s*"
            r"(\d+)\s*uninstalls?"
            r"\s*from\s*(\d+)\s*Seattle installs?"
            r"\s*and\s*(\d+)"
            r"\s*from\s*(\d+)\s*Boston installs?"
        )

        metrics_match = re.search(
            metrics_pattern,
            question,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if metrics_match:
            (
                seattle_uninstalls,
                seattle_installs,
                boston_uninstalls,
                boston_installs,
            ) = map(int, metrics_match.groups())

            s_spend = _number(seattle_spend)
            b_spend = _number(boston_spend)

            s_outcomes = int(seattle_outcomes)
            b_outcomes = int(boston_outcomes)

            options.append({
                "option_id": "two_market_bundle",
                "option_type": "bundle",
                "components": [
                    {
                        "market": "Seattle",
                        "ad_variant_id": seattle_ad,
                        "spend_usd": s_spend,
                        "projected_outcomes": s_outcomes,
                        "projected_installs": seattle_installs,
                        "projected_uninstalls": seattle_uninstalls,
                    },
                    {
                        "market": "Boston",
                        "ad_variant_id": boston_ad,
                        "spend_usd": b_spend,
                        "projected_outcomes": b_outcomes,
                        "projected_installs": boston_installs,
                        "projected_uninstalls": boston_uninstalls,
                    },
                ],
                "total_spend_usd": s_spend + b_spend,
                "projected_outcomes": s_outcomes + b_outcomes,
            })

    return options


def parse_request_constraints(
    question: str,
    budget_usd: Optional[float] = None,
    objective: Optional[str] = None,
) -> dict[str, Any]:

    q = question or ""
    q_lower = q.lower()

    # ---------------------------------------------------------
    # 1. Booking mode
    # ---------------------------------------------------------

    no_partial_blocks = bool(re.search(
        r"\bno partial blocks?\b"
        r"|\bcomplete block at its signed amount\b"
        r"|\bblocks? cannot be prorated\b",
        q_lower,
    ))

    full_budget_alternatives = bool(re.search(
        r"\bfull[- ]budget alternatives?\b",
        q_lower,
    ))

    at_most_one = bool(re.search(
        r"\bat most one\b"
        r"|\bcan reserve only one\b"
        r"|\bbook at most one\b"
        r"|\buse at most one\b",
        q_lower,
    ))

    if full_budget_alternatives:
        booking_mode = "full_budget_alternatives"
    elif no_partial_blocks:
        booking_mode = "indivisible_booking"
    else:
        booking_mode = "continuous"

    # ---------------------------------------------------------
    # 2. Projection rules
    # ---------------------------------------------------------

    uses_quote_projection = bool(re.search(
        r"divide its quoted budget by the historical spend"
        r".*?multiply.*?qualifying outcomes",
        q_lower,
        flags=re.DOTALL,
    ))

    round_projected_outcomes_down = bool(re.search(
        r"round the projected (?:count|counts) down",
        q_lower,
    ))

    # ---------------------------------------------------------
    # 3. Net-value rules
    # ---------------------------------------------------------

    leave_budget_if_no_positive_value = bool(re.search(
        r"leave the budget unallocated"
        r".*?if neither offers positive net value",
        q_lower,
        flags=re.DOTALL,
    ))

    subtract_media_cost_from_contribution = bool(re.search(
        r"subtract the reservation price from total contribution",
        q_lower,
    ))

    subtract_per_order_incentive = bool(re.search(
        r"subtract the per-order incentive",
        q_lower,
    ))

    # ---------------------------------------------------------
    # 4. Minimum-size A/B test constraints
    # ---------------------------------------------------------

    minimum_arm_spend = _find_money(
        r"at least\s*" + MONEY_RE + r"\s*of media per arm",
        q,
    )

    setup_fee = _find_money(
        r"plus a one-time\s*" + MONEY_RE + r"\s*setup fee",
        q,
    )

    requires_separate_test_slot = bool(re.search(
        r"\bseparate test slot\b",
        q_lower,
    ))

    test_constraints = {
        "requires_separate_test_slot": requires_separate_test_slot,
        "minimum_media_per_arm_usd": minimum_arm_spend,
        "one_time_setup_fee_usd": setup_fee or 0.0,
        "minimum_total_test_budget_usd": (
            2 * minimum_arm_spend + (setup_fee or 0.0)
            if minimum_arm_spend is not None
            else None
        ),
    }

    # ---------------------------------------------------------
    # 5. Fixed booking options
    # ---------------------------------------------------------

    fixed_options = _parse_fixed_options(q)
    fixed_options = _add_option_conflicts(fixed_options)
    # ---------------------------------------------------------
    # 6. Explicit guardrails
    # ---------------------------------------------------------

    secondary_limit_pct = _find_percentage(
        r"apply the\s*" + PERCENT_RE + r"\s*secondary limit",
        q,
    )

    market_uninstall_cap_pct = _find_percentage(
        PERCENT_RE + r"\s*uninstall cap in every funded market",
        q,
    )

    # ---------------------------------------------------------
    # 7. Final normalized result
    # ---------------------------------------------------------

    result = {
        "booking_mode": booking_mode,
        "max_bookings": 1 if at_most_one else None,
        "no_partial_blocks": no_partial_blocks,
        "full_budget_alternatives": full_budget_alternatives,

        "projection": {
            "uses_signed_quote_projection": uses_quote_projection,
            "round_projected_outcomes_down": round_projected_outcomes_down,
        },

        "net_value_rules": {
            "leave_budget_unallocated_if_no_positive_value":
                leave_budget_if_no_positive_value,
            "subtract_media_cost_from_contribution":
                subtract_media_cost_from_contribution,
            "subtract_per_order_incentive":
                subtract_per_order_incentive,
        },

        "testing": test_constraints,

        "fixed_options": {
            "has_fixed_options": bool(fixed_options),
            "options": fixed_options,
            "buy_each_option_at_most_once": bool(re.search(
                r"buy each option at most once",
                q_lower,
            )),
            "options_cannot_be_prorated": bool(re.search(
                r"cannot be prorated",
                q_lower,
            )),
            "overlapping_options": bool(re.search(
                r"\boverlaps?\b",
                q_lower,
            )),
        },

        "explicit_guardrails": {
            "secondary_limit_pct": secondary_limit_pct,
            "market_uninstall_cap_pct": market_uninstall_cap_pct,
        },

        "request_context": {
            "budget_usd": budget_usd,
            "objective": objective,
        },
    }

    return result


if __name__ == "__main__":

    examples = [
        {
            "case_id": "case_54",
            "question": (
                "Book at most one complete block at its signed amount. "
                "No partial blocks. For each block, divide its quoted "
                "budget by the historical spend on that ad and multiply "
                "by the qualifying outcomes from that same delivery. "
                "Round the projected count down to a whole outcome."
            ),
        },
        {
            "case_id": "case_59",
            "question": (
                "The reservations are full-budget alternatives. Use at "
                "most one and leave the budget unallocated if neither "
                "offers positive net value."
            ),
        },
        {
            "case_id": "case_121",
            "question": (
                "Assess a separate test slot in California. A useful "
                "comparison requires at least $27 of media per arm "
                "plus a one-time $6 setup fee."
            ),
        },
        {
            "case_id": "starbucks_fixed_options",
            "question": (
                "Build tomorrow's Starbucks rollout. The signed media "
                "plan offers three fixed booking options. "
                "Seattle video: spend $60 on ad_13 in Seattle for "
                "12 qualifying orders from 20 installs with 3 expected "
                "uninstalls. "
                "Boston text: spend $60 on ad_12 in Boston for "
                "8 qualifying orders from 20 installs with 1 expected "
                "uninstall. "
                "Two-market bundle: spend $42 on Seattle ad_13 for "
                "10 qualifying orders and $58 on Boston ad_12 for "
                "7. The bundle projects 1 uninstall from 12 Seattle "
                "installs and 1 from 18 Boston installs. "
                "Buy each option at most once. The bundle overlaps "
                "both standalone buys. The booking options and projected "
                "counts are fixed and cannot be prorated. "
                "Apply the 10% secondary limit to the rollout. "
                "There is also a 12% uninstall cap in every funded market."
            ),
        },
    ]

    for example in examples:
        parsed = parse_request_constraints(
            question=example["question"],
            budget_usd=150,
        )

        print(f"\n{example['case_id']}")
        print(parsed)

        if example["case_id"] == "starbucks_fixed_options":
            print("\nFIXED OPTION SUMMARY")
            for option in parsed["fixed_options"]["options"]:
                print(
                    option["option_id"],
                    "Spend:", option["total_spend_usd"],
                    "Outcomes:", option["projected_outcomes"],
                )
