
from constraint_parser import parse_request_constraints
from fixed_option_validator import validate_fixed_option_selection


question = """
Build tomorrow’s Starbucks rollout. The signed media plan offers three fixed booking options.
Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 installs with 3 expected uninstalls.
Boston text: spend $60 on ad_12 in Boston for 8 qualifying orders from 20 installs with 1 expected uninstall.
Two-market bundle: spend $42 on Seattle ad_13 for 10 qualifying orders and $58 on Boston ad_12 for 7.
The bundle projects 1 uninstall from 12 Seattle installs and 1 from 18 Boston installs.
Buy each option at most once. The bundle overlaps both standalone buys.
The booking options and projected counts are fixed and cannot be prorated.
Apply the 10% secondary limit to the rollout.
There is also a 12% uninstall cap in every funded market.
"""

constraints = parse_request_constraints(
    question,
    budget_usd=150,
)

options = constraints["fixed_options"]["options"]

print("\nOPTION CONFLICTS")

for option in options:
    print(
        option["option_id"],
        "conflicts with:",
        option.get("conflicts_with", [])
    )

# ---------------------------------------------------------
# TEST 1: Bundle alone — should PASS
# ---------------------------------------------------------

print("\nTEST 1: Bundle alone")

result = validate_fixed_option_selection(
    selected_option_ids=["two_market_bundle"],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
)

print(result)

assert result["valid"] is True

# ---------------------------------------------------------
# TEST 2: Seattle standalone — should FAIL market cap
# ---------------------------------------------------------

print("\nTEST 2: Seattle standalone")

result = validate_fixed_option_selection(
    selected_option_ids=["seattle_video"],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
)

print(result)

assert result["valid"] is False

# ---------------------------------------------------------
# TEST 3: Both standalone options — should PASS
# ---------------------------------------------------------

print("\nTEST 3: Both standalone options")

result = validate_fixed_option_selection(
    selected_option_ids=[
        "seattle_video",
        "boston_text",
    ],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
)

print(result)

assert result["valid"] is False

# Seattle standalone has a 15% uninstall rate.

# ---------------------------------------------------------
# TEST 4: Bundle + Seattle standalone — should FAIL conflict
# ---------------------------------------------------------

print("\nTEST 4: Bundle plus Seattle standalone")

result = validate_fixed_option_selection(
    selected_option_ids=[
        "two_market_bundle",
        "seattle_video",
    ],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
)

print(result)

assert result["valid"] is False

# ---------------------------------------------------------
# TEST 5: Bundle + standalone Boston — should FAIL conflict
# ---------------------------------------------------------

print("\nTEST 5: Bundle plus Boston standalone")

result = validate_fixed_option_selection(
    selected_option_ids=[
        "two_market_bundle",
        "boston_text",
    ],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
)

print(result)

assert result["valid"] is False

# ---------------------------------------------------------
# TEST 6: Budget exceeded — should FAIL
# ---------------------------------------------------------

print("\nTEST 6: Bundle with insufficient budget")

result = validate_fixed_option_selection(
    selected_option_ids=["two_market_bundle"],
    available_options=options,
    budget_usd=90,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
)

print(result)

assert result["valid"] is False

# ---------------------------------------------------------
# TEST 7: Complete bundle execution — should PASS
# ---------------------------------------------------------

print("\nTEST 7: Complete bundle execution")

complete_bundle_execution = [
    {
        "option_id": "two_market_bundle",
        "market": "Seattle",
        "ad_variant_id": "ad_13",
        "spend_usd": 42.0,
    },
    {
        "option_id": "two_market_bundle",
        "market": "Boston",
        "ad_variant_id": "ad_12",
        "spend_usd": 58.0,
    },
]

result = validate_fixed_option_selection(
    selected_option_ids=["two_market_bundle"],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
    executed_components=complete_bundle_execution,
)

print(result)

assert result["valid"] is True
assert result["metrics"]["indivisible_booking_check"] == "passed"


# ---------------------------------------------------------
# TEST 8: Missing bundle component — should FAIL
# ---------------------------------------------------------

print("\nTEST 8: Missing bundle component")

incomplete_bundle_execution = [
    {
        "option_id": "two_market_bundle",
        "market": "Seattle",
        "ad_variant_id": "ad_13",
        "spend_usd": 42.0,
    },
]

result = validate_fixed_option_selection(
    selected_option_ids=["two_market_bundle"],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
    executed_components=incomplete_bundle_execution,
)

print(result)

assert result["valid"] is False
assert result["metrics"]["indivisible_booking_check"] == "failed"


# ---------------------------------------------------------
# TEST 9: Prorated bundle component — should FAIL
# ---------------------------------------------------------

print("\nTEST 9: Prorated bundle component")

prorated_bundle_execution = [
    {
        "option_id": "two_market_bundle",
        "market": "Seattle",
        "ad_variant_id": "ad_13",
        "spend_usd": 21.0,
    },
    {
        "option_id": "two_market_bundle",
        "market": "Boston",
        "ad_variant_id": "ad_12",
        "spend_usd": 58.0,
    },
]

result = validate_fixed_option_selection(
    selected_option_ids=["two_market_bundle"],
    available_options=options,
    budget_usd=150,
    secondary_limit_pct=10,
    market_uninstall_cap_pct=12,
    executed_components=prorated_bundle_execution,
)

print(result)

assert result["valid"] is False
assert result["metrics"]["indivisible_booking_check"] == "failed"

print("\nALL VALIDATOR TESTS COMPLETED")
