
from pathlib import Path

import pandas as pd

from config import DATASET_DIR
from graph_builder import GraphBuilder
from graph_query import SubgraphExtractor
from constraint_parser import parse_request_constraints
from fixed_option_optimizer import FixedOptionOptimizer


EXPECTED = {
    "case_293": {
        "options": ["seattle_video", "boston_text"],
        "spend": 120.0,
        "unallocated": 0.0,
        "outcomes": 20.0,
        "installs": 40.0,
        "uninstalls": 4.0,
        "combined_rate": 10.0,
        "market_cap": None,
    },
    "case_442": {
        "options": ["two_market_bundle"],
        "spend": 100.0,
        "unallocated": 20.0,
        "outcomes": 17.0,
        "installs": 30.0,
        "uninstalls": 2.0,
        "combined_rate": 100.0 * 2.0 / 30.0,
        "market_cap": 12.0,
    },
}


def assert_close(actual, expected, label):
    assert actual is not None, f"{label} is missing."
    assert abs(float(actual) - float(expected)) <= 0.01, (
        f"{label}: expected {expected}, got {actual}"
    )


def test_case(case_id, master_graph):
    expected = EXPECTED[case_id]

    print("\n" + "=" * 70)
    print(f"TESTING FIXED OPTION OPTIMIZER: {case_id}")
    print("=" * 70)

    dataset_dir = Path(DATASET_DIR).resolve()
    requests = pd.read_csv(
        dataset_dir / "marketing_requests.csv"
    )

    matching = requests[
        requests["case_id"].astype(str) == case_id
    ]

    if len(matching) != 1:
        raise ValueError(
            f"Expected one request for {case_id}; found {len(matching)}."
        )

    request = matching.iloc[0]
    budget = float(request["budget_usd"])
    as_of = str(request["as_of"]).strip()

    parsed = parse_request_constraints(
        request["question"],
        budget,
        request["objective"],
    )

    fixed = parsed["fixed_options"]
    guardrails = parsed["explicit_guardrails"]

    assert fixed["has_fixed_options"] is True

    print(f"Budget: ${budget:.2f}")
    print(f"As-of: {as_of}")
    print(f"Account limit: {guardrails.get('secondary_limit_pct')}%")
    print(
        "Market limit:",
        guardrails.get("market_uninstall_cap_pct"),
    )

    subgraph = SubgraphExtractor.extract(
        master_graph,
        case_id,
        as_of,
    )

    print(f"Case graph nodes: {subgraph.number_of_nodes()}")

    optimizer = FixedOptionOptimizer(
        subgraph=subgraph,
        options=fixed["options"],
        budget_usd=budget,
        secondary_limit_pct=guardrails.get(
            "secondary_limit_pct"
        ),
        market_uninstall_cap_pct=guardrails.get(
            "market_uninstall_cap_pct"
        ),
        as_of=as_of,
    )

    result = optimizer.solve()

    print("\nSELECTED OPTIONS")
    print(result["selected_option_ids"])

    print("\nALLOCATIONS")
    for allocation in result["allocations"]:
        print(allocation)

    print("\nMETRICS")
    print(f"Allocated: ${result['total_allocated']:.2f}")
    print(f"Unallocated: ${result['unallocated']:.2f}")
    print(f"Projected orders: {result['projected_outcomes']}")
    print(f"Installs: {result['projected_installs']}")
    print(f"Uninstalls: {result['projected_uninstalls']}")
    print(
        f"Combined uninstall rate: "
        f"{result['combined_uninstall_rate_pct']:.2f}%"
    )
    print("Market metrics:", result["market_metrics"])

    # Verify the selected complete booking options.
    assert result["selected_option_ids"] == expected["options"]

    assert_close(
        result["total_allocated"],
        expected["spend"],
        "Allocated spend",
    )
    assert_close(
        result["unallocated"],
        expected["unallocated"],
        "Unallocated budget",
    )
    assert_close(
        result["projected_outcomes"],
        expected["outcomes"],
        "Projected orders",
    )
    assert_close(
        result["projected_installs"],
        expected["installs"],
        "Projected installs",
    )
    assert_close(
        result["projected_uninstalls"],
        expected["uninstalls"],
        "Projected uninstalls",
    )
    assert_close(
        result["combined_uninstall_rate_pct"],
        expected["combined_rate"],
        "Combined uninstall rate",
    )

    assert result["budget_valid"] is True

    # Verify the per-market limit where applicable.
    market_cap = expected["market_cap"]

    if market_cap is not None:
        for market, metrics in result["market_metrics"].items():
            rate = metrics["uninstall_rate_pct"]

            assert rate <= market_cap + 1e-9, (
                f"{market} uninstall rate {rate:.2f}% "
                f"exceeds {market_cap}%."
            )

    # Ensure every selected option is executed in full.
    selected_option_ids = set(result["selected_option_ids"])
    executed_option_ids = {
        item["option_id"]
        for item in result["executed_components"]
    }

    assert executed_option_ids == selected_option_ids

    print(f"\nPASS: {case_id}")


if __name__ == "__main__":
    dataset_dir = Path(DATASET_DIR).resolve()

    builder = GraphBuilder(dataset_dir)
    master_graph = builder.get_full_graph()

    print(
        f"Master graph: {master_graph.number_of_nodes()} nodes, "
        f"{master_graph.number_of_edges()} edges"
    )

    for case_id in ("case_293", "case_442"):
        test_case(case_id, master_graph)

    print("\n" + "=" * 70)
    print("ALL FIXED OPTION OPTIMIZER TESTS PASSED")
    print("=" * 70)
