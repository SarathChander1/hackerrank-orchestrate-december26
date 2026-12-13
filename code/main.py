
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from config import DATASET_DIR, DEFAULT_GUARDRAIL_LIMIT
from explainer import Explainer
from graph_builder import GraphBuilder
from graph_query import SubgraphExtractor
from optimizer import BudgetOptimizer
from utils import save_output


EXPECTED_REQUEST_COUNT = 500
DEBUG_FIRST_N_CASES = 5


def parse_bool(value: Any, default: bool) -> bool:
    """Parse CSV boolean-like values without treating 'False' as True."""
    if value is None or pd.isna(value):
        return default

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return bool(value)

    normalized = str(value).strip().lower()

    if normalized in {"true", "1", "yes", "y"}:
        return True

    if normalized in {"false", "0", "no", "n"}:
        return False

    return default


def parse_float(value: Any, default: float) -> float:
    """Safely parse numeric CSV values."""
    if value is None or pd.isna(value):
        return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_node_counts(graph) -> dict[str, int]:
    """Count node types in an extracted case graph."""
    counts = Counter(
        data.get("type", "Unknown")
        for _, data in graph.nodes(data=True)
    )

    return dict(sorted(counts.items()))


def validate_requests(requests: pd.DataFrame) -> None:
    """Validate the minimum required input columns and request count."""
    required_columns = {
        "case_id",
        "campaign_id",
        "as_of",
        "budget_usd",
    }

    missing_columns = required_columns - set(requests.columns)

    if missing_columns:
        raise ValueError(
            f"marketing_requests.csv is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if len(requests) != EXPECTED_REQUEST_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_REQUEST_COUNT} requests, "
            f"but found {len(requests)}."
        )

    if requests["case_id"].isna().any():
        raise ValueError("Found requests with missing case_id.")

    if requests["case_id"].duplicated().any():
        duplicates = requests.loc[
            requests["case_id"].duplicated(keep=False),
            "case_id",
        ].tolist()

        raise ValueError(
            f"Duplicate case IDs found: {duplicates[:10]}"
        )


def main() -> None:
    dataset_dir = Path(DATASET_DIR).resolve()
    requests_path = dataset_dir / "marketing_requests.csv"

    if not requests_path.exists():
        raise FileNotFoundError(
            f"Marketing requests file not found: {requests_path}"
        )

    print("=" * 70)
    print("CAMPAIGN BUDGET ALLOCATION")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Build the master evidence graph
    # ---------------------------------------------------------

    print("\n[1/4] Building master evidence graph...")

    builder = GraphBuilder(dataset_dir)
    G = builder.get_full_graph()

    print(f"Master graph nodes: {G.number_of_nodes()}")
    print(f"Master graph edges: {G.number_of_edges()}")

    master_counts = get_node_counts(G)

    print("\nMaster graph node types:")
    for node_type, count in master_counts.items():
        print(f"  {node_type}: {count}")

    # ---------------------------------------------------------
    # 2. Load and validate requests
    # ---------------------------------------------------------

    print("\n[2/4] Loading marketing requests...")

    requests = pd.read_csv(requests_path)
    validate_requests(requests)

    print(f"Loaded requests: {len(requests)}")

    explainer = Explainer(llm_client=None)
    results: list[dict[str, Any]] = []

    extraction_summary = Counter()

    # ---------------------------------------------------------
    # 3. Process each request
    # ---------------------------------------------------------

    print("\n[3/4] Processing requests...")

    for index, req in requests.iterrows():

        case_id = str(req["case_id"]).strip()
        campaign_id = str(req["campaign_id"]).strip()
        as_of = str(req["as_of"]).strip()

        budget_usd = parse_float(req["budget_usd"], 0.0)

        guardrail_limit = parse_float(
            req.get("guardrail_limit"),
            DEFAULT_GUARDRAIL_LIMIT,
        )

        allow_testing = parse_bool(
            req.get("allow_testing"),
            True,
        )

        if budget_usd < 0:
            raise ValueError(
                f"Negative budget for case {case_id}: {budget_usd}"
            )

        # IMPORTANT:
        # The extractor is case-first, not campaign-first.
        # Pass case_id here, NOT campaign_id.
        subG = SubgraphExtractor.extract(
            G,
            case_id,
            as_of,
        )

        node_counts = get_node_counts(subG)

        extraction_summary["cases_processed"] += 1
        extraction_summary["nodes"] += subG.number_of_nodes()
        extraction_summary["edges"] += subG.number_of_edges()

        for node_type, count in node_counts.items():
            extraction_summary[f"node:{node_type}"] += count

        # Print detailed diagnostics for the first few cases.
        if index < DEBUG_FIRST_N_CASES:
            print("\n" + "-" * 60)
            print(f"Request {index + 1}")
            print(f"Case ID: {case_id}")
            print(f"Campaign ID: {campaign_id}")
            print(f"As of: {as_of}")
            print(f"Budget: ${budget_usd:.2f}")
            print(f"Extracted nodes: {subG.number_of_nodes()}")
            print(f"Extracted edges: {subG.number_of_edges()}")
            print(f"Node counts: {node_counts}")

            errors = subG.graph.get("extraction_errors", [])
            if errors:
                print(f"Extraction errors: {errors}")

            print("-" * 60)

        # -----------------------------------------------------
        # 4. Run optimizer
        # -----------------------------------------------------

        optimizer = BudgetOptimizer(
            subG,
            guardrail_limit=guardrail_limit,
            allow_testing=allow_testing,
        )

        allocation = optimizer.solve(budget_usd)

        evidence_refs = optimizer.get_evidence_refs()
        metrics = optimizer.get_metrics()

        rationale = explainer.generate_rationale(
            allocation,
            evidence_refs,
            metrics,
        )

        # Keep the existing output format temporarily.
        # The challenge's final required CSV schema still needs
        # to be implemented after the optimizer is replaced.
        results.append(
            {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "as_of": as_of,
                "allocations_json": json.dumps(
                    allocation.get("allocations", []),
                    ensure_ascii=False,
                ),
                "unallocated_budget_usd": round(
                    float(allocation.get("unallocated", budget_usd)),
                    2,
                ),
                "rationale": rationale,
                "evidence_refs_json": json.dumps(
                    evidence_refs,
                    ensure_ascii=False,
                ),
                "metrics_json": json.dumps(
                    metrics,
                    ensure_ascii=False,
                ),
            }
        )

        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1}/{len(requests)} requests")

    # ---------------------------------------------------------
    # 5. Save output
    # ---------------------------------------------------------

    print("\n[4/4] Saving results...")

    if len(results) != EXPECTED_REQUEST_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_REQUEST_COUNT} results, "
            f"but generated {len(results)}."
        )

    output_path = save_output(results)

    print("\n" + "=" * 70)
    print("PROCESSING SUMMARY")
    print("=" * 70)

    print(f"Requests processed: {extraction_summary['cases_processed']}")
    print(f"Total extracted nodes: {extraction_summary['nodes']}")
    print(f"Total extracted edges: {extraction_summary['edges']}")

    print("\nExtracted node totals:")
    for key, value in sorted(extraction_summary.items()):
        if key.startswith("node:"):
            print(f"  {key.replace('node:', '')}: {value}")

    print(f"\nOutput rows: {len(results)}")
    print(f"Output file: {output_path}")

    print("\nProcessing completed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
