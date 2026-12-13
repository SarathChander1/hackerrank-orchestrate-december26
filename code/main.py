
from __future__ import annotations
from validator import validate_allocation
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


# =============================================================
# CONFIGURATION
# =============================================================

EXPECTED_REQUEST_COUNT = 500

# True: process first five requests + case_36 + case_37.
# False: process all 500 requests.
DEBUG_MODE = True

EXTRA_DEBUG_CASES = {"case_36", "case_37"}

OUTPUT_DIR = Path("output")


# =============================================================
# HELPER FUNCTIONS
# =============================================================

def parse_bool(value: Any, default: bool) -> bool:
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
    if value is None or pd.isna(value):
        return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_node_counts(graph) -> dict[str, int]:
    counts = Counter(
        data.get("type", "Unknown")
        for _, data in graph.nodes(data=True)
    )

    return dict(sorted(counts.items()))


def validate_requests(requests: pd.DataFrame) -> None:
    required_columns = {
        "case_id",
        "campaign_id",
        "as_of",
        "budget_usd",
        "objective",
        "success_event",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
    }

    missing_columns = required_columns - set(requests.columns)

    if missing_columns:
        raise ValueError(
            "marketing_requests.csv is missing required columns: "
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

    if (pd.to_numeric(requests["budget_usd"], errors="coerce").isna()).any():
        raise ValueError("Found missing or invalid budget_usd values.")


def json_safe(value: Any) -> str:
    """Serialize objects safely for CSV JSON columns."""
    return json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )


def normalize_evidence(optimizer):
    """
    Normalize evidence into:
      - string IDs for the existing explainer
      - structured objects for debug/output.
    """
    raw_refs = optimizer.get_evidence_refs()

    if raw_refs and isinstance(raw_refs[0], dict):
        evidence_details = raw_refs
        evidence_refs = [
            item.get("source_id", "")
            for item in evidence_details
        ]
    else:
        evidence_refs = raw_refs or []

        if hasattr(optimizer, "get_evidence_details"):
            evidence_details = optimizer.get_evidence_details()
        else:
            evidence_details = [
                {"source_id": ref, "detail": ""}
                for ref in evidence_refs
            ]

    return evidence_refs, evidence_details


def select_debug_requests(
    requests: pd.DataFrame,
) -> pd.DataFrame:
    """Select the first five requests and two important test cases."""

    first_five = set(
        requests.head(5)["case_id"].astype(str)
    )

    selected_cases = first_five | EXTRA_DEBUG_CASES

    available_cases = set(requests["case_id"].astype(str))

    missing_debug_cases = EXTRA_DEBUG_CASES - available_cases

    if missing_debug_cases:
        print(
            "WARNING: These requested debug cases were not found: "
            f"{sorted(missing_debug_cases)}"
        )

    selected = requests[
        requests["case_id"].astype(str).isin(selected_cases)
    ].copy()

    return selected


# =============================================================
# MAIN PIPELINE
# =============================================================

def main() -> None:

    dataset_dir = Path(DATASET_DIR).resolve()
    requests_path = dataset_dir / "marketing_requests.csv"

    if not requests_path.exists():
        raise FileNotFoundError(
            f"Marketing requests file not found: {requests_path}"
        )

    print("=" * 75)
    print("CAMPAIGN BUDGET ALLOCATION PIPELINE")
    print("=" * 75)

    # ---------------------------------------------------------
    # 1. Load and validate requests
    # ---------------------------------------------------------

    print("\n[1/5] Loading marketing requests...")

    all_requests = pd.read_csv(requests_path)

    validate_requests(all_requests)

    print(f"Total input requests: {len(all_requests)}")

    if DEBUG_MODE:
        requests = select_debug_requests(all_requests)

        print("\nDEBUG MODE ENABLED")
        print(f"Selected requests: {len(requests)}")
        print(
            "Selected case IDs:",
            requests["case_id"].astype(str).tolist(),
        )
    else:
        requests = all_requests.copy()
        print("FULL MODE ENABLED: Processing all 500 requests.")

    # ---------------------------------------------------------
    # 2. Build master evidence graph
    # ---------------------------------------------------------

    print("\n[2/5] Building master evidence graph...")

    builder = GraphBuilder(dataset_dir)
    G = builder.get_full_graph()

    print(f"Master graph nodes: {G.number_of_nodes()}")
    print(f"Master graph edges: {G.number_of_edges()}")

    master_counts = get_node_counts(G)

    print("\nMaster graph node types:")

    for node_type, count in master_counts.items():
        print(f"  {node_type}: {count}")

    # ---------------------------------------------------------
    # 3. Initialize pipeline
    # ---------------------------------------------------------

    print("\n[3/5] Initializing optimizer and explainer...")

    explainer = Explainer(llm_client=None)

    results: list[dict[str, Any]] = []
    extraction_summary = Counter()

    # ---------------------------------------------------------
    # 4. Process selected requests
    # ---------------------------------------------------------

    print("\n[4/5] Processing requests...")

    total_requests = len(requests)

    for position, (_, req) in enumerate(
        requests.iterrows(),
        start=1,
    ):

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
                f"Negative budget for {case_id}: {budget_usd}"
            )

        print("\n" + "=" * 75)
        print(
            f"REQUEST {position}/{total_requests}: {case_id}"
        )
        print("=" * 75)

        print(f"Campaign: {campaign_id}")
        print(f"As of: {as_of}")
        print(f"Budget: ${budget_usd:.2f}")
        print(f"Objective: {req.get('objective')}")
        print(f"Success event: {req.get('success_event')}")
        print(f"Secondary metric: {req.get('secondary_metric')}")
        print(
            f"Secondary constraint: "
            f"{req.get('secondary_operator')} "
            f"{req.get('secondary_limit_pct')}%"
        )

        # -----------------------------------------------------
        # 4A. Extract case-specific evidence graph
        # -----------------------------------------------------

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

        print("\n--- EXTRACTED GRAPH ---")
        print(f"Nodes: {subG.number_of_nodes()}")
        print(f"Edges: {subG.number_of_edges()}")
        print(f"Node counts: {node_counts}")

        extraction_errors = subG.graph.get(
            "extraction_errors",
            [],
        )

        if extraction_errors:
            print("Extraction errors:")
            print(json_safe(extraction_errors))

        # -----------------------------------------------------
        # 4B. Initialize optimizer
        # -----------------------------------------------------

        optimizer = BudgetOptimizer(
            subG,
            request=req,
            campaign_id=campaign_id,
            guardrail_limit=guardrail_limit,
            allow_testing=allow_testing,
        )

        # -----------------------------------------------------
        # 4C. Solve allocation
        # -----------------------------------------------------

        allocation = optimizer.solve(budget_usd)

        # -----------------------------------------------------
        # 4D. Collect diagnostics and metrics
        # -----------------------------------------------------

        candidate_diagnostics = (
            optimizer.get_candidate_diagnostics()
        )
        # -----------------------------------------------------
        # Independent allocation validation
        # -----------------------------------------------------

        validation = validate_allocation(
            allocation=allocation,
            budget_usd=budget_usd,
            candidate_diagnostics=candidate_diagnostics,
            testing_only_max_budget=optimizer.test_cap,
        )

        print("\n--- INDEPENDENT VALIDATION ---")
        print(json_safe(validation))
        print("All allocation constraints passed.")

        if hasattr(optimizer, "get_decision_metrics"):
            metrics = optimizer.get_decision_metrics()
        else:
            metrics = optimizer.get_metrics()

        evidence_refs, evidence_details = normalize_evidence(
            optimizer
        )

        # -----------------------------------------------------
        # 4E. Print optimizer diagnostics
        # -----------------------------------------------------

        print("\n--- CANDIDATE DIAGNOSTICS ---")

        print(
            json_safe(candidate_diagnostics)
        )

        print("\n--- ALLOCATION RESULT ---")

        print(json_safe(allocation))

        print("\n--- DECISION METRICS ---")

        print(json_safe(metrics))

        print("\n--- EVIDENCE REFERENCES ---")

        print(json_safe(evidence_details))

        # -----------------------------------------------------
        # 4F. Budget reconciliation check
        # -----------------------------------------------------

        allocated = float(
            allocation.get("total_allocated", 0.0)
        )

        unallocated = float(
            allocation.get("unallocated", budget_usd)
        )

        reconciliation_difference = round(
            budget_usd - allocated - unallocated,
            2,
        )

        print("\n--- BUDGET RECONCILIATION ---")

        print(f"Requested:  ${budget_usd:.2f}")
        print(f"Allocated:  ${allocated:.2f}")
        print(f"Unallocated:${unallocated:.2f}")
        print(
            f"Difference: ${reconciliation_difference:.2f}"
        )

        if abs(reconciliation_difference) > 0.01:
            raise RuntimeError(
                f"Budget reconciliation failed for {case_id}: "
                f"{reconciliation_difference}"
            )

        if allocated < -0.01 or unallocated < -0.01:
            raise RuntimeError(
                f"Negative allocation or unallocated budget "
                f"for {case_id}."
            )

        # -----------------------------------------------------
        # 4G. Generate rationale
        # -----------------------------------------------------

        rationale = explainer.generate_rationale(
            allocation,
            evidence_refs,
            metrics,
        )

        # -----------------------------------------------------
        # 4H. Store result
        # -----------------------------------------------------

        results.append(
            {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "as_of": as_of,
                "budget_usd": budget_usd,
                "objective": req.get("objective"),

                "allocations_json": json_safe(
                    allocation.get("allocations", [])
                ),

                "unallocated_budget_usd": round(
                    unallocated,
                    2,
                ),

                "total_allocated_usd": round(
                    allocated,
                    2,
                ),

                "decision_metrics_json": json_safe(metrics),

                "candidate_diagnostics_json": json_safe(
                    candidate_diagnostics
                ),

                "creative_recommendations_json": json_safe([]),

                "comparisons_json": json_safe([]),

                "evidence_refs_json": json_safe(
                    evidence_details
                ),

                "rationale": rationale,
            }
        )

        print("\n--- REQUEST COMPLETED ---")
        print(f"Case: {case_id}")
        print(f"Allocated: ${allocated:.2f}")
        print(f"Unallocated: ${unallocated:.2f}")

    # ---------------------------------------------------------
    # 5. Save results
    # ---------------------------------------------------------

    print("\n[5/5] Saving results...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(results)

    if DEBUG_MODE:

        output_path = OUTPUT_DIR / "debug_first_five.csv"

        results_df.to_csv(
            output_path,
            index=False,
        )

    else:

        if len(results) != EXPECTED_REQUEST_COUNT:
            raise RuntimeError(
                f"Expected {EXPECTED_REQUEST_COUNT} results, "
                f"but generated {len(results)}."
            )

        output_path = save_output(results)

    # ---------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------

    print("\n" + "=" * 75)
    print("PROCESSING SUMMARY")
    print("=" * 75)

    print(f"Debug mode: {DEBUG_MODE}")
    print(f"Requests processed: {len(results)}")
    print(f"Total graph nodes extracted: {extraction_summary['nodes']}")
    print(f"Total graph edges extracted: {extraction_summary['edges']}")

    print("\nExtracted node totals:")

    for key, value in sorted(extraction_summary.items()):
        if key.startswith("node:"):
            print(f"  {key.replace('node:', '')}: {value}")

    print(f"\nOutput rows: {len(results)}")
    print(f"Output file: {output_path.resolve()}")

    print("\nPipeline completed successfully.")


# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print(
            f"\nPIPELINE ERROR: {exc}",
            file=sys.stderr,
        )
        raise
