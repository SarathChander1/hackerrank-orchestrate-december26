
from __future__ import annotations
import os
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from config import DATASET_DIR, DEFAULT_GUARDRAIL_LIMIT
from constraint_parser import parse_request_constraints
from explainer import Explainer
from fixed_option_optimizer import FixedOptionOptimizer
from fixed_option_validator import validate_fixed_option_selection
from graph_builder import GraphBuilder
from graph_query import SubgraphExtractor
from optimizer import BudgetOptimizer
from ab_test_analyzer import analyze_ab_tests
from utils import save_output
from validator import validate_allocation
from creative_pipeline import inspect_allocated_creatives

# =============================================================
# CONFIGURATION
# =============================================================

EXPECTED_REQUEST_COUNT = 500

# True: process selected debug cases.
# False: process all 500 requests.
DEBUG_MODE = False

EXTRA_DEBUG_CASES = {
    "case_36",
    "case_37",
    "case_293",
    "case_442",
}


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

    if pd.to_numeric(
        requests["budget_usd"],
        errors="coerce",
    ).isna().any():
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
      - structured objects for output.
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



def merge_evidence(existing, additional):
    """Merge evidence while preserving distinct details for each source."""
    merged = []
    seen = set()

    for item in (existing or []) + (additional or []):
        if isinstance(item, dict):
            source_id = str(item.get("source_id", "")).strip()
            detail = str(item.get("detail", "")).strip()

        else:
            source_id = str(item).strip()
            detail = ""

        if not source_id:
            continue

        key = (source_id, detail)

        if key in seen:
            continue

        seen.add(key)

        merged.append({
            "source_id": source_id,
            "detail": detail,
        })

    return merged


def select_debug_requests(
    requests: pd.DataFrame,
) -> pd.DataFrame:
    """Select the first five requests and important test cases."""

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

    return requests[
        requests["case_id"].astype(str).isin(selected_cases)
    ].copy()


def get_fixed_option_evidence(subgraph, allocations):
    """
    Build evidence details for the scopes and active ad limits
    used by selected fixed booking components.
    """
    evidence_refs = []
    evidence_details = []

    selected_scope_ids = {
        str(item.get("scope", {}).get("scope_id"))
        for item in allocations
        if item.get("scope", {}).get("scope_id")
    }

    selected_ad_ids = {
        str(item.get("ad_variant_id"))
        for item in allocations
        if item.get("ad_variant_id")
    }

    for _, attrs in subgraph.nodes(data=True):
        node_type = attrs.get("type")

        if node_type == "Scope":
            scope_id = str(attrs.get("scope_id", ""))

            if scope_id in selected_scope_ids:
                evidence_refs.append(scope_id)

                evidence_details.append({
                    "source_id": scope_id,
                    "detail": (
                        f"Eligible scope for selected booking: "
                        f"region={attrs.get('region')}, "
                        f"max_spend_usd={attrs.get('max_spend_usd')}."
                    ),
                })

        elif node_type == "AdLimit":
            ad_id = str(attrs.get("ad_id", ""))
            scope_id = str(attrs.get("scope_id", ""))

            if (
                ad_id in selected_ad_ids
                and scope_id in selected_scope_ids
            ):
                limit_id = str(
                    attrs.get("limit_id", "unknown_ad_limit")
                )

                evidence_refs.append(limit_id)

                evidence_details.append({
                    "source_id": limit_id,
                    "detail": (
                        f"Active ad spend limit for {ad_id} "
                        f"in {scope_id}: "
                        f"max_spend_usd={attrs.get('max_spend_usd')}."
                    ),
                })

    return evidence_refs, evidence_details


def build_fixed_option_metrics(
    request,
    parsed_constraints,
    allocation,
):
    """Create a consistent decision-metrics structure."""

    return {
        "allocation_method": "fixed_indivisible_booking",
        "objective": request.get("objective"),
        "success_event": request.get("success_event"),
        "selected_option_ids": allocation["selected_option_ids"],
        "projected_outcomes": allocation["projected_outcomes"],
        "projected_installs": allocation["projected_installs"],
        "projected_uninstalls": allocation["projected_uninstalls"],
        "combined_uninstall_rate_pct": (
            allocation["combined_uninstall_rate_pct"]
        ),
        "secondary_limit_pct": (
            parsed_constraints["explicit_guardrails"].get(
                "secondary_limit_pct"
            )
        ),
        "market_uninstall_cap_pct": (
            parsed_constraints["explicit_guardrails"].get(
                "market_uninstall_cap_pct"
            )
        ),
        "market_metrics": allocation["market_metrics"],
        "rejected_options": allocation["rejected_options"],
        "total_allocated_usd": allocation["total_allocated"],
        "unallocated_budget_usd": allocation["unallocated"],
        "as_of": str(request.get("as_of")),
    }


def generate_fixed_option_rationale(
    request,
    allocation,
    metrics,
    validation,
):
    """Generate a deterministic rationale for signed booking options."""

    selected = allocation["selected_option_ids"]

    selected_text = (
        ", ".join(selected)
        if selected
        else "no booking options"
    )

    objective = request.get(
        "objective",
        "requested objective",
    )

    combined_rate = allocation["combined_uninstall_rate_pct"]

    rate_text = (
        "unavailable"
        if combined_rate is None
        else f"{combined_rate:.2f}%"
    )

    market_limit = metrics.get("market_uninstall_cap_pct")
    account_limit = metrics.get("secondary_limit_pct")

    guardrail_text = (
        f"The combined uninstall rate is {rate_text}."
    )

    if account_limit is not None:
        guardrail_text += (
            f" The account-wide limit is {account_limit:.2f}%."
        )

    if market_limit is not None:
        guardrail_text += (
            f" The per-market limit is {market_limit:.2f}%."
        )

    return (
        f"Selected {selected_text} to optimize the signed projected "
        f"outcomes for objective '{objective}'. "
        f"The complete booking components allocate "
        f"${allocation['total_allocated']:.2f} of the "
        f"${float(request['budget_usd']):.2f} budget, leaving "
        f"${allocation['unallocated']:.2f} unallocated. "
        f"The signed plan projects "
        f"{allocation['projected_outcomes']:g} qualifying outcomes "
        f"from {allocation['projected_installs']:g} installs, "
        f"with {allocation['projected_uninstalls']:g} uninstalls. "
        f"{guardrail_text} "
        f"Independent fixed-option validation: "
        f"{'passed' if validation['valid'] else 'failed'}."
    )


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
        # Initialize Gemini creative inspection once for the whole run.
    # The inspector's cache avoids paying for the same media twice.
    creative_inspector = None

    if os.getenv("GEMINI_API_KEY"):
        try:
            from vlm_inspector import VLMInspector

            cache_path = (
                dataset_dir.parent
                / "output"
                / "creative_inspection_cache.json"
            )

            creative_inspector = VLMInspector(
                dataset_dir=dataset_dir,
                cache_path=cache_path,
            )

            print("Gemini creative inspection: ENABLED")
            print(f"Creative inspection cache: {cache_path}")

        except Exception as exc:
            print(
                "WARNING: Gemini creative inspection could not "
                f"be initialized: {exc}"
            )
    else:
        print(
            "WARNING: GEMINI_API_KEY is not configured. "
            "Creative inspection is disabled."
        )
    results: list[dict[str, Any]] = []
    extraction_summary = Counter()
    allocation_method_counts = Counter()
    total_ab_comparisons = 0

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
        print(f"REQUEST {position}/{total_requests}: {case_id}")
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
        # 4A. Parse request constraints
        # -----------------------------------------------------

        parsed_constraints = parse_request_constraints(
            question=str(req.get("question", "")),
            budget_usd=budget_usd,
            objective=req.get("objective"),
        )

        fixed_config = parsed_constraints["fixed_options"]
        is_fixed_option_request = fixed_config["has_fixed_options"]

        print("\n--- REQUEST CONSTRAINTS ---")
        print(f"Booking mode: {parsed_constraints['booking_mode']}")
        print(f"Fixed options detected: {is_fixed_option_request}")

        if is_fixed_option_request:
            print(
                "Available fixed options:",
                [
                    option["option_id"]
                    for option in fixed_config["options"]
                ],
            )

        # -----------------------------------------------------
        # 4B. Extract case-specific evidence graph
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
        # 4C. Select the correct optimizer
        # -----------------------------------------------------

        if is_fixed_option_request:

            allocation_method = "fixed_indivisible_booking"
            allocation_method_counts[allocation_method] += 1

            print("\n--- FIXED OPTION OPTIMIZER ---")

            guardrails = parsed_constraints["explicit_guardrails"]

            optimizer = FixedOptionOptimizer(
                subgraph=subG,
                options=fixed_config["options"],
                budget_usd=budget_usd,
                secondary_limit_pct=guardrails.get(
                    "secondary_limit_pct"
                ),
                market_uninstall_cap_pct=guardrails.get(
                    "market_uninstall_cap_pct"
                ),
                as_of=as_of,
            )

            allocation = optimizer.solve()

            candidate_diagnostics = {
                "available_options": fixed_config["options"],
                "rejected_options": allocation["rejected_options"],
            }

            metrics = build_fixed_option_metrics(
                req,
                parsed_constraints,
                allocation,
            )

            evidence_refs, evidence_details = (
                get_fixed_option_evidence(
                    subG,
                    allocation["allocations"],
                )
            )

            # Independent fixed-option validation

            validation = validate_fixed_option_selection(
                selected_option_ids=allocation["selected_option_ids"],
                available_options=fixed_config["options"],
                budget_usd=budget_usd,
                secondary_limit_pct=guardrails.get(
                    "secondary_limit_pct"
                ),
                market_uninstall_cap_pct=guardrails.get(
                    "market_uninstall_cap_pct"
                ),
                executed_components=allocation["executed_components"],
            )

            if not validation["valid"]:
                raise ValueError(
                    f"Fixed-option validation failed for {case_id}: "
                    f"{validation['violations']}"
                )

            if not allocation["budget_valid"]:
                raise ValueError(
                    f"Fixed-option optimizer reported an invalid "
                    f"budget for {case_id}."
                )

            print("\n--- FIXED OPTION VALIDATION ---")
            print(json_safe(validation))

            print("\n--- CAP AND ELIGIBILITY CHECKS ---")
            print(
                "Scope eligibility, cumulative scope caps, "
                "and cumulative ad/scope caps were enforced "
                "during option selection."
            )

            rationale = generate_fixed_option_rationale(
                req,
                allocation,
                metrics,
                validation,
            )

        else:

            allocation_method = "continuous_evidence_ranked"
            allocation_method_counts[allocation_method] += 1

            print("\n--- CONTINUOUS BUDGET OPTIMIZER ---")

            optimizer = BudgetOptimizer(
                subG,
                request=req,
                campaign_id=campaign_id,
                guardrail_limit=guardrail_limit,
                allow_testing=allow_testing,
            )

            allocation = optimizer.solve(budget_usd)

            candidate_diagnostics = (
                optimizer.get_candidate_diagnostics()
            )

            # Independent continuous allocation validation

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

            rationale = explainer.generate_rationale(
                allocation,
                evidence_refs,
                metrics,
            )

        # -----------------------------------------------------
        # 4C.5 Analyze completed A/B tests
        # -----------------------------------------------------

        print("\n--- A/B TEST ANALYSIS ---")

        ab_comparisons, ab_evidence = analyze_ab_tests(
            subgraph=subG,
            request=req.to_dict(),
        )

        # Add A/B evidence to the existing optimizer evidence.
        evidence_details = merge_evidence(
            evidence_details,
            ab_evidence,
        )

        total_ab_comparisons += len(ab_comparisons)
                # -----------------------------------------------------
        # 4C.6 Inspect creatives of allocated ads
        # -----------------------------------------------------

        print("\n--- CREATIVE INSPECTION ---")

        creative_recommendations = []
        creative_evidence = []

        creative_stats = {
            "selected_ads": 0,
            "ads_with_media": 0,
            "assets_inspected": 0,
            "frames_inspected": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "inspection_errors": 0,
        }

        if creative_inspector is not None:
            (
                creative_recommendations,
                creative_evidence,
                creative_stats,
            ) = inspect_allocated_creatives(
                subgraph=subG,
                allocations=allocation.get("allocations", []),
                inspector=creative_inspector,
                max_total_recommendations=5,
            )

            evidence_details = merge_evidence(
                evidence_details,
                creative_evidence,
            )

        print(
            "Creative recommendations: "
            f"{len(creative_recommendations)}"
        )
        print("Creative inspection stats:")
        print(json_safe(creative_stats))

        if creative_recommendations:
            print(json_safe(creative_recommendations))
        else:
            print("No creative recommendations generated.")
        print(
            "Completed A/B comparisons analyzed: "
            f"{len(ab_comparisons)}"
        )

        if ab_comparisons:
            print(json_safe(ab_comparisons))
        else:
            print("No relevant completed A/B comparisons found.")

        # -----------------------------------------------------
        # 4D. Print diagnostics and results
        # -----------------------------------------------------

        print("\n--- CANDIDATE / OPTION DIAGNOSTICS ---")
        print(json_safe(candidate_diagnostics))

        print("\n--- ALLOCATION RESULT ---")
        print(json_safe(allocation))

        print("\n--- DECISION METRICS ---")
        print(json_safe(metrics))

        print("\n--- A/B COMPARISONS ---")
        print(json_safe(ab_comparisons))

        print("\n--- EVIDENCE REFERENCES ---")
        print(json_safe(evidence_details))

        # -----------------------------------------------------
        # 4E. Budget reconciliation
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
        # 4F. Store result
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

                "creative_recommendations_json": json_safe(
                    creative_recommendations
                ),

                # Store completed A/B analysis here.
                "comparisons_json": json_safe(ab_comparisons),

                "evidence_refs_json": json_safe(
                    evidence_details
                ),

                "rationale": rationale,
            }
        )

        print("\n--- REQUEST COMPLETED ---")
        print(f"Case: {case_id}")
        print(f"Allocation method: {allocation_method}")
        print(f"Allocated: ${allocated:.2f}")
        print(f"Unallocated: ${unallocated:.2f}")
        print(f"A/B comparisons: {len(ab_comparisons)}")

    # ---------------------------------------------------------
    # 5. Save results
    # ---------------------------------------------------------

    print("\n[5/5] Saving results...")

    if DEBUG_MODE:

        output_path = save_output(
            results,
            filename="debug_output.csv",
        )

    else:

        if len(results) != EXPECTED_REQUEST_COUNT:
            raise RuntimeError(
                f"Expected {EXPECTED_REQUEST_COUNT} results, "
                f"but generated {len(results)}."
            )

        case_ids = [
            str(result["case_id"])
            for result in results
        ]

        if len(set(case_ids)) != EXPECTED_REQUEST_COUNT:
            raise RuntimeError(
                "Duplicate case IDs detected in the final results."
            )

        output_path = save_output(results)

    print(f"Saved {len(results)} rows.")
    print(f"Output file: {output_path}")

    # ---------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------

    print("\n" + "=" * 75)
    print("PROCESSING SUMMARY")
    print("=" * 75)

    print(f"Debug mode: {DEBUG_MODE}")
    print(f"Requests processed: {len(results)}")
    print(
        f"Total graph nodes extracted: "
        f"{extraction_summary['nodes']}"
    )
    print(
        f"Total graph edges extracted: "
        f"{extraction_summary['edges']}"
    )

    print("\nAllocation method totals:")

    for method, count in sorted(allocation_method_counts.items()):
        print(f"  {method}: {count}")

    print("\nExtracted node totals:")

    for key, value in sorted(extraction_summary.items()):
        if key.startswith("node:"):
            print(f"  {key.replace('node:', '')}: {value}")

    print(f"\nTotal completed A/B comparisons: {total_ab_comparisons}")
    print(f"Output rows: {len(results)}")
    print(f"\nOutput file: {output_path}")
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
