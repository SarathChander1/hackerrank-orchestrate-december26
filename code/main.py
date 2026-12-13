import json
import os
import pandas as pd
from config import DATASET_DIR, DEFAULT_GUARDRAIL_LIMIT
from explainer import Explainer
from graph_builder import GraphBuilder
from graph_query import SubgraphExtractor
from optimizer import BudgetOptimizer
from utils import save_output


def main():
    builder = GraphBuilder(DATASET_DIR)
    G = builder.get_full_graph()

    requests_path = os.path.join(DATASET_DIR, "marketing_requests.csv")
    requests = pd.read_csv(requests_path)

    explainer = Explainer(llm_client=None)  # Pass an LLM client instance when available
    results = []

    for _, req in requests.iterrows():
        case_id = req.get("case_id", "")
        campaign_id = req.get("campaign_id", "")
        as_of = req.get("as_of", "2099-12-31")
        budget_usd = float(req.get("budget_usd", 0.0))
        guardrail_limit = (
            float(req["guardrail_limit"])
            if "guardrail_limit" in req and pd.notna(req["guardrail_limit"])
            else DEFAULT_GUARDRAIL_LIMIT
        )
        allow_testing = (
            bool(req["allow_testing"])
            if "allow_testing" in req and pd.notna(req["allow_testing"])
            else True
        )

        subG = SubgraphExtractor.extract(G, str(campaign_id), str(as_of))
        optimizer = BudgetOptimizer(
            subG,
            guardrail_limit=guardrail_limit,
            allow_testing=allow_testing,
        )
        allocation = optimizer.solve(budget_usd)
        evidence_refs = optimizer.get_evidence_refs()
        metrics = optimizer.get_metrics()

        rationale = explainer.generate_rationale(allocation, evidence_refs, metrics)

        results.append(
            {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "as_of": as_of,
                "allocations_json": json.dumps(allocation["allocations"]),
                "unallocated_budget_usd": allocation["unallocated"],
                "rationale": rationale,
                "evidence_refs_json": json.dumps(evidence_refs),
                "metrics_json": json.dumps(metrics),
            }
        )

    out_file = save_output(results)
    print(f"Saved {len(results)} case results to {out_file}")


if __name__ == "__main__":
    main()