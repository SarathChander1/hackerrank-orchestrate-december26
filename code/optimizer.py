import numpy as np
from scipy.optimize import linprog
from config import (
    AB_TEST_SIG_THRESHOLD,
    DEFAULT_GUARDRAIL_LIMIT,
    EB_PRIOR_STRENGTH,
    MIN_ALLOCATION,
    REGULARIZATION_LAMBDA,
    TESTING_ONLY_MAX_BUDGET,
)


class BudgetOptimizer:
    def __init__(
        self,
        subgraph,
        guardrail_metric_name: str = "uninstall_rate",
        guardrail_limit: float = DEFAULT_GUARDRAIL_LIMIT,
        allow_testing: bool = True,
    ):
        self.subgraph = subgraph
        self.guardrail_metric_name = guardrail_metric_name
        self.guardrail_limit = float(guardrail_limit)
        self.allow_testing = bool(allow_testing)

        self.evidence_refs: list[str] = []
        self.pruned_refs: list[str] = []
        self.metrics_summary: dict = {}
        self.pairs: list[dict] = self._extract_and_evaluate_pairs()

    def _get_ab_suppressed_ads(self) -> set[str]:
        suppressed = set()
        for u, v, data in self.subgraph.edges(data=True):
            if data.get("relation") == "A/B_TESTED_WITH":
                p_val = data.get("p_value")
                winner = data.get("winner")
                if winner is not None and p_val is not None and float(p_val) <= AB_TEST_SIG_THRESHOLD:
                    winner_node = f"A_{winner}" if not str(winner).startswith("A_") else str(winner)
                    for cand in (u, v):
                        if cand != winner_node:
                            suppressed.add(cand)
                            if data.get("edge_id"):
                                self.pruned_refs.append(data["edge_id"])
        return suppressed

    def _extract_and_evaluate_pairs(self) -> list[dict]:
        suppressed_ads = self._get_ab_suppressed_ads()

        ad_nodes = [n for n, d in self.subgraph.nodes(data=True) if d.get("type") == "Ad"]
        raw_records = []
        all_rates = []

        for ad_node in ad_nodes:
            ad_data = self.subgraph.nodes[ad_node]
            ad_id = ad_data.get("ad_id", ad_node.replace("A_", "", 1))
            ad_limit = ad_data.get("ad_limit") or ad_data.get("max_budget")
            ad_limit = float(ad_limit) if ad_limit is not None else float("inf")

            # Scopes linked to this ad
            scopes = []
            for _, nbr, edata in self.subgraph.out_edges(ad_node, data=True):
                if edata.get("relation") == "RUNS_IN" and self.subgraph.has_node(nbr):
                    s_data = self.subgraph.nodes[nbr]
                    s_id = s_data.get("scope_id", nbr.replace("S_", "", 1))
                    s_cap = s_data.get("scope_cap") or s_data.get("budget_cap")
                    s_cap = float(s_cap) if s_cap is not None else float("inf")
                    scopes.append((s_id, s_cap, edata.get("edge_id")))

            if not scopes:
                scopes.append(("GLOBAL", float("inf"), None))

            # Metrics attached to this ad
            metric_edges = []
            for _, nbr, edata in self.subgraph.out_edges(ad_node, data=True):
                if edata.get("relation") == "MEASURED_BY":
                    metric_edges.append(edata)

            guardrail_edges = [
                e for e in metric_edges if e.get("metric_name") == self.guardrail_metric_name
            ]
            rate_edges = [
                e
                for e in metric_edges
                if e.get("metric_name")
                in ("conversion_rate", "cvr", "outcome_rate", "roas", "ctr")
            ]

            # Latest guardrail value if present
            guardrail_edges_sorted = sorted(
                guardrail_edges, key=lambda x: (x.get("date") or "", x.get("edge_id") or "")
            )
            latest_guardrail = guardrail_edges_sorted[-1] if guardrail_edges_sorted else None

            # Conversion / value rate
            if rate_edges:
                rate_edges_sorted = sorted(
                    rate_edges, key=lambda x: (x.get("date") or "", x.get("edge_id") or "")
                )
                best_rate_edge = rate_edges_sorted[-1]
                raw_rate = float(best_rate_edge["value"])
                sample_size = float(best_rate_edge.get("sample_size") or 100.0)
                rate_edge_id = best_rate_edge.get("edge_id")
            else:
                # Fallback if only cost_per_order / cpa is reported
                cpo_edges = [
                    e
                    for e in metric_edges
                    if e.get("metric_name") in ("cost_per_order", "cpa", "cost_per_outcome")
                    and float(e.get("value", 0)) > 0
                ]
                if cpo_edges:
                    cpo_edges_sorted = sorted(
                        cpo_edges, key=lambda x: (x.get("date") or "", x.get("edge_id") or "")
                    )
                    best_rate_edge = cpo_edges_sorted[-1]
                    raw_rate = 1.0 / float(best_rate_edge["value"])
                    sample_size = float(best_rate_edge.get("sample_size") or 100.0)
                    rate_edge_id = best_rate_edge.get("edge_id")
                else:
                    raw_rate = 0.01
                    sample_size = 10.0
                    rate_edge_id = None

            all_rates.append(raw_rate)

            for s_id, s_cap, run_eid in scopes:
                raw_records.append(
                    {
                        "ad_node": ad_node,
                        "ad_id": ad_id,
                        "scope_id": s_id,
                        "raw_rate": raw_rate,
                        "sample_size": sample_size,
                        "guardrail_edge": latest_guardrail,
                        "rate_edge_id": rate_edge_id,
                        "run_edge_id": run_eid,
                        "upper_cap": min(ad_limit, s_cap),
                    }
                )

        prior_mean = float(np.mean(all_rates)) if all_rates else 0.01
        self.metrics_summary["prior_rate"] = round(prior_mean, 6)
        self.metrics_summary["candidate_pairs"] = len(raw_records)

        eligible_pairs = []
        for rec in raw_records:
            ad_node = rec["ad_node"]
            g_edge = rec["guardrail_edge"]

            if ad_node in suppressed_ads:
                rec["status"] = "pruned_ab_loser"
                continue

            if g_edge is None:
                if not self.allow_testing:
                    rec["status"] = "pruned_missing_guardrail"
                    continue
                status = "testing_only"
                max_spend = min(rec["upper_cap"], TESTING_ONLY_MAX_BUDGET)
                g_edge_id = None
            else:
                g_val = float(g_edge["value"])
                g_edge_id = g_edge.get("edge_id")
                if g_val > self.guardrail_limit:
                    rec["status"] = "pruned_guardrail"
                    if g_edge_id:
                        self.pruned_refs.append(g_edge_id)
                    continue
                status = "eligible"
                max_spend = rec["upper_cap"]

            if max_spend <= 0 or np.isinf(max_spend):
                max_spend = 1000.0 if np.isinf(max_spend) else max_spend

            # Empirical Bayes shrinkage toward prior_mean
            n = rec["sample_size"]
            smoothed_rate = (rec["raw_rate"] * n + prior_mean * EB_PRIOR_STRENGTH) / (
                n + EB_PRIOR_STRENGTH
            )

            rec["status"] = status
            rec["smoothed_rate"] = smoothed_rate
            rec["max_spend"] = float(max_spend)
            rec["guardrail_edge_id"] = g_edge_id
            eligible_pairs.append(rec)

        self.metrics_summary["eligible_pairs"] = len(eligible_pairs)
        return eligible_pairs

    def _finalize_allocations(self, x_vec: np.ndarray, total_budget: float) -> dict:
        allocations = []
        used_edges = set()
        total_allocated = 0.0

        for pair, amt in zip(self.pairs, x_vec):
            spend = round(float(max(0.0, amt)), 2)
            if spend > 0.0:
                total_allocated += spend
                allocations.append(
                    {
                        "ad_id": pair["ad_id"],
                        "scope_id": pair["scope_id"],
                        "allocated_usd": spend,
                        "status": pair["status"],
                        "expected_rate": round(pair["smoothed_rate"], 6),
                    }
                )
                for eid in (pair["rate_edge_id"], pair["run_edge_id"], pair["guardrail_edge_id"]):
                    if eid:
                        used_edges.add(eid)

        self.evidence_refs = sorted(used_edges)
        unallocated = round(max(0.0, float(total_budget) - total_allocated), 2)
        self.metrics_summary["total_allocated_usd"] = round(total_allocated, 2)
        self.metrics_summary["unallocated_budget_usd"] = unallocated

        return {
            "allocations": allocations,
            "unallocated": unallocated,
        }

    def _greedy_fallback(self, total_budget: float) -> dict:
        remaining = float(total_budget)
        x_vec = np.zeros(len(self.pairs), dtype=float)
        ad_spent = {}
        scope_spent = {}

        order = sorted(
            range(len(self.pairs)),
            key=lambda i: self.pairs[i]["smoothed_rate"],
            reverse=True,
        )

        for idx in order:
            if remaining <= 0:
                break
            p = self.pairs[idx]
            a_used = ad_spent.get(p["ad_id"], 0.0)
            s_used = scope_spent.get(p["scope_id"], 0.0)
            headroom = min(remaining, p["max_spend"] - a_used, p["max_spend"] - s_used)
            if headroom > 0:
                x_vec[idx] = headroom
                remaining -= headroom
                ad_spent[p["ad_id"]] = a_used + headroom
                scope_spent[p["scope_id"]] = s_used + headroom

        return self._finalize_allocations(x_vec, total_budget)

    def solve(self, total_budget: float) -> dict:
        budget = float(total_budget)
        if budget <= 0 or not self.pairs:
            return self._finalize_allocations(np.zeros(len(self.pairs)), budget)

        n_vars = len(self.pairs)
        rates = np.array([p["smoothed_rate"] for p in self.pairs], dtype=float)
        bounds = [(0.0, max(0.0, p["max_spend"])) for p in self.pairs]

        # Linear objective to minimize: -(rate - penalty_per_dollar) * x
        adjusted_weights = np.maximum(rates - REGULARIZATION_LAMBDA * 1e-4, 1e-6)
        c = -adjusted_weights

        # Constraint 1: sum(x) <= budget
        # Constraint 2: sum of spend per ad_id <= max_spend
        ad_groups = {}
        for idx, p in enumerate(self.pairs):
            ad_groups.setdefault(p["ad_id"], []).append(idx)

        rows_A = [np.ones(n_vars, dtype=float)]
        rows_b = [budget]

        for ad_id, idxs in ad_groups.items():
            row = np.zeros(n_vars, dtype=float)
            cap = min(self.pairs[i]["max_spend"] for i in idxs)
            row[idxs] = 1.0
            rows_A.append(row)
            rows_b.append(cap)

        A_ub = np.vstack(rows_A)
        b_ub = np.array(rows_b, dtype=float)

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.success and res.x is not None:
            return self._finalize_allocations(res.x, budget)

        return self._greedy_fallback(budget)

    def get_evidence_refs(self) -> list[str]:
        return self.evidence_refs

    def get_metrics(self) -> dict:
        return self.metrics_summary