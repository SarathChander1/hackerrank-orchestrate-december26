"""Evidence-driven budget optimizer for the December 2026 marketing challenge.

Consumes the case-specific MultiDiGraph built by graph_builder.py /
graph_query.py. Pass the matching marketing_requests.csv row as `request`;
the objective and guardrail are request-level data, not graph attributes.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Mapping

try:
    from config import TESTING_ONLY_MAX_BUDGET
except Exception:
    TESTING_ONLY_MAX_BUDGET = 10.0


OBJECTIVES = {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}


def _dict(value: Any) -> dict:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_dict"):
        try:
            return dict(value.to_dict())
        except Exception:
            return {}
    return {}


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    result = str(value).strip()
    return default if result.lower() in {"", "nan", "none", "null"} else result


def _num(value: Any):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _bool(value: Any):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return True
    if s in {"0", "false", "no", "n"}:
        return False
    return None


def _nodes(graph, kind):
    return [(n, d) for n, d in graph.nodes(data=True) if d.get("type") == kind]


def _out(graph, node):
    try:
        return list(graph.out_edges(node, keys=True, data=True))
    except TypeError:
        return [(u, v, None, d) for u, v, d in graph.out_edges(node, data=True)]


def _incoming(graph, node):
    try:
        return list(graph.in_edges(node, keys=True, data=True))
    except TypeError:
        return [(u, v, None, d) for u, v, d in graph.in_edges(node, data=True)]


def _id(node, prefix):
    prefix += ":"
    return str(node)[len(prefix):] if str(node).startswith(prefix) else str(node)


class BudgetOptimizer:
    """Rank placements by request-specific marginal value, subject to hard caps."""

    def __init__(
        self,
        subgraph,
        request=None,
        campaign_id=None,
        guardrail_metric_name=None,
        guardrail_limit=None,
        allow_testing=True,
        testing_only_max_budget=None,
    ):
        self.subgraph = subgraph
        self.request = _dict(request)
        self.campaign_id = _text(campaign_id or self.request.get("campaign_id"))
        self.objective = _text(self.request.get("objective")).lower()
        self.success_event = _text(self.request.get("success_event"))
        self.secondary_name = _text(
            guardrail_metric_name or self.request.get("secondary_metric")
        )
        self.secondary_operator = _text(
            self.request.get("secondary_operator"), "<="
        )
        self.secondary_limit = _num(self.request.get("secondary_limit_pct"))
        if self.secondary_limit is None:
            self.secondary_limit = _num(guardrail_limit)
        self.allow_testing = bool(allow_testing)
        self.test_cap = (
            _num(testing_only_max_budget)
            if _num(testing_only_max_budget) is not None
            else float(TESTING_ONLY_MAX_BUDGET)
        )
        self.evidence_refs = []
        self._evidence_keys = set()
        self.decision_metrics = []
        self.pairs = []
        self.summary = {
            "objective": self.objective or None,
            "success_event": self.success_event or None,
            "secondary_metric": self.secondary_name or None,
            "candidate_pairs": 0,
            "eligible_pairs": 0,
            "allocated_pairs": 0,
            "warnings": [],
        }
        self._build()

    def _evidence(self, source_id, detail):
        sid = _text(source_id)
        if not sid:
            return
        key = (sid, detail)
        if key not in self._evidence_keys:
            self._evidence_keys.add(key)
            self.evidence_refs.append({"source_id": sid, "detail": detail})

    def _report_nodes(self, delivery_node, relation):
        return [
            (v, dict(self.subgraph.nodes[v]))
            for _, v, _, edge in _out(self.subgraph, delivery_node)
            if edge.get("relation") == relation and self.subgraph.has_node(v)
        ]

    def _secondary_pass(self, rate):
        if rate is None or self.secondary_limit is None:
            return None
        op, limit = self.secondary_operator, self.secondary_limit
        return {
            "<=": rate <= limit,
            "<": rate < limit,
            ">=": rate >= limit,
            ">": rate > limit,
        }.get(op)

    def _contribution(self, ad_id):
        # Explicit signed per-ad terms in the question take precedence.
        question = _text(self.request.get("question"))
        aid = re.escape(ad_id)
        # Prefer an amount explicitly attached to this ad ID. This avoids
        # accidentally assigning the first ad's amount to a later ad when
        # several signed terms appear in the same sentence.
        patterns = (
            rf"\$\s*([\d.]+)(?:\s*per\s*(?:qualifying\s+)?(?:unit|order|outcome))?\s*for\s+{aid}\b",
            rf"\b{aid}\b[^\n.]{{0,120}}?\$\s*([\d.]+)\s*(?:per|/)\s*(?:qualifying\s+)?(?:unit|order|outcome)",
            rf"\$\s*([\d.]+)\s*(?:per|/)\s*(?:qualifying\s+)?(?:unit|order|outcome)[^\n.]{{0,120}}?\b{aid}\b",
        )
        for pattern in patterns:
            match = re.search(pattern, question, re.I)
            if match:
                return float(match.group(1))
        value = _num(self.request.get("outcome_value_usd"))
        if value is None:
            return None
        return value - (_num(self.request.get("incentive_cost_usd")) or 0.0)

    def _build(self):
        # Some requests explicitly require a minimum number of confirmed
        # historical outcomes before an otherwise unproven placement can run.
        question = _text(self.request.get("question"))
        threshold_match = re.search(
            r"require\s+at\s+least\s+(\d+)\s+confirmed\s+outcomes",
            question,
            flags=re.IGNORECASE,
        )
        self.minimum_confirmed_outcomes = (
            int(threshold_match.group(1)) if threshold_match else None
        )
        if self.objective not in OBJECTIVES:
            self.summary["warnings"].append(
                f"Unsupported objective {self.objective!r}; no allocation will be made."
            )
            return
        if not self.campaign_id or not self.success_event:
            self.summary["warnings"].append(
                "campaign_id or success_event is missing; no allocation will be made."
            )
            return
        if not self.secondary_name or self.secondary_limit is None:
            self.summary["warnings"].append(
                "Secondary metric/limit missing; no placement can pass the hard guardrail."
            )

        scopes = dict(_nodes(self.subgraph, "Scope"))
        ads = dict(_nodes(self.subgraph, "Ad"))
        deliveries = dict(_nodes(self.subgraph, "Delivery"))

        # Active AdLimit nodes are already point-in-time filtered by graph_query.
        limits = defaultdict(list)
        for node, attrs in _nodes(self.subgraph, "AdLimit"):
            aid, sid = _text(attrs.get("ad_id")), _text(attrs.get("scope_id"))
            if aid and sid:
                limits[(aid, sid)].append((node, attrs))

        # Group actual deliveries by exact ad × scope placement.
        groups = {}
        for dnode, dattrs in deliveries.items():
            anode = next(
                (u for u, _, _, e in _incoming(self.subgraph, dnode)
                 if e.get("relation") == "HAS_DELIVERY"), None
            )
            snode = next(
                (v for _, v, _, e in _out(self.subgraph, dnode)
                 if e.get("relation") == "DELIVERED_IN"), None
            )
            if anode not in ads or snode not in scopes:
                continue
            ad, scope = ads[anode], scopes[snode]
            aid = _text(ad.get("ad_id"), _id(anode, "ad"))
            sid = _text(scope.get("scope_id"), _id(snode, "scope"))
            if _text(ad.get("campaign_id")) != self.campaign_id:
                continue
            # Missing eligibility is not permission to spend.
            if _bool(scope.get("eligible")) is not True:
                continue
            key = (aid, sid)
            p = groups.setdefault(key, {
                "ad_id": aid, "scope_id": sid, "ad": ad, "scope": scope,
                "deliveries": [], "spend": 0.0,
                "confirmed": 0.0, "pending": 0.0,
                "has_confirmed": False, "has_pending": False,
                "sec_num": 0.0, "sec_den": 0.0,
                "has_sec": False, "has_pending_sec": False,
                "outcome_refs": [], "secondary_refs": [],
                "delivery_ids": [], "limit_ids": [],
            })
            p["deliveries"].append((dnode, dattrs))

        self.summary["candidate_pairs"] = len(groups)

        for key, p in groups.items():
            for dnode, delivery in p["deliveries"]:
                spend = _num(delivery.get("spend_usd"))
                if spend is not None and spend > 0:
                    p["spend"] += spend
                did = _text(delivery.get("delivery_id"), _id(dnode, "delivery"))
                if did:
                    p["delivery_ids"].append(did)

                for rnode, report in self._report_nodes(dnode, "HAS_OUTCOME_REPORT"):
                    if _text(report.get("event")).lower() != self.success_event.lower():
                        continue
                    count = _num(report.get("count"))
                    if count is None:
                        continue
                    status = _text(report.get("availability_status"), "unavailable").lower()
                    rid = _text(report.get("report_id"), _id(rnode, "outcome_report"))
                    if status == "confirmed":
                        p["confirmed"] += count
                        p["has_confirmed"] = True
                        p["outcome_refs"].append(rid)
                        self._evidence(rid, f"{did}: confirmed {self.success_event} count={count:g}.")
                    elif status == "pending":
                        p["pending"] += count
                        p["has_pending"] = True
                        self._evidence(rid, f"{did}: pending {self.success_event}; excluded from confirmed outcomes.")

                for rnode, report in self._report_nodes(dnode, "HAS_SECONDARY_REPORT"):
                    if _text(report.get("metric")).lower() != self.secondary_name.lower():
                        continue
                    status = _text(report.get("availability_status"), "unavailable").lower()
                    num, den = _num(report.get("numerator")), _num(report.get("denominator"))
                    if num is None or den is None or den <= 0:
                        continue
                    rid = _text(report.get("report_id"), _id(rnode, "secondary_report"))
                    if status == "confirmed":
                        p["sec_num"] += num
                        p["sec_den"] += den
                        p["has_sec"] = True
                        p["secondary_refs"].append(rid)
                        self._evidence(rid, f"{did}: {self.secondary_name} numerator={num:g}, denominator={den:g}.")
                    elif status == "pending":
                        p["has_pending_sec"] = True
                        self._evidence(rid, f"{did}: pending {self.secondary_name}; excluded from guardrail pass.")

            # Scope cap is shared across placements in that scope.
            scope_cap = _num(p["scope"].get("max_spend_usd"))
            p["scope_cap"] = max(0.0, scope_cap) if scope_cap is not None else math.inf

            # AdLimit cap applies to this exact ad/scope. Preserve explicit zero.
            ad_cap = math.inf
            for lnode, lattrs in limits.get(key, []):
                cap = _num(lattrs.get("max_spend_usd"))
                if cap is not None:
                    ad_cap = min(ad_cap, max(0.0, cap))
                lid = _text(lattrs.get("limit_id"), _id(lnode, "ad_limit"))
                p["limit_ids"].append(lid)
                self._evidence(lattrs.get("source_id") or lid,
                               f"Active spend/capacity limit for {p['ad_id']} in {p['scope_id']}: max_spend_usd={cap}.")

            p["ad_limit_cap"] = ad_cap
            p["placement_cap"] = min(p["scope_cap"], ad_cap)
            p["max_spend"] = p["placement_cap"]

            if p["has_sec"] and p["sec_den"] > 0:
                p["secondary_rate"] = 100.0 * p["sec_num"] / p["sec_den"]
                p["secondary_status"] = "confirmed"
            elif p["has_pending_sec"]:
                p["secondary_rate"], p["secondary_status"] = None, "pending"
            else:
                p["secondary_rate"], p["secondary_status"] = None, "unavailable"
            p["secondary_pass"] = self._secondary_pass(p["secondary_rate"])

            if p["has_confirmed"]:
                p["primary_status"] = "confirmed"
                p["primary_value"] = p["confirmed"]
            elif p["has_pending"]:
                p["primary_status"] = "pending"
                p["primary_value"] = None
            else:
                p["primary_status"] = "unavailable"
                p["primary_value"] = None

            if p["spend"] > 0 and p["has_confirmed"]:
                p["outcome_rate"] = max(0.0, p["confirmed"]) / p["spend"]
                p["cpo"] = p["spend"] / p["confirmed"] if p["confirmed"] > 0 else None
            else:
                p["outcome_rate"], p["cpo"] = None, None

            p["unit_contribution"] = self._contribution(p["ad_id"])
            if self.objective == "net_value":
                p["score"] = (
                    p["unit_contribution"] * p["outcome_rate"] - 1.0
                    if p["unit_contribution"] is not None and p["outcome_rate"] is not None
                    else None
                )
            else:
                p["score"] = p["outcome_rate"]

            # A guardrail needs settled evidence and a pass. Unknown is not pass.
            if p["max_spend"] <= 0:
                p["status"] = "blocked_zero_capacity"
            elif p["secondary_pass"] is not True:
                p["status"] = (
                    "blocked_secondary_pending" if p["secondary_status"] == "pending"
                    else "blocked_secondary_unavailable" if p["secondary_status"] == "unavailable"
                    else "blocked_secondary_limit"
                )
            elif (
                self.minimum_confirmed_outcomes is not None
                and p["confirmed"] < self.minimum_confirmed_outcomes
            ):
                p["status"] = "blocked_minimum_confirmed_outcomes"
            elif p["outcome_rate"] is not None and p["outcome_rate"] > 0:
                p["status"] = (
                    "eligible" if self.objective != "net_value" or
                    (p["score"] is not None and p["score"] > 0)
                    else "not_economically_viable"
                )
            elif p["primary_status"] == "unavailable" and self.allow_testing and self.test_cap > 0:
                p["status"] = "testing_only"
            else:
                p["status"] = "blocked_no_confirmed_outcomes"

            if p["status"] == "testing_only":
                p["max_spend"] = min(p["max_spend"], self.test_cap)

            self.pairs.append(p)
            self._metric(p)

        self.summary["candidate_pairs"] = len(self.pairs)
        self.summary["eligible_pairs"] = sum(
            p["status"] in {"eligible", "testing_only"} for p in self.pairs
        )

    def _metric(self, p):
        if self.objective == "net_value":
            primary_value, unit = p["score"], "net_value_per_incremental_USD"
        elif self.objective == "max_confirmed_outcomes":
            primary_value, unit = p["confirmed"], "outcomes"
        else:
            primary_value, unit = p["cpo"], "USD_per_outcome"
        self.decision_metrics.append({
            "ad_variant_id": p["ad_id"],
            "scope": {"scope_id": p["scope_id"]},
            "primary": {
                "name": self.objective,
                "value": round(primary_value, 6) if primary_value is not None else None,
                "unit": unit,
                "status": p["primary_status"] if primary_value is not None else "unavailable",
            },
            "secondary": {
                "name": self.secondary_name or None,
                "value": round(p["secondary_rate"], 6) if p["secondary_rate"] is not None else None,
                "unit": "percent",
                "status": p["secondary_status"],
                "operator": self.secondary_operator,
                "limit": self.secondary_limit,
                "meets_limit": p["secondary_pass"],
            },
        })

    def solve(self, total_budget: float, request=None):
        """Greedy continuous-dollar allocation with shared scope and placement caps."""
        if request is not None:
            self.__init__(
                self.subgraph, request=request, campaign_id=self.campaign_id,
                allow_testing=self.allow_testing, testing_only_max_budget=self.test_cap
            )
        budget = _num(total_budget)
        if budget is None or budget < 0:
            raise ValueError("total_budget must be a finite non-negative number")

        candidates = [p for p in self.pairs
                      if p["status"] in {"eligible", "testing_only"} and p["max_spend"] > 0]
        candidates.sort(key=lambda p: (
            p["status"] == "eligible",
            p["score"] if p["score"] is not None else -math.inf,
            p["ad_id"], p["scope_id"]
        ), reverse=True)

        remaining = budget
        remaining_testing_budget = self.test_cap
        scope_spend = defaultdict(float)
        allocations = []
        for p in candidates:
            if remaining < 0.01:
                break
            cap = p["scope_cap"]
            scope_room = max(0.0, cap - scope_spend[p["scope_id"]]) if math.isfinite(cap) else remaining
            amount = min(remaining, scope_room, p["max_spend"])

            if p["status"] == "testing_only":
                amount = min(amount, remaining_testing_budget)
            amount = math.floor((amount + 1e-9) * 100) / 100
            if amount < 0.01:
                continue
            allocations.append({
                "ad_variant_id": p["ad_id"],
                "scope": {"scope_id": p["scope_id"]},
                "allocation_usd": round(amount, 2),
            })
            scope_spend[p["scope_id"]] += amount
            remaining = max(0.0, remaining - amount)
            if p["status"] == "testing_only":
                remaining_testing_budget = max(
                    0.0,
                    remaining_testing_budget - amount,
                )
            self._evidence(p["ad"].get("source_id") or p["ad_id"],
                           f"Selected {p['ad_id']} for approved scope {p['scope_id']}.")
            for did in p["delivery_ids"]:
                self._evidence(did, f"Historical delivery evidence for {p['ad_id']} in {p['scope_id']}.")

        allocated = round(sum(a["allocation_usd"] for a in allocations), 2)
        unallocated = round(max(0.0, budget - allocated), 2)
        self.summary.update({
            "total_budget_usd": round(budget, 2),
            "total_allocated_usd": allocated,
            "unallocated_budget_usd": unallocated,
            "allocated_pairs": len(allocations),
            "allocation_method": "evidence_ranked_greedy_with_hard_caps",
            "testing_only_candidates": sum(p["status"] == "testing_only" for p in candidates),
        })
        if abs(allocated + unallocated - round(budget, 2)) > 0.011:
            raise RuntimeError("Budget reconciliation failed.")
        return {
            "allocations": allocations,
            "unallocated": unallocated,
            "total_allocated": allocated,
            "objective": self.objective,
        }

    def get_evidence_refs(self):
        """Return source IDs for compatibility with the existing explainer."""
        return [item["source_id"] for item in self.evidence_refs]

    def get_evidence_details(self):
        """Return the challenge-schema objects: {source_id, detail}."""
        return list(self.evidence_refs)

    def get_metrics(self):
        return dict(self.summary)

    def get_decision_metrics(self):
        return list(self.decision_metrics)

    def get_candidate_diagnostics(self):
        
        return [{
            "ad_variant_id": p["ad_id"],
            "scope_id": p["scope_id"],
            "status": p["status"],
            "historical_spend_usd": round(p["spend"], 2),
            "confirmed_outcomes": p["confirmed"] if p["has_confirmed"] else None,
            "pending_outcomes": p["pending"] if p["has_pending"] else None,
            "outcomes_per_historical_usd": p["outcome_rate"],
            "cost_per_outcome_usd": p["cpo"],
            "secondary_rate_pct": p["secondary_rate"],
            "secondary_meets_limit": p["secondary_pass"],
            "scope_cap_usd": (
                None if math.isinf(p["scope_cap"]) else p["scope_cap"]
            ),
            "ad_limit_cap_usd": (
                None if math.isinf(p["ad_limit_cap"]) else p["ad_limit_cap"]
            ),
            "placement_cap_usd": (
                None if math.isinf(p["placement_cap"]) else p["placement_cap"]
            ),
            "max_spend_usd": (
                None if math.isinf(p["max_spend"]) else p["max_spend"]
            ),
            "unit_contribution_usd": p["unit_contribution"],
            "marginal_score": p["score"],
            "delivery_ids": list(p["delivery_ids"]),
            "outcome_report_ids": list(p["outcome_refs"]),
            "secondary_report_ids": list(p["secondary_refs"]),
            "ad_limit_ids": list(p["limit_ids"]),
            "scope_eligible": _bool(p["scope"].get("eligible")) is True,
        } for p in self.pairs]
