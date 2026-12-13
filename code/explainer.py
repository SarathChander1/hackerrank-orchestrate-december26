
from __future__ import annotations

import re
from typing import Any


class Explainer:
    def __init__(self, llm_client=None):
        self.llm = llm_client

    @staticmethod
    def _get_allocation_fields(item: dict[str, Any]) -> tuple[str, str, float, str]:
        """
        Support both legacy and current optimizer allocation schemas.
        """

        ad_id = (
            item.get("ad_variant_id")
            or item.get("ad_id")
            or "unknown_ad"
        )

        scope_data = item.get("scope", {})

        if isinstance(scope_data, dict):
            scope_id = scope_data.get("scope_id", "unknown_scope")
        else:
            scope_id = item.get("scope_id", "unknown_scope")

        amount = item.get(
            "allocation_usd",
            item.get("allocated_usd", 0.0),
        )

        try:
            amount = float(amount)
        except (TypeError, ValueError):
            amount = 0.0

        status = item.get("status", "selected")

        return str(ad_id), str(scope_id), amount, str(status)

    def generate_rationale(
        self,
        allocation: dict[str, Any],
        evidence_refs: list[str],
        metrics: Any,
    ) -> str:

        if self.llm is None:
            return self._fallback_rationale(
                allocation,
                evidence_refs,
                metrics,
            )

        allowed_set = set(evidence_refs or [])

        prompt = (
            "You are a marketing analytics assistant.\n\n"
            f"Allocation Plan: {allocation}\n"
            f"Allowed Evidence IDs: {evidence_refs}\n"
            f"Decision Metrics: {metrics}\n\n"
            "Write a concise rationale explaining the allocation.\n"
            "Rules:\n"
            "1. Only cite IDs from the allowed evidence list.\n"
            "2. Do not invent numbers, metrics, or evidence IDs.\n"
            "3. Explain the objective and relevant guardrail.\n"
            "4. Mention unallocated budget when applicable.\n"
            "5. Do not claim statistical significance without evidence."
        )

        try:
            response = self.llm.chat(prompt)

            response_text = (
                response.strip()
                if isinstance(response, str)
                else str(response).strip()
            )

        except Exception:
            return self._fallback_rationale(
                allocation,
                evidence_refs,
                metrics,
            )

        mentioned_ids = set(
            re.findall(
                r"\b(?:e|bel|med|run|met|ab)_\d+\b",
                response_text,
            )
        )

        invalid_ids = mentioned_ids - allowed_set

        if invalid_ids:
            return self._fallback_rationale(
                allocation,
                evidence_refs,
                metrics,
            )

        return response_text

    @staticmethod
    def _fallback_rationale(
        allocation: dict[str, Any],
        evidence_refs: list[str],
        metrics: Any,
    ) -> str:

        items = allocation.get("allocations", [])

        try:
            unallocated = float(
                allocation.get("unallocated", 0.0)
            )
        except (TypeError, ValueError):
            unallocated = 0.0

        objective = allocation.get(
            "objective",
            "requested objective",
        )

        if not items:
            refs_str = (
                ", ".join(evidence_refs[:8])
                if evidence_refs
                else "none"
            )

            return (
                f"No budget was allocated for objective '{objective}'. "
                f"Unallocated budget: ${unallocated:.2f}. "
                f"Evidence references: {refs_str}."
            )

        allocation_parts = []

        for item in items[:5]:

            ad_id, scope_id, amount, status = (
                Explainer._get_allocation_fields(item)
            )

            allocation_parts.append(
                f"Ad {ad_id} in scope {scope_id}: "
                f"${amount:.2f} ({status})"
            )

        refs_str = (
            ", ".join(evidence_refs[:8])
            if evidence_refs
            else "none"
        )

        total_allocated = sum(
            Explainer._get_allocation_fields(item)[2]
            for item in items
        )

        return (
            f"Allocated ${total_allocated:.2f} across "
            f"{len(items)} ad-scope pair(s) for objective "
            f"'{objective}'. "
            + "; ".join(allocation_parts)
            + f". Unallocated budget: ${unallocated:.2f}. "
            f"Supporting evidence references: {refs_str}."
        )
