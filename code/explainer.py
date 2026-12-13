import re


class Explainer:
    def __init__(self, llm_client=None):
        self.llm = llm_client

    def generate_rationale(self, allocation: dict, evidence_refs: list[str], metrics: dict) -> str:
        allowed_set = set(evidence_refs or [])

        if self.llm is None:
            return self._fallback_rationale(allocation, evidence_refs, metrics)

        prompt = (
            "You are a marketing analytics assistant.\n"
            f"Allocation Plan: {allocation}\n"
            f"Allowed Evidence Edge IDs: {evidence_refs}\n"
            f"Summary Metrics: {metrics}\n\n"
            "Write a concise rationale explaining why this budget was allocated.\n"
            "Rules:\n"
            "1. Only cite edge IDs from Allowed Evidence Edge IDs.\n"
            "2. Do not invent numbers, metrics, or edge IDs.\n"
            "3. Briefly note any unallocated budget if present."
        )

        try:
            response = self.llm.chat(prompt)
            text = response.strip() if isinstance(response, str) else str(response).strip()
        except Exception:
            return self._fallback_rationale(allocation, evidence_refs, metrics)

        # Verify any edge-like tokens (e.g., e_12, met_3, run_1) match allowed_set
        mentioned_ids = set(re.findall(r"\b(?:e|bel|med|run|met|ab)_\d+\b", text))
        invalid_ids = mentioned_ids - allowed_set
        if invalid_ids:
            return self._fallback_rationale(allocation, evidence_refs, metrics)

        return text

    @staticmethod
    def _fallback_rationale(allocation: dict, evidence_refs: list[str], metrics: dict) -> str:
        items = allocation.get("allocations", [])
        unalloc = allocation.get("unallocated", 0.0)
        if not items:
            return f"No budget was allocated; unallocated balance is ${unalloc:.2f}."

        top_parts = [
            f"Ad {item['ad_id']} ({item['scope_id']}): ${item['allocated_usd']:.2f} [{item['status']}]"
            for item in items[:5]
        ]
        refs_str = ", ".join(evidence_refs[:8]) if evidence_refs else "none"
        return (
            f"Allocated across {len(items)} ad-scope pair(s): "
            + "; ".join(top_parts)
            + f". Unallocated budget: ${unalloc:.2f}. Evidence edges: {refs_str}."
        )