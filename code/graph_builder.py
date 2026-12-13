
from __future__ import annotations

import json
import math
import sqlite3
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any

import networkx as nx

from config import DATASET_DIR


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def is_missing(value: Any) -> bool:
    """Return True for None, NaN and pandas-like missing scalar values."""
    if value is None:
        return True

    try:
        return bool(math.isnan(value))
    except (TypeError, ValueError):
        return False


def clean_value(value: Any) -> Any:
    """Convert SQLite values into graph-safe Python values."""
    if is_missing(value):
        return None

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    return value


def normalize_date(value: Any) -> str | None:
    """
    Normalize date/datetime strings to YYYY-MM-DD.

    Returns None for missing or unparseable values. This deliberately
    does not silently convert an invalid date into a valid date.
    """
    if is_missing(value):
        return None

    raw = str(value).strip()
    if not raw:
        return None

    try:
        return date.fromisoformat(raw[:10]).isoformat()
    except ValueError:
        pass

    try:
        return datetime.fromisoformat(
            raw.replace("Z", "+00:00")
        ).date().isoformat()
    except ValueError:
        return None


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: clean_value(row[key]) for key in row.keys()}


def normalize_brand_filename(value: Any) -> str:
    """Normalize a brand name to its campaign-brief filename stem."""
    import re
    import unicodedata

    value = unicodedata.normalize("NFKD", str(value or ""))
    value = value.encode("ascii", "ignore").decode("ascii").lower().strip()
    value = value.replace("&", " and ")
    value = re.sub(r"['’`]", "", value)
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")

    # Brand-specific spelling/slug exceptions in this dataset.
    return {
        "at-and-t": "att",
        "hershey-s": "hersheys",
    }.get(value, value)


def add_edge(
    graph: nx.MultiDiGraph,
    source: str,
    target: str,
    relation: str,
    source_id: str | None = None,
    **attrs: Any,
) -> None:
    """
    Add an explicitly typed relationship.

    source_id is the original dataset record ID where one exists.
    Synthetic graph edge keys are not used as evidence citations.
    """
    edge_key = (
        f"{relation}:{source_id}"
        if source_id
        else f"{relation}:{graph.number_of_edges() + 1}"
    )

    # MultiDiGraph permits repeated edges. Ensure the key is unique.
    base_key = edge_key
    suffix = 1

    while graph.has_edge(source, target, key=edge_key):
        suffix += 1
        edge_key = f"{base_key}:{suffix}"

    graph.add_edge(
        source,
        target,
        key=edge_key,
        relation=relation,
        source_id=source_id,
        **attrs,
    )


# ---------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------

class GraphBuilder:
    """
    Builds a master evidence graph from the challenge dataset.

    Graph nodes represent source entities and source records.
    Graph edges preserve the original relationships between records.

    The master graph is not filtered by an individual request's as_of
    date. Point-in-time filtering is performed by SubgraphExtractor.
    """

    DATABASE_TABLES = {
        "ads.sqlite": "ads",
        "case_scopes.sqlite": "case_scopes",
        "delivery_report.sqlite": "delivery_report",
        "outcome_reports.sqlite": "outcome_reports",
        "secondary_reports.sqlite": "secondary_reports",
        "ad_limits.sqlite": "ad_limits",
        "ab_tests.sqlite": "ab_tests",
        "video_segment_metrics.sqlite": "video_segment_metrics",
    }

    def __init__(self, dataset_dir: str | Path = DATASET_DIR):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.G = nx.MultiDiGraph()
        self.diagnostics: dict[str, list[dict[str, Any]]] = {
            "missing_databases": [],
            "missing_tables": [],
            "orphan_records": [],
            "duplicate_ids": [],
            "invalid_dates": [],
        }

        self._tables: dict[str, list[dict[str, Any]]] = {}
        self._build_graph()

    # -----------------------------------------------------------------
    # SQLite loading
    # -----------------------------------------------------------------

    def _read_table(
        self,
        db_filename: str,
        table_name: str,
    ) -> list[dict[str, Any]]:
        db_path = self.dataset_dir / db_filename

        if not db_path.exists():
            self.diagnostics["missing_databases"].append(
                {"database": db_filename}
            )
            return []

        connection = sqlite3.connect(str(db_path))
        connection.row_factory = sqlite3.Row

        try:
            table_exists = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table' AND name = ?
                """,
                (table_name,),
            ).fetchone()

            if table_exists is None:
                self.diagnostics["missing_tables"].append(
                    {
                        "database": db_filename,
                        "table": table_name,
                    }
                )
                return []

            rows = connection.execute(
                f'SELECT * FROM "{table_name}"'
            ).fetchall()

            return [row_to_dict(row) for row in rows]

        finally:
            connection.close()

    def _load_all_tables(self) -> None:
        for database, table in self.DATABASE_TABLES.items():
            self._tables[table] = self._read_table(database, table)

    # -----------------------------------------------------------------
    # Node helpers
    # -----------------------------------------------------------------

    def _add_entity(
        self,
        node_id: str,
        node_type: str,
        attrs: dict[str, Any],
    ) -> None:
        if self.G.has_node(node_id):
            self.diagnostics["duplicate_ids"].append(
                {
                    "node_id": node_id,
                    "node_type": node_type,
                }
            )
            self.G.nodes[node_id].update(
                {k: v for k, v in attrs.items() if v is not None}
            )
            return

        self.G.add_node(
            node_id,
            type=node_type,
            **{k: v for k, v in attrs.items() if v is not None},
        )

    def _ensure_campaign(
        self,
        campaign_id: str,
    ) -> str:
        node_id = f"campaign:{campaign_id}"

        if not self.G.has_node(node_id):
            self._add_entity(
                node_id,
                "Campaign",
                {"campaign_id": campaign_id},
            )

        return node_id

    def _ensure_case(
        self,
        case_id: str,
    ) -> str:
        node_id = f"case:{case_id}"

        if not self.G.has_node(node_id):
            self._add_entity(
                node_id,
                "Case",
                {"case_id": case_id},
            )

        return node_id

    def _ensure_ad(
        self,
        ad_id: str,
    ) -> str:
        return f"ad:{ad_id}"

    def _ensure_scope(
        self,
        scope_id: str,
    ) -> str:
        return f"scope:{scope_id}"

    def _ensure_delivery(
        self,
        delivery_id: str,
    ) -> str:
        return f"delivery:{delivery_id}"

    # -----------------------------------------------------------------
    # Campaign briefs
    # -----------------------------------------------------------------

    def _ingest_campaign_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"

        if not briefs_dir.exists():
            return

        for path in sorted(briefs_dir.glob("*.md")):
            campaign_name = path.stem
            brief_text = path.read_text(encoding="utf-8")

            # Campaign IDs are connected later through ads. The brief
            # filename is retained as a searchable campaign attribute.
            node_id = f"brief:{campaign_name}"

            self._add_entity(
                node_id,
                "CampaignBrief",
                {
                    "brief_id": campaign_name,
                    "filename": path.name,
                    "content": brief_text,
                    "source_id": path.name,
                },
            )

    # -----------------------------------------------------------------
    # Ads and campaigns
    # -----------------------------------------------------------------

    def _ingest_ads(self) -> None:
        for row in self._tables.get("ads", []):
            ad_id = row.get("ad_id")
            campaign_id = row.get("campaign_id")

            if not ad_id:
                continue

            ad_id = str(ad_id)
            ad_node = self._ensure_ad(ad_id)

            self._add_entity(
                ad_node,
                "Ad",
                {
                    **row,
                    "ad_id": ad_id,
                    "campaign_id": str(campaign_id)
                    if campaign_id is not None
                    else None,
                    "source_id": ad_id,
                },
            )

            if campaign_id is not None:
                campaign_id = str(campaign_id)
                campaign_node = self._ensure_campaign(campaign_id)

                add_edge(
                    self.G,
                    campaign_node,
                    ad_node,
                    "HAS_AD",
                    source_id=ad_id,
                )

    # -----------------------------------------------------------------
    # Case-specific scopes
    # -----------------------------------------------------------------

    def _ingest_scopes(self) -> None:
        """Load every scope row; link it to a case when case_id is present."""
        for row in self._tables.get("case_scopes", []):
            scope_value = row.get("scope_id")
            if scope_value is None or not str(scope_value).strip():
                self.diagnostics["orphan_records"].append({
                    "table": "case_scopes",
                    "record_id": None,
                    "reason": "Missing scope_id",
                })
                continue

            scope_id = str(scope_value).strip()
            case_value = row.get("case_id")
            case_id = (
                str(case_value).strip()
                if case_value is not None and str(case_value).strip()
                else None
            )

            scope_node = self._ensure_scope(scope_id)
            self._add_entity(
                scope_node,
                "Scope",
                {
                    **row,
                    "scope_id": scope_id,
                    "case_id": case_id,
                    "eligible": bool(row.get("eligible"))
                    if row.get("eligible") is not None else None,
                    "source_id": scope_id,
                },
            )

            if case_id is not None:
                case_node = self._ensure_case(case_id)
                add_edge(
                    self.G, case_node, scope_node, "HAS_SCOPE",
                    source_id=scope_id,
                )

    # -----------------------------------------------------------------
    # Delivery records
    # -----------------------------------------------------------------

    def _ingest_deliveries(self) -> None:
        for row in self._tables.get("delivery_report", []):
            delivery_id = row.get("delivery_id")
            ad_id = row.get("ad_id")
            scope_id = row.get("scope_id")

            if not delivery_id or not ad_id or not scope_id:
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "delivery_report",
                        "record_id": delivery_id,
                        "reason": "Missing delivery_id, ad_id or scope_id",
                    }
                )
                continue

            delivery_id = str(delivery_id)
            ad_id = str(ad_id)
            scope_id = str(scope_id)

            delivery_node = self._ensure_delivery(delivery_id)
            ad_node = self._ensure_ad(ad_id)
            scope_node = self._ensure_scope(scope_id)

            if not self.G.has_node(ad_node):
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "delivery_report",
                        "record_id": delivery_id,
                        "reason": f"Unknown ad_id: {ad_id}",
                    }
                )

            if not self.G.has_node(scope_node):
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "delivery_report",
                        "record_id": delivery_id,
                        "reason": f"Unknown scope_id: {scope_id}",
                    }
                )

            delivery_date = normalize_date(row.get("delivery_date"))

            if row.get("delivery_date") and delivery_date is None:
                self.diagnostics["invalid_dates"].append(
                    {
                        "table": "delivery_report",
                        "record_id": delivery_id,
                        "field": "delivery_date",
                        "value": row.get("delivery_date"),
                    }
                )

            self._add_entity(
                delivery_node,
                "Delivery",
                {
                    **row,
                    "delivery_id": delivery_id,
                    "ad_id": ad_id,
                    "scope_id": scope_id,
                    "delivery_date": delivery_date,
                    "source_id": delivery_id,
                },
            )

            if self.G.has_node(ad_node):
                add_edge(
                    self.G,
                    ad_node,
                    delivery_node,
                    "HAS_DELIVERY",
                    source_id=delivery_id,
                )

            if self.G.has_node(scope_node):
                add_edge(
                    self.G,
                    delivery_node,
                    scope_node,
                    "DELIVERED_IN",
                    source_id=delivery_id,
                )

    # -----------------------------------------------------------------
    # Outcome reports
    # -----------------------------------------------------------------

    def _ingest_outcome_reports(self) -> None:
        for row in self._tables.get("outcome_reports", []):
            report_id = row.get("report_id")
            delivery_id = row.get("delivery_id")

            if not report_id or not delivery_id:
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "outcome_reports",
                        "record_id": report_id,
                        "reason": "Missing report_id or delivery_id",
                    }
                )
                continue

            report_id = str(report_id)
            delivery_id = str(delivery_id)
            delivery_node = self._ensure_delivery(delivery_id)

            if not self.G.has_node(delivery_node):
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "outcome_reports",
                        "record_id": report_id,
                        "reason": f"Unknown delivery_id: {delivery_id}",
                    }
                )
                continue

            reported_on = normalize_date(row.get("reported_on"))
            settles_on = normalize_date(row.get("settles_on"))

            if row.get("reported_on") and reported_on is None:
                self.diagnostics["invalid_dates"].append(
                    {
                        "table": "outcome_reports",
                        "record_id": report_id,
                        "field": "reported_on",
                    }
                )

            report_node = f"outcome_report:{report_id}"

            self._add_entity(
                report_node,
                "OutcomeReport",
                {
                    **row,
                    "report_id": report_id,
                    "delivery_id": delivery_id,
                    "reported_on": reported_on,
                    "settles_on": settles_on,
                    "source_id": report_id,
                },
            )

            add_edge(
                self.G,
                delivery_node,
                report_node,
                "HAS_OUTCOME_REPORT",
                source_id=report_id,
            )

    # -----------------------------------------------------------------
    # Secondary reports
    # -----------------------------------------------------------------

    def _ingest_secondary_reports(self) -> None:
        for row in self._tables.get("secondary_reports", []):
            report_id = row.get("report_id")
            delivery_id = row.get("delivery_id")

            if not report_id or not delivery_id:
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "secondary_reports",
                        "record_id": report_id,
                        "reason": "Missing report_id or delivery_id",
                    }
                )
                continue

            report_id = str(report_id)
            delivery_id = str(delivery_id)
            delivery_node = self._ensure_delivery(delivery_id)

            if not self.G.has_node(delivery_node):
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "secondary_reports",
                        "record_id": report_id,
                        "reason": f"Unknown delivery_id: {delivery_id}",
                    }
                )
                continue

            numerator = row.get("numerator")
            denominator = row.get("denominator")

            rate = None
            if (
                numerator is not None
                and denominator is not None
                and float(denominator) > 0
            ):
                rate = float(numerator) / float(denominator)

            reported_on = normalize_date(row.get("reported_on"))
            settles_on = normalize_date(row.get("settles_on"))

            report_node = f"secondary_report:{report_id}"

            self._add_entity(
                report_node,
                "SecondaryReport",
                {
                    **row,
                    "report_id": report_id,
                    "delivery_id": delivery_id,
                    "reported_on": reported_on,
                    "settles_on": settles_on,
                    "calculated_rate": rate,
                    "source_id": report_id,
                },
            )

            add_edge(
                self.G,
                delivery_node,
                report_node,
                "HAS_SECONDARY_REPORT",
                source_id=report_id,
            )

    # -----------------------------------------------------------------
    # Ad-specific limits
    # -----------------------------------------------------------------

    def _ingest_ad_limits(self) -> None:
        for row in self._tables.get("ad_limits", []):
            limit_id = row.get("limit_id")
            ad_id = row.get("ad_id")
            scope_id = row.get("scope_id")

            if not limit_id or not ad_id or not scope_id:
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "ad_limits",
                        "record_id": limit_id,
                        "reason": "Missing limit_id, ad_id or scope_id",
                    }
                )
                continue

            limit_id = str(limit_id)
            ad_id = str(ad_id)
            scope_id = str(scope_id)

            ad_node = self._ensure_ad(ad_id)
            scope_node = self._ensure_scope(scope_id)

            limit_node = f"ad_limit:{limit_id}"

            self._add_entity(
                limit_node,
                "AdLimit",
                {
                    **row,
                    "limit_id": limit_id,
                    "ad_id": ad_id,
                    "scope_id": scope_id,
                    "effective_on": normalize_date(row.get("effective_on")),
                    "reported_on": normalize_date(row.get("reported_on")),
                    "source_id": limit_id,
                },
            )

            if self.G.has_node(ad_node):
                add_edge(
                    self.G,
                    limit_node,
                    ad_node,
                    "LIMITS_AD",
                    source_id=limit_id,
                )

            if self.G.has_node(scope_node):
                add_edge(
                    self.G,
                    limit_node,
                    scope_node,
                    "LIMITS_SCOPE",
                    source_id=limit_id,
                )

    # -----------------------------------------------------------------
    # A/B comparisons
    # -----------------------------------------------------------------

    def _ingest_ab_tests(self) -> None:
        """
        Reuse unique comparison/arm nodes, while preserving every source row
        as an ABTestAssignment node. A single arm may use multiple deliveries.
        """
        for row_index, row in enumerate(self._tables.get("ab_tests", []), start=1):
            comparison_value = row.get("comparison_id")
            arm_value = row.get("arm_id")
            delivery_value = row.get("delivery_id")

            if any(v is None or not str(v).strip()
                   for v in (comparison_value, arm_value, delivery_value)):
                self.diagnostics["orphan_records"].append({
                    "table": "ab_tests",
                    "record_id": f"row:{row_index}",
                    "reason": "Missing comparison_id, arm_id or delivery_id",
                })
                continue

            comparison_id = str(comparison_value).strip()
            arm_id = str(arm_value).strip()
            delivery_id = str(delivery_value).strip()
            delivery_node = self._ensure_delivery(delivery_id)

            if not self.G.has_node(delivery_node):
                self.diagnostics["orphan_records"].append({
                    "table": "ab_tests",
                    "record_id": f"{comparison_id}:{arm_id}:row:{row_index}",
                    "reason": f"Unknown delivery_id: {delivery_id}",
                })
                continue

            comparison_node = f"comparison:{comparison_id}"
            arm_node = f"ab_arm:{comparison_id}:{arm_id}"

            # These are intentional upserts, not duplicate source entities.
            if not self.G.has_node(comparison_node):
                self._add_entity(comparison_node, "ABComparison", {
                    "comparison_id": comparison_id,
                    "source_id": comparison_id,
                })

            if not self.G.has_node(arm_node):
                self._add_entity(arm_node, "ABTestArm", {
                    "comparison_id": comparison_id,
                    "arm_id": arm_id,
                    "source_id": f"{comparison_id}:{arm_id}",
                    "delivery_ids": [],
                })

            arm_attrs = self.G.nodes[arm_node]
            delivery_ids = list(arm_attrs.get("delivery_ids", []))
            if delivery_id not in delivery_ids:
                delivery_ids.append(delivery_id)
            arm_attrs["delivery_ids"] = delivery_ids

            # Preserve the old single-delivery attribute only when unambiguous.
            if len(delivery_ids) == 1:
                arm_attrs["delivery_id"] = delivery_ids[0]
            else:
                arm_attrs.pop("delivery_id", None)

            assignment_node = (
                f"ab_assignment:{comparison_id}:{arm_id}:row_{row_index}"
            )
            self._add_entity(
                assignment_node,
                "ABTestAssignment",
                {
                    **row,
                    "comparison_id": comparison_id,
                    "arm_id": arm_id,
                    "delivery_id": delivery_id,
                    "reported_on": normalize_date(row.get("reported_on")),
                    "source_id": f"ab_tests_row_{row_index}",
                    "source_row_index": row_index,
                },
            )

            has_arm_key = f"HAS_ARM:{comparison_id}:{arm_id}"
            if not self.G.has_edge(comparison_node, arm_node, key=has_arm_key):
                add_edge(
                    self.G, comparison_node, arm_node, "HAS_ARM",
                    source_id=f"{comparison_id}:{arm_id}",
                )

            # Keep direct arm->delivery edges for existing graph consumers.
            add_edge(
                self.G, arm_node, delivery_node, "ARM_USES_DELIVERY",
                source_id=f"{comparison_id}:{arm_id}:row:{row_index}",
            )
            add_edge(
                self.G, arm_node, assignment_node, "HAS_ASSIGNMENT",
                source_id=f"ab_tests_row_{row_index}",
            )
            add_edge(
                self.G, assignment_node, delivery_node,
                "ASSIGNMENT_USES_DELIVERY",
                source_id=f"ab_tests_row_{row_index}",
            )

    # -----------------------------------------------------------------
    # Video segment metrics
    # -----------------------------------------------------------------

    def _ingest_video_metrics(self) -> None:
        for row in self._tables.get("video_segment_metrics", []):
            report_id = row.get("segment_report_id")
            delivery_id = row.get("delivery_id")

            if not report_id or not delivery_id:
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "video_segment_metrics",
                        "record_id": report_id,
                        "reason": "Missing segment_report_id or delivery_id",
                    }
                )
                continue

            report_id = str(report_id)
            delivery_id = str(delivery_id)
            delivery_node = self._ensure_delivery(delivery_id)

            if not self.G.has_node(delivery_node):
                self.diagnostics["orphan_records"].append(
                    {
                        "table": "video_segment_metrics",
                        "record_id": report_id,
                        "reason": f"Unknown delivery_id: {delivery_id}",
                    }
                )
                continue

            report_node = f"video_segment:{report_id}"

            self._add_entity(
                report_node,
                "VideoSegmentReport",
                {
                    **row,
                    "segment_report_id": report_id,
                    "delivery_id": delivery_id,
                    "reported_on": normalize_date(row.get("reported_on")),
                    "source_id": report_id,
                },
            )

            add_edge(
                self.G,
                delivery_node,
                report_node,
                "HAS_VIDEO_SEGMENT",
                source_id=report_id,
            )

    # -----------------------------------------------------------------
    # Build
    # -----------------------------------------------------------------

    def _build_graph(self) -> None:
        self._load_all_tables()

        self._ingest_campaign_briefs()
        self._ingest_ads()
        self._ingest_scopes()
        self._ingest_deliveries()
        self._ingest_outcome_reports()
        self._ingest_secondary_reports()
        self._ingest_ad_limits()
        self._ingest_ab_tests()
        self._ingest_video_metrics()

        # Attach the existing brand brief node to each matching campaign.
        briefs_dir = self.dataset_dir / "campaign_briefs"
        brief_nodes = {}
        if briefs_dir.exists():
            for path in sorted(briefs_dir.glob("*.md")):
                brief_nodes[normalize_brand_filename(path.stem)] = f"brief:{path.stem}"

        for campaign_node, campaign_data in list(self.G.nodes(data=True)):
            if campaign_data.get("type") != "Campaign":
                continue

            ad_nodes = [
                target
                for _, target, edge_data in self.G.out_edges(campaign_node, data=True)
                if edge_data.get("relation") == "HAS_AD"
            ]

            matching_briefs = set()
            for ad_node in ad_nodes:
                brand = self.G.nodes[ad_node].get("brand")
                if brand:
                    brief_node = brief_nodes.get(normalize_brand_filename(brand))
                    if brief_node and self.G.has_node(brief_node):
                        matching_briefs.add(brief_node)

            for brief_node in sorted(matching_briefs):
                add_edge(
                    self.G, campaign_node, brief_node, "HAS_BRIEF",
                    source_id=self.G.nodes[brief_node].get("source_id"),
                )

        self.G.graph["dataset_dir"] = str(self.dataset_dir)
        self.G.graph["diagnostics"] = self.diagnostics

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def get_full_graph(self) -> nx.MultiDiGraph:
        """Return the master graph."""
        return self.G

    def get_diagnostics(self) -> dict[str, list[dict[str, Any]]]:
        """Return data-quality and referential-integrity diagnostics."""
        return self.diagnostics

    def summary(self) -> dict[str, Any]:
        """Return node counts by entity type and graph diagnostics."""
        counts: dict[str, int] = {}

        for _, attrs in self.G.nodes(data=True):
            node_type = attrs.get("type", "Unknown")
            counts[node_type] = counts.get(node_type, 0) + 1

        return {
            "nodes": self.G.number_of_nodes(),
            "edges": self.G.number_of_edges(),
            "node_types": counts,
            "diagnostics": {
                key: len(value)
                for key, value in self.diagnostics.items()
            },
        }
    def normalize_brand_filename(value: str) -> str:
        value = unicodedata.normalize("NFKD", str(value))
        value = value.encode("ascii", "ignore").decode("ascii")
        value = value.lower().replace("&", " and ")
        value = re.sub(r"[^a-z0-9]+", "-", value)
        return value.strip("-").replace(" and ", "-")

if __name__ == "__main__":
    builder = GraphBuilder()
    print(json.dumps(builder.summary(), indent=2))
