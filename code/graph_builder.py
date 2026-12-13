import json
import os
import sqlite3
import networkx as nx
import pandas as pd
from config import DATASET_DIR


def _pick_col(df: pd.DataFrame, candidates: list[str], default=None):
    for col in candidates:
        if col in df.columns:
            return col
    return default


def _normalize_date(val) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    ts = pd.to_datetime(val, errors="coerce")
    if pd.isna(ts):
        return str(val).strip()
    return ts.strftime("%Y-%m-%d")


def _normalize_rate(val, metric_name: str = "") -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    num = float(val)
    if "rate" in metric_name.lower() or "ctr" in metric_name.lower() or "cvr" in metric_name.lower():
        if num > 1.0:
            return num / 100.0
    return num


class GraphBuilder:
    def __init__(self, dataset_dir: str = DATASET_DIR):
        self.dataset_dir = dataset_dir
        self.G = nx.MultiDiGraph()
        self._edge_counter = 0
        self._build_graph()

    def _next_edge_id(self, prefix: str = "e") -> str:
        self._edge_counter += 1
        return f"{prefix}_{self._edge_counter}"

    def _read_table(self, db_filename: str, table_name: str) -> pd.DataFrame:
        db_path = os.path.join(self.dataset_dir, db_filename)
        if not os.path.exists(db_path):
            return pd.DataFrame()
        conn = sqlite3.connect(db_path)
        try:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                conn,
                params=(table_name,),
            )
            if tables.empty:
                return pd.DataFrame()
            return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        finally:
            conn.close()

    def _ensure_campaign_node(self, campaign_id: str, attrs: dict | None = None) -> str:
        node_id = f"C_{campaign_id}"
        if not self.G.has_node(node_id):
            self.G.add_node(node_id, type="Campaign", campaign_id=str(campaign_id))
        if attrs:
            self.G.nodes[node_id].update({k: v for k, v in attrs.items() if v is not None})
        return node_id

    def _ensure_scope_node(self, scope_id: str, attrs: dict | None = None) -> str:
        node_id = f"S_{scope_id}"
        if not self.G.has_node(node_id):
            self.G.add_node(node_id, type="Scope", scope_id=str(scope_id))
        if attrs:
            self.G.nodes[node_id].update({k: v for k, v in attrs.items() if v is not None})
        return node_id

    def _ensure_media_node(self, media_id: str, attrs: dict | None = None) -> str:
        node_id = f"MD_{media_id}"
        if not self.G.has_node(node_id):
            self.G.add_node(node_id, type="Media", media_id=str(media_id))
        if attrs:
            self.G.nodes[node_id].update({k: v for k, v in attrs.items() if v is not None})
        return node_id

    def _build_graph(self):
        # 1. Load Campaign Briefs (JSON files)
        briefs_dir = os.path.join(self.dataset_dir, "campaign_briefs")
        if os.path.isdir(briefs_dir):
            for filename in sorted(os.listdir(briefs_dir)):
                if filename.endswith(".json"):
                    path = os.path.join(briefs_dir, filename)
                    with open(path, "r", encoding="utf-8") as f:
                        brief = json.load(f)
                    cid = brief.get("campaign_id") or os.path.splitext(filename)[0]
                    self._ensure_campaign_node(cid, attrs=brief)

        # 2. Load Ads & link Campaign -> Ad, Ad -> Media, Ad -> Scope
        ads_df = self._read_table("ads.sqlite", "ads")
        if ads_df.empty:
            ads_df = self._read_table("marketing.sqlite", "ads")

        if not ads_df.empty:
            ad_col = _pick_col(ads_df, ["ad_id", "id"])
            camp_col = _pick_col(ads_df, ["campaign_id"])
            media_col = _pick_col(ads_df, ["media_id", "creative_id"])
            scope_col = _pick_col(ads_df, ["scope_id", "market_scope_id"])

            for _, row in ads_df.iterrows():
                if not ad_col or pd.isna(row[ad_col]):
                    continue
                ad_id = str(row[ad_col])
                ad_node = f"A_{ad_id}"
                row_dict = {k: (None if pd.isna(v) else v) for k, v in row.items()}
                row_dict.update({"type": "Ad", "ad_id": ad_id})
                self.G.add_node(ad_node, **row_dict)

                if camp_col and pd.notna(row[camp_col]):
                    c_node = self._ensure_campaign_node(str(row[camp_col]))
                    eid = self._next_edge_id("bel")
                    self.G.add_edge(c_node, ad_node, key=eid, edge_id=eid, relation="BELONGS_TO")

                if media_col and pd.notna(row[media_col]):
                    m_node = self._ensure_media_node(str(row[media_col]))
                    eid = self._next_edge_id("med")
                    self.G.add_edge(ad_node, m_node, key=eid, edge_id=eid, relation="HAS_MEDIA")

                if scope_col and pd.notna(row[scope_col]):
                    s_node = self._ensure_scope_node(str(row[scope_col]))
                    eid = self._next_edge_id("run")
                    self.G.add_edge(ad_node, s_node, key=eid, edge_id=eid, relation="RUNS_IN")

        # 3. Load Scopes / Caps if available
        scopes_df = self._read_table("scopes.sqlite", "scopes")
        if scopes_df.empty:
            scopes_df = self._read_table("marketing.sqlite", "scopes")
        if not scopes_df.empty:
            s_col = _pick_col(scopes_df, ["scope_id", "id"])
            if s_col:
                for _, row in scopes_df.iterrows():
                    if pd.notna(row[s_col]):
                        s_dict = {k: (None if pd.isna(v) else v) for k, v in row.items()}
                        self._ensure_scope_node(str(row[s_col]), attrs=s_dict)

        # 4. Load Outcome & Secondary Metrics
        self._ingest_metrics("outcome_reports.sqlite", "outcome_reports", default_source="outcome_reports")
        self._ingest_metrics("secondary_reports.sqlite", "secondary_reports", default_source="secondary_reports")
        self._ingest_metrics("marketing.sqlite", "outcome_reports", default_source="outcome_reports")
        self._ingest_metrics("marketing.sqlite", "secondary_reports", default_source="secondary_reports")

        # 5. Load A/B Tests if present
        self._ingest_ab_tests()

    def _ingest_metrics(self, db_filename: str, table_name: str, default_source: str):
        df = self._read_table(db_filename, table_name)
        if df.empty:
            return

        ad_col = _pick_col(df, ["ad_id"])
        if not ad_col:
            return
        scope_col = _pick_col(df, ["scope_id"])
        metric_col = _pick_col(df, ["metric", "metric_name"])
        val_col = _pick_col(df, ["value", "metric_value"])
        date_col = _pick_col(df, ["reporting_date", "date", "as_of_date"])
        imp_col = _pick_col(df, ["impressions", "clicks", "conversions"])

        for _, row in df.iterrows():
            if pd.isna(row[ad_col]):
                continue
            ad_id = str(row[ad_col])
            ad_node = f"A_{ad_id}"
            if not self.G.has_node(ad_node):
                self.G.add_node(ad_node, type="Ad", ad_id=ad_id)

            scope_id = str(row[scope_col]) if scope_col and pd.notna(row[scope_col]) else "GLOBAL"
            if scope_id != "GLOBAL":
                s_node = self._ensure_scope_node(scope_id)
                if not any(
                    d.get("relation") == "RUNS_IN"
                    for _, _, d in self.G.out_edges(ad_node, data=True)
                    if _ == s_node
                ):
                    run_eid = self._next_edge_id("run")
                    self.G.add_edge(ad_node, s_node, key=run_eid, edge_id=run_eid, relation="RUNS_IN")

            m_date = _normalize_date(row[date_col]) if date_col else None
            sample_size = (
                float(row[imp_col])
                if imp_col and pd.notna(row[imp_col]) and float(row[imp_col]) > 0
                else 100.0
            )

            # Long format (metric + value columns) vs. wide format (columns directly named)
            if metric_col and val_col and pd.notna(row[metric_col]) and pd.notna(row[val_col]):
                pairs = [(str(row[metric_col]), row[val_col])]
            else:
                skip_cols = {ad_col, scope_col, date_col, imp_col} - {None}
                pairs = [
                    (col, row[col])
                    for col in df.columns
                    if col not in skip_cols and pd.notna(row[col]) and isinstance(row[col], (int, float))
                ]

            for m_name, raw_val in pairs:
                norm_val = _normalize_rate(raw_val, m_name)
                if norm_val is None:
                    continue
                m_node = f"M_{ad_id}_{scope_id}_{m_name}"
                if not self.G.has_node(m_node):
                    self.G.add_node(
                        m_node,
                        type="Metric",
                        ad_id=ad_id,
                        scope_id=scope_id,
                        metric_name=m_name,
                    )
                eid = self._next_edge_id("met")
                self.G.add_edge(
                    ad_node,
                    m_node,
                    key=eid,
                    edge_id=eid,
                    relation="MEASURED_BY",
                    metric_name=m_name,
                    scope_id=scope_id,
                    value=float(norm_val),
                    sample_size=sample_size,
                    date=m_date,
                    source=default_source,
                )

    def _ingest_ab_tests(self):
        df = self._read_table("ab_tests.sqlite", "ab_tests")
        if df.empty:
            df = self._read_table("marketing.sqlite", "ab_tests")
        if df.empty:
            return

        a_col = _pick_col(df, ["ad_a_id", "control_ad_id", "ad_1"])
        b_col = _pick_col(df, ["ad_b_id", "variant_ad_id", "ad_2"])
        win_col = _pick_col(df, ["winner_ad_id", "winner"])
        p_col = _pick_col(df, ["p_value", "pvalue"])
        date_col = _pick_col(df, ["end_date", "reporting_date", "date"])

        if not a_col or not b_col:
            return

        for _, row in df.iterrows():
            if pd.isna(row[a_col]) or pd.isna(row[b_col]):
                continue
            u = f"A_{row[a_col]}"
            v = f"A_{row[b_col]}"
            if not (self.G.has_node(u) and self.G.has_node(v)):
                continue
            eid = self._next_edge_id("ab")
            self.G.add_edge(
                u,
                v,
                key=eid,
                edge_id=eid,
                relation="A/B_TESTED_WITH",
                winner=str(row[win_col]) if win_col and pd.notna(row[win_col]) else None,
                p_value=float(row[p_col]) if p_col and pd.notna(row[p_col]) else None,
                date=_normalize_date(row[date_col]) if date_col else None,
            )

    def get_full_graph(self) -> nx.MultiDiGraph:
        return self.G