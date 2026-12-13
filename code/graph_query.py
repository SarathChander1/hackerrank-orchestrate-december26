import networkx as nx
from graph_builder import _normalize_date


class SubgraphExtractor:
    @staticmethod
    def extract(G: nx.MultiDiGraph, campaign_id: str, as_of_date: str) -> nx.MultiDiGraph:
        cutoff = _normalize_date(as_of_date)
        campaign_node = f"C_{campaign_id}"
        subG = nx.MultiDiGraph()

        if not G.has_node(campaign_node):
            return subG

        subG.add_node(campaign_node, **G.nodes[campaign_node])

        # 1. Collect Ads belonging to the campaign
        campaign_ads = set()
        for _, target, edata in G.out_edges(campaign_node, data=True):
            if edata.get("relation") == "BELONGS_TO" and G.has_node(target):
                edate = _normalize_date(edata.get("date"))
                if cutoff is None or edate is None or edate <= cutoff:
                    campaign_ads.add(target)
                    subG.add_node(target, **G.nodes[target])
                    subG.add_edge(campaign_node, target, key=edata.get("edge_id"), **edata)

        # 2. Collect valid Metric, Scope, and Media nodes & point-in-time edges
        for ad_node in campaign_ads:
            for _, nbr, edata in G.out_edges(ad_node, data=True):
                edate = _normalize_date(edata.get("date"))
                if cutoff is not None and edate is not None and edate > cutoff:
                    continue

                rel = edata.get("relation")
                if rel in ("MEASURED_BY", "RUNS_IN", "HAS_MEDIA") and G.has_node(nbr):
                    if not subG.has_node(nbr):
                        subG.add_node(nbr, **G.nodes[nbr])
                    subG.add_edge(ad_node, nbr, key=edata.get("edge_id"), **edata)

            # Include A/B test edges involving this ad up to as_of_date
            for u, v, edata in G.edges(ad_node, data=True):
                if edata.get("relation") == "A/B_TESTED_WITH":
                    edate = _normalize_date(edata.get("date"))
                    if cutoff is not None and edate is not None and edate > cutoff:
                        continue
                    if u in campaign_ads and v in campaign_ads:
                        if not subG.has_edge(u, v, key=edata.get("edge_id")):
                            subG.add_edge(u, v, key=edata.get("edge_id"), **edata)

        return subG