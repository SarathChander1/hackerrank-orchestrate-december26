import networkx as nx
from graph_builder import GraphBuilder
from graph_query import SubgraphExtractor


def verify():
    builder = GraphBuilder()
    G = builder.get_full_graph()

    assert G.number_of_nodes() > 0, "Graph has no nodes"
    assert G.number_of_edges() > 0, "Graph has no edges"

    type_counts = {}
    for _, data in G.nodes(data=True):
        t = data.get("type", "UNKNOWN")
        type_counts[t] = type_counts.get(t, 0) + 1

    rel_counts = {}
    for _, _, data in G.edges(data=True):
        r = data.get("relation", "UNKNOWN")
        rel_counts[r] = rel_counts.get(r, 0) + 1

    print("Nodes by type:", type_counts)
    print("Edges by relation:", rel_counts)
    print("Has directed cycles:", not nx.is_directed_acyclic_graph(G))

    # Pick first campaign if present and test as_of filtering
    campaign_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "Campaign"]
    if campaign_nodes:
        cid = G.nodes[campaign_nodes[0]].get("campaign_id", campaign_nodes[0].replace("C_", "", 1))
        cutoff = "2026-06-01"
        subG = SubgraphExtractor.extract(G, cid, cutoff)
        print(f"Subgraph for campaign '{cid}' as_of '{cutoff}': {subG.number_of_nodes()} nodes, {subG.number_of_edges()} edges")
        for _, _, edata in subG.edges(data=True):
            if edata.get("date"):
                assert edata["date"] <= cutoff, f"Leaked future edge date: {edata['date']}"


if __name__ == "__main__":
    verify()