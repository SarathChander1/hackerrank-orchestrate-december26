
from collections import Counter

from graph_builder import GraphBuilder

builder = GraphBuilder()
G = builder.get_full_graph()
diagnostics = builder.get_diagnostics()

print("\n========== ORPHAN RECORDS ==========")

orphans = diagnostics["orphan_records"]

print("Total:", len(orphans))

orphan_groups = Counter(
    (item.get("table"), item.get("reason"))
    for item in orphans
)

for (table, reason), count in orphan_groups.items():
    print(f"\n{table}: {count}")
    print("Reason:", reason)

for item in orphans[:20]:
    print(item)


print("\n========== DUPLICATE IDS ==========")

duplicates = diagnostics["duplicate_ids"]

print("Total:", len(duplicates))

duplicate_groups = Counter(
    item.get("node_type")
    for item in duplicates
)

for node_type, count in duplicate_groups.items():
    print(node_type, ":", count)

for item in duplicates[:20]:
    print(item)


print("\n========== CAMPAIGN BRIEF LINKAGE ==========")

for node, attrs in G.nodes(data=True):
    if attrs.get("type") == "Campaign":
        briefs = [
            G.nodes[target].get("filename")
            for _, target, edge in G.out_edges(node, data=True)
            if edge.get("relation") == "HAS_BRIEF"
        ]

        print(
            attrs.get("campaign_id"),
            "->",
            briefs if briefs else "NO BRIEF LINKED",
        )


print("\n========== CASE GRAPH CHECK ==========")

case_nodes = [
    (node, attrs)
    for node, attrs in G.nodes(data=True)
    if attrs.get("type") == "Case"
]

for node, attrs in case_nodes[:3]:
    print(node, attrs)
