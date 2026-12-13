from graph_builder import GraphBuilder
from graph_query import SubgraphExtractor

builder = GraphBuilder()
master_graph = builder.get_full_graph()

case_graph = SubgraphExtractor.extract(
    master_graph,
    case_id="case_36",
    as_of_date="2026-12-16",
)

print("Master graph:", builder.summary())
print("Case graph:", case_graph.graph.get("counts"))

for node_id, attrs in case_graph.nodes(data=True):
    if attrs.get("type") == "Delivery":
        print(
            attrs.get("delivery_id"),
            attrs.get("ad_id"),
            attrs.get("scope_id"),
            attrs.get("delivery_date"),
        )