
from __future__ import annotations

from datetime import date
from typing import Any

import networkx as nx

from graph_builder import normalize_date


class SubgraphExtractor:
    """
    Extracts a point-in-time evidence graph for one marketing request.

    The master graph is never modified.

    Extraction is case-first:
        Case -> Scopes -> Deliveries -> Reports

    Ads and campaigns are reached through deliveries, so the graph
    naturally includes client and peer ads that ran in the case scopes.
    """

    REPORT_TYPES = {
        "OutcomeReport",
        "SecondaryReport",
        "VideoSegmentReport",
    }

    REPORT_RELATIONS = {
        "HAS_OUTCOME_REPORT",
        "HAS_SECONDARY_REPORT",
        "HAS_VIDEO_SEGMENT",
    }

    @staticmethod
    def _before_or_on(
        event_date: str | None,
        cutoff: str,
    ) -> bool:
        """
        True when an event date is known and not later than cutoff.

        Unknown dates are not considered valid for time-sensitive
        evidence. This avoids accidentally admitting undated records.
        """
        normalized = normalize_date(event_date)
        return normalized is not None and normalized <= cutoff

    @staticmethod
    def _copy_node(
        source: nx.MultiDiGraph,
        target: nx.MultiDiGraph,
        node_id: str,
        **extra_attrs: Any,
    ) -> None:
        attrs = dict(source.nodes[node_id])
        attrs.update(extra_attrs)
        target.add_node(node_id, **attrs)

    @staticmethod
    def _copy_edge(
        source: nx.MultiDiGraph,
        target: nx.MultiDiGraph,
        u: str,
        v: str,
        key: str,
        attrs: dict[str, Any],
    ) -> None:
        if not target.has_node(u) or not target.has_node(v):
            return

        if not target.has_edge(u, v, key):
            target.add_edge(u, v, key=key, **dict(attrs))

    @staticmethod
    def _copy_all_edges_between(
        source: nx.MultiDiGraph,
        target: nx.MultiDiGraph,
        u: str,
        v: str,
    ) -> None:
        if not source.has_node(u) or not source.has_node(v):
            return

        for key, attrs in source.get_edge_data(u, v, default={}).items():
            SubgraphExtractor._copy_edge(
                source,
                target,
                u,
                v,
                key,
                attrs,
            )

    @staticmethod
    def _add_node_and_edges(
        G: nx.MultiDiGraph,
        subG: nx.MultiDiGraph,
        node_id: str,
    ) -> None:
        if not G.has_node(node_id):
            return

        SubgraphExtractor._copy_node(G, subG, node_id)

        # Preserve relationships to nodes already in the extracted
        # graph. This keeps the graph coherent without importing
        # unrelated records from other cases.
        for predecessor in G.predecessors(node_id):
            if subG.has_node(predecessor):
                SubgraphExtractor._copy_all_edges_between(
                    G, subG, predecessor, node_id
                )

        for successor in G.successors(node_id):
            if subG.has_node(successor):
                SubgraphExtractor._copy_all_edges_between(
                    G, subG, node_id, successor
                )

    @staticmethod
    def extract(
        G: nx.MultiDiGraph,
        case_id: str,
        as_of_date: str,
    ) -> nx.MultiDiGraph:
        """
        Extract all usable evidence for a case as of a decision date.

        Parameters
        ----------
        G:
            Master evidence graph from GraphBuilder.
        case_id:
            Case identifier from marketing_requests.csv.
        as_of_date:
            Decision cutoff in YYYY-MM-DD format.

        Returns
        -------
        nx.MultiDiGraph:
            Case-specific, point-in-time evidence graph.
        """
        cutoff = normalize_date(as_of_date)

        if cutoff is None:
            raise ValueError(
                f"Invalid as_of_date: {as_of_date!r}. "
                "Expected YYYY-MM-DD."
            )

        case_id = str(case_id)
        case_node = f"case:{case_id}"

        subG = nx.MultiDiGraph()
        subG.graph.update(dict(G.graph))
        subG.graph.update(
            {
                "case_id": case_id,
                "as_of_date": cutoff,
                "extraction_errors": [],
            }
        )

        if not G.has_node(case_node):
            subG.graph["extraction_errors"].append(
                f"Case node not found: {case_id}"
            )
            return subG

        # -------------------------------------------------------------
        # 1. Add case node and case-specific scopes
        # -------------------------------------------------------------

        SubgraphExtractor._copy_node(G, subG, case_node)

        scope_nodes: set[str] = set()

        for _, scope_node, key, attrs in G.out_edges(
            case_node,
            keys=True,
            data=True,
        ):
            if attrs.get("relation") != "HAS_SCOPE":
                continue

            if not G.has_node(scope_node):
                continue

            scope_data = G.nodes[scope_node]

            # Scope records are case-specific. Do not allow a scope
            # belonging to another case to enter this graph.
            if str(scope_data.get("case_id")) != case_id:
                continue

            scope_nodes.add(scope_node)

            SubgraphExtractor._copy_node(G, subG, scope_node)
            SubgraphExtractor._copy_edge(
                G,
                subG,
                case_node,
                scope_node,
                key,
                attrs,
            )

        if not scope_nodes:
            subG.graph["extraction_errors"].append(
                f"No scopes found for case {case_id}"
            )
            return subG

        # -------------------------------------------------------------
        # 2. Find deliveries belonging to those scopes
        # -------------------------------------------------------------

        delivery_nodes: set[str] = set()

        for scope_node in scope_nodes:
            for delivery_node, _, key, attrs in G.in_edges(
                scope_node,
                keys=True,
                data=True,
            ):
                if attrs.get("relation") != "DELIVERED_IN":
                    continue

                if not G.has_node(delivery_node):
                    continue

                delivery_data = G.nodes[delivery_node]

                delivery_date = normalize_date(
                    delivery_data.get("delivery_date")
                )

                # A delivery without a usable date cannot be safely
                # included in a point-in-time performance analysis.
                if not SubgraphExtractor._before_or_on(
                    delivery_date,
                    cutoff,
                ):
                    continue

                delivery_nodes.add(delivery_node)

                SubgraphExtractor._copy_node(
                    G,
                    subG,
                    delivery_node,
                )

                SubgraphExtractor._copy_edge(
                    G,
                    subG,
                    delivery_node,
                    scope_node,
                    key,
                    attrs,
                )

        # -------------------------------------------------------------
        # 3. Add ads and campaign records for selected deliveries
        # -------------------------------------------------------------

        ad_nodes: set[str] = set()
        campaign_nodes: set[str] = set()

        for delivery_node in delivery_nodes:
            for ad_node, _, key, attrs in G.in_edges(
                delivery_node,
                keys=True,
                data=True,
            ):
                if attrs.get("relation") != "HAS_DELIVERY":
                    continue

                if not G.has_node(ad_node):
                    continue

                ad_nodes.add(ad_node)

                SubgraphExtractor._copy_node(G, subG, ad_node)
                SubgraphExtractor._copy_edge(
                    G,
                    subG,
                    ad_node,
                    delivery_node,
                    key,
                    attrs,
                )

                # Campaign relationship.
                for campaign_node, _, c_key, c_attrs in G.in_edges(
                    ad_node,
                    keys=True,
                    data=True,
                ):
                    if c_attrs.get("relation") != "HAS_AD":
                        continue

                    if not G.has_node(campaign_node):
                        continue

                    campaign_nodes.add(campaign_node)

                    SubgraphExtractor._copy_node(
                        G,
                        subG,
                        campaign_node,
                    )
                    SubgraphExtractor._copy_edge(
                        G,
                        subG,
                        campaign_node,
                        ad_node,
                        c_key,
                        c_attrs,
                    )

                    # Include campaign brief if connected.
                    for _, brief_node, b_key, b_attrs in G.out_edges(
                        campaign_node,
                        keys=True,
                        data=True,
                    ):
                        if b_attrs.get("relation") != "HAS_BRIEF":
                            continue

                        if G.has_node(brief_node):
                            SubgraphExtractor._copy_node(
                                G,
                                subG,
                                brief_node,
                            )
                            SubgraphExtractor._copy_edge(
                                G,
                                subG,
                                campaign_node,
                                brief_node,
                                b_key,
                                b_attrs,
                            )

        # -------------------------------------------------------------
        # 4. Add reports available by cutoff
        # -------------------------------------------------------------

        report_nodes: set[str] = set()

        for delivery_node in delivery_nodes:
            for _, report_node, key, attrs in G.out_edges(
                delivery_node,
                keys=True,
                data=True,
            ):
                if attrs.get("relation") not in SubgraphExtractor.REPORT_RELATIONS:
                    continue

                if not G.has_node(report_node):
                    continue

                report_data = G.nodes[report_node]
                reported_on = normalize_date(
                    report_data.get("reported_on")
                )

                # The record must have been published by the decision
                # date. Missing publication dates are excluded.
                if not SubgraphExtractor._before_or_on(
                    reported_on,
                    cutoff,
                ):
                    continue

                settles_on = normalize_date(
                    report_data.get("settles_on")
                )

                is_settled = (
                    settles_on is None or settles_on <= cutoff
                )

                # A missing settles_on means the source does not
                # specify a later settlement date. It is not assumed
                # to be pending merely because it is missing.
                status = "confirmed" if is_settled else "pending"

                self_attrs = {
                    "availability_status": status,
                    "is_settled_as_of": is_settled,
                    "as_of_date": cutoff,
                }

                SubgraphExtractor._copy_node(
                    G,
                    subG,
                    report_node,
                    **self_attrs,
                )

                SubgraphExtractor._copy_edge(
                    G,
                    subG,
                    delivery_node,
                    report_node,
                    key,
                    attrs,
                )

                report_nodes.add(report_node)

        # -------------------------------------------------------------
        # 5. Add active ad limits for the case's ad/scope combinations
        # -------------------------------------------------------------

        for limit_node, limit_data in G.nodes(data=True):
            if limit_data.get("type") != "AdLimit":
                continue

            reported_on = normalize_date(limit_data.get("reported_on"))
            effective_on = normalize_date(limit_data.get("effective_on"))

            # Both publication and effective dates matter.
            if not SubgraphExtractor._before_or_on(
                reported_on,
                cutoff,
            ):
                continue

            if not SubgraphExtractor._before_or_on(
                effective_on,
                cutoff,
            ):
                continue

            ad_id = str(limit_data.get("ad_id"))
            scope_id = str(limit_data.get("scope_id"))

            ad_node = f"ad:{ad_id}"
            scope_node = f"scope:{scope_id}"

            # The limit must apply to an ad and a scope already in this
            # case's evidence graph.
            if ad_node not in ad_nodes or scope_node not in scope_nodes:
                continue

            SubgraphExtractor._copy_node(G, subG, limit_node)

            for _, target, key, attrs in G.out_edges(
                limit_node,
                keys=True,
                data=True,
            ):
                if target in {ad_node, scope_node}:
                    SubgraphExtractor._copy_node(G, subG, target)
                    SubgraphExtractor._copy_edge(
                        G,
                        subG,
                        limit_node,
                        target,
                        key,
                        attrs,
                    )

        # -------------------------------------------------------------
        # 6. Add A/B comparisons, arms, and source-level assignments
        # -------------------------------------------------------------
        #
        # The current graph builder models A/B evidence as:
        #
        #   ABComparison -> ABTestArm -> ABTestAssignment -> Delivery
        #                         \-> Delivery (ARM_USES_DELIVERY)
        #
        # An arm may be associated with multiple delivery batches.
        # Therefore, do not rely on a single arm_data["delivery_id"].
        # Keep only assignments that:
        #   1. belong to a delivery already selected for this case;
        #   2. have a known reported_on date; and
        #   3. were reported on or before the decision cutoff.
        #
        # Assignment-level records are the source of truth for the
        # reporting date and preserve changed_element, held_fixed,
        # assignment_method, and the original delivery_id.

        relevant_arm_nodes: set[str] = set()
        relevant_assignment_nodes: set[str] = set()

        for arm_node, arm_data in G.nodes(data=True):
            if arm_data.get("type") != "ABTestArm":
                continue

            # Find assignments attached to this arm and retain only
            # those whose delivery and publication date are in scope.
            valid_assignments: list[tuple[str, str, str, dict[str, Any]]] = []

            for _, assignment_node, assignment_key, assignment_edge_attrs in G.out_edges(
                arm_node,
                keys=True,
                data=True,
            ):
                if assignment_edge_attrs.get("relation") != "HAS_ASSIGNMENT":
                    continue

                if not G.has_node(assignment_node):
                    continue

                assignment_data = G.nodes[assignment_node]
                if assignment_data.get("type") != "ABTestAssignment":
                    continue

                reported_on = normalize_date(assignment_data.get("reported_on"))
                if not SubgraphExtractor._before_or_on(reported_on, cutoff):
                    continue

                # The assignment points to its delivery batch. A/B
                # records from another case or a future delivery must
                # not leak into this case's evidence graph.
                for _, delivery_node, delivery_key, delivery_edge_attrs in G.out_edges(
                    assignment_node,
                    keys=True,
                    data=True,
                ):
                    if delivery_edge_attrs.get("relation") != "ASSIGNMENT_USES_DELIVERY":
                        continue

                    if delivery_node not in delivery_nodes:
                        continue

                    valid_assignments.append(
                        (
                            assignment_node,
                            delivery_node,
                            assignment_key,
                            assignment_edge_attrs,
                        )
                    )

            if not valid_assignments:
                continue

            relevant_arm_nodes.add(arm_node)
            SubgraphExtractor._copy_node(G, subG, arm_node)

            # Preserve the comparison -> arm relationship.
            for comparison_node, _, comparison_key, comparison_attrs in G.in_edges(
                arm_node,
                keys=True,
                data=True,
            ):
                if (
                    G.nodes[comparison_node].get("type") == "ABComparison"
                    and G.nodes[comparison_node].get("reported_on") is not None
                    and SubgraphExtractor._before_or_on(
                        G.nodes[comparison_node].get("reported_on"),
                        cutoff,
                    )
                ):
                    SubgraphExtractor._copy_node(G, subG, comparison_node)
                    SubgraphExtractor._copy_edge(
                        G,
                        subG,
                        comparison_node,
                        arm_node,
                        comparison_key,
                        comparison_attrs,
                    )
                elif G.nodes[comparison_node].get("type") == "ABComparison":
                    # Some graph-builder versions keep publication
                    # dates only on assignment rows. In that case,
                    # include the comparison container but do not
                    # invent a publication date for it.
                    comparison_date = normalize_date(
                        G.nodes[comparison_node].get("reported_on")
                    )
                    if comparison_date is None:
                        SubgraphExtractor._copy_node(G, subG, comparison_node)
                        SubgraphExtractor._copy_edge(
                            G,
                            subG,
                            comparison_node,
                            arm_node,
                            comparison_key,
                            comparison_attrs,
                        )

            # Preserve each qualifying assignment and its exact
            # delivery-batch link. Repeated batches remain separate.
            for (
                assignment_node,
                delivery_node,
                assignment_key,
                assignment_edge_attrs,
            ) in valid_assignments:
                relevant_assignment_nodes.add(assignment_node)
                SubgraphExtractor._copy_node(G, subG, assignment_node)
                SubgraphExtractor._copy_edge(
                    G,
                    subG,
                    arm_node,
                    assignment_node,
                    assignment_key,
                    assignment_edge_attrs,
                )

                SubgraphExtractor._copy_all_edges_between(
                    G,
                    subG,
                    assignment_node,
                    delivery_node,
                )

            # Preserve arm -> delivery links for every selected batch.
            # This is useful for querying an arm's delivery set without
            # collapsing the individual assignment records.
            selected_delivery_nodes = {
                delivery_node
                for _, delivery_node, _, _ in valid_assignments
            }
            for _, delivery_node, edge_key, edge_attrs in G.out_edges(
                arm_node,
                keys=True,
                data=True,
            ):
                if (
                    edge_attrs.get("relation") == "ARM_USES_DELIVERY"
                    and delivery_node in selected_delivery_nodes
                ):
                    SubgraphExtractor._copy_all_edges_between(
                        G,
                        subG,
                        arm_node,
                        delivery_node,
                    )

        # -------------------------------------------------------------
        # 7. Add video segment records that were reported by cutoff
        # -------------------------------------------------------------

        for video_node, video_data in G.nodes(data=True):
            if video_data.get("type") != "VideoSegmentReport":
                continue

            delivery_id = str(video_data.get("delivery_id"))
            delivery_node = f"delivery:{delivery_id}"

            if delivery_node not in delivery_nodes:
                continue

            reported_on = normalize_date(video_data.get("reported_on"))

            if not SubgraphExtractor._before_or_on(
                reported_on,
                cutoff,
            ):
                continue

            SubgraphExtractor._copy_node(G, subG, video_node)
            SubgraphExtractor._copy_all_edges_between(
                G,
                subG,
                delivery_node,
                video_node,
            )

        # -------------------------------------------------------------
        # 8. Attach extraction metadata
        # -------------------------------------------------------------

        subG.graph["counts"] = {
            "scopes": len(scope_nodes),
            "deliveries": len(delivery_nodes),
            "ads": len(ad_nodes),
            "campaigns": len(campaign_nodes),
            "reports": len(report_nodes),
            "ab_arms": len(relevant_arm_nodes),
            "ab_assignments": len(relevant_assignment_nodes),
            "nodes": subG.number_of_nodes(),
            "edges": subG.number_of_edges(),
        }

        return subG

    # -----------------------------------------------------------------
    # Convenience query helpers
    # -----------------------------------------------------------------

    @staticmethod
    def get_nodes_by_type(
        G: nx.MultiDiGraph,
        node_type: str,
    ) -> list[tuple[str, dict[str, Any]]]:
        return [
            (node_id, dict(attrs))
            for node_id, attrs in G.nodes(data=True)
            if attrs.get("type") == node_type
        ]

    @staticmethod
    def get_deliveries(
        G: nx.MultiDiGraph,
    ) -> list[dict[str, Any]]:
        return [
            dict(attrs)
            for _, attrs in G.nodes(data=True)
            if attrs.get("type") == "Delivery"
        ]

    @staticmethod
    def get_reports(
        G: nx.MultiDiGraph,
        report_type: str | None = None,
    ) -> list[dict[str, Any]]:
        reports = []

        for _, attrs in G.nodes(data=True):
            if attrs.get("type") not in SubgraphExtractor.REPORT_TYPES:
                continue

            if report_type and attrs.get("type") != report_type:
                continue

            reports.append(dict(attrs))

        return reports

    @staticmethod
    def get_ad_scope_deliveries(
        G: nx.MultiDiGraph,
    ) -> list[dict[str, Any]]:
        """
        Return one record per delivery with its ad and scope details.

        This is a convenient normalized input for the optimizer.
        It does not aggregate multiple deliveries or reports.
        """
        results = []

        for delivery_node, delivery in G.nodes(data=True):
            if delivery.get("type") != "Delivery":
                continue

            ad_id = str(delivery.get("ad_id"))
            scope_id = str(delivery.get("scope_id"))

            ad_node = f"ad:{ad_id}"
            scope_node = f"scope:{scope_id}"

            ad = dict(G.nodes[ad_node]) if G.has_node(ad_node) else {}
            scope = (
                dict(G.nodes[scope_node])
                if G.has_node(scope_node)
                else {}
            )

            results.append(
                {
                    "delivery": dict(delivery),
                    "ad": ad,
                    "scope": scope,
                }
            )

        return results
