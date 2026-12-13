
from itertools import combinations
from math import isfinite


class FixedOptionOptimizer:
    """
    Select complete, indivisible booking options.

    Enforces:
    - Unique eligible market-to-scope mapping
    - Cumulative scope spending caps
    - Cumulative ad/scope spending caps
    - Total budget
    - Option conflicts
    - Account-wide uninstall guardrail
    - Per-market uninstall guardrail

    AdLimit nodes must already be filtered by the graph query's as-of date.
    """

    TOLERANCE = 0.01

    def __init__(
        self,
        subgraph,
        options,
        budget_usd,
        secondary_limit_pct=None,
        market_uninstall_cap_pct=None,
        as_of=None,
    ):
        self.subgraph = subgraph
        self.options = options or []
        self.budget_usd = self._required_number(
            budget_usd, "Budget"
        )
        self.secondary_limit_pct = self._optional_number(
            secondary_limit_pct
        )
        self.market_uninstall_cap_pct = self._optional_number(
            market_uninstall_cap_pct
        )
        self.as_of = as_of

        if self.budget_usd < 0:
            raise ValueError("Budget must be nonnegative.")

        for name, value in (
            ("secondary_limit_pct", self.secondary_limit_pct),
            ("market_uninstall_cap_pct", self.market_uninstall_cap_pct),
        ):
            if value is not None and not 0 <= value <= 100:
                raise ValueError(f"{name} must be between 0 and 100.")

        self.scopes = self._load_nodes("Scope")
        self.limits = self._load_nodes("AdLimit")

    @staticmethod
    def _optional_number(value):
        if value is None or value == "":
            return None
        try:
            number = float(value)
            return number if isfinite(number) else None
        except (TypeError, ValueError):
            return None

    @classmethod
    def _required_number(cls, value, field_name):
        number = cls._optional_number(value)
        if number is None:
            raise ValueError(f"{field_name} must be a finite number.")
        return number

    @staticmethod
    def _normalise(value):
        return str(value or "").strip().casefold()

    @staticmethod
    def _is_eligible(value):
        if isinstance(value, bool):
            return value
        return str(value).strip().casefold() in {
            "1", "true", "yes", "eligible"
        }

    def _load_nodes(self, node_type):
        nodes = []
        for _, attrs in self.subgraph.nodes(data=True):
            if attrs.get("type") == node_type:
                nodes.append(dict(attrs))
        return nodes

    def _find_scope(self, market):
        matches = [
            scope for scope in self.scopes
            if self._normalise(scope.get("region"))
            == self._normalise(market)
        ]

        if len(matches) != 1:
            return None, (
                f"Expected exactly one scope for market {market}; "
                f"found {len(matches)}."
            )

        scope = matches[0]

        if not self._is_eligible(scope.get("eligible")):
            return None, f"Scope for {market} is not eligible."

        scope_id = scope.get("scope_id")
        if not scope_id:
            return None, f"Scope for {market} has no scope_id."

        return scope, None

    def _find_ad_cap(self, ad_id, scope_id):
        matching_caps = []

        for limit in self.limits:
            if (
                str(limit.get("ad_id")) == str(ad_id)
                and str(limit.get("scope_id")) == str(scope_id)
            ):
                cap = self._optional_number(
                    limit.get("max_spend_usd")
                )
                if cap is not None:
                    matching_caps.append(cap)

        # No matching ad-specific cap means no additional ad cap.
        return min(matching_caps) if matching_caps else None

    def _prepare_option(self, option):
        option_id = option.get("option_id")
        if not option_id:
            return None, "Missing option_id."

        components = option.get("components")
        if not isinstance(components, list) or not components:
            return None, "Option has no components."

        prepared_components = []
        errors = []

        for index, component in enumerate(components):
            if not isinstance(component, dict):
                errors.append(
                    f"Component {index} is not an object."
                )
                continue

            market = component.get("market")
            ad_id = component.get("ad_variant_id")
            spend = self._optional_number(
                component.get("spend_usd")
            )
            installs = self._optional_number(
                component.get("projected_installs")
            )
            uninstalls = self._optional_number(
                component.get("projected_uninstalls")
            )
            outcomes = self._optional_number(
                component.get("projected_outcomes")
            )

            if not market or not ad_id:
                errors.append(
                    f"Component {index}: missing market or ad_variant_id."
                )
                continue

            if spend is None or spend <= 0:
                errors.append(
                    f"Component {index}: invalid spend_usd."
                )
                continue

            if installs is None or uninstalls is None or outcomes is None:
                errors.append(
                    f"Component {index}: projected installs, "
                    "uninstalls, and outcomes are required."
                )
                continue

            if installs <= 0 or uninstalls < 0 or outcomes < 0:
                errors.append(
                    f"Component {index}: invalid projected counts."
                )
                continue

            scope, scope_error = self._find_scope(market)
            if scope_error:
                errors.append(scope_error)
                continue

            scope_id = str(scope["scope_id"])
            scope_cap = self._optional_number(
                scope.get("max_spend_usd")
            )
            ad_cap = self._find_ad_cap(ad_id, scope_id)

            prepared_components.append({
                "market": str(market),
                "ad_variant_id": str(ad_id),
                "scope_id": scope_id,
                "spend_usd": spend,
                "projected_outcomes": outcomes,
                "projected_installs": installs,
                "projected_uninstalls": uninstalls,
                "scope_cap_usd": scope_cap,
                "ad_limit_cap_usd": ad_cap,
            })

        if errors:
            return None, errors

        declared_spend = self._optional_number(
            option.get("total_spend_usd")
        )
        actual_spend = sum(
            item["spend_usd"] for item in prepared_components
        )

        if declared_spend is None:
            return None, "Missing total_spend_usd."

        if abs(actual_spend - declared_spend) > self.TOLERANCE:
            return None, (
                "Sum of component spend does not match total_spend_usd."
            )

        declared_outcomes = self._optional_number(
            option.get("projected_outcomes")
        )
        actual_outcomes = sum(
            item["projected_outcomes"]
            for item in prepared_components
        )

        if declared_outcomes is None:
            return None, "Missing option projected_outcomes."

        if abs(actual_outcomes - declared_outcomes) > self.TOLERANCE:
            return None, (
                "Sum of component projected outcomes does not match "
                "option projected_outcomes."
            )

        return {
            "option_id": str(option_id),
            "option_type": option.get("option_type"),
            "spend_usd": actual_spend,
            "projected_outcomes": declared_outcomes,
            "conflicts_with": set(
                str(x) for x in option.get("conflicts_with", [])
            ),
            "components": prepared_components,
        }, None

    def _caps_pass(self, selected):
        scope_spend = {}
        ad_scope_spend = {}
        scope_caps = {}
        ad_caps = {}

        for option in selected:
            for component in option["components"]:
                scope_id = component["scope_id"]
                ad_id = component["ad_variant_id"]
                spend = component["spend_usd"]
                pair = (ad_id, scope_id)

                scope_spend[scope_id] = (
                    scope_spend.get(scope_id, 0.0) + spend
                )
                ad_scope_spend[pair] = (
                    ad_scope_spend.get(pair, 0.0) + spend
                )

                scope_caps[scope_id] = component["scope_cap_usd"]
                ad_caps[pair] = component["ad_limit_cap_usd"]

        for scope_id, total in scope_spend.items():
            cap = scope_caps[scope_id]
            if cap is not None and total > cap + self.TOLERANCE:
                return False, (
                    f"Scope {scope_id} cumulative spend ${total:.2f} "
                    f"exceeds cap ${cap:.2f}."
                )

        for pair, total in ad_scope_spend.items():
            cap = ad_caps[pair]
            if cap is not None and total > cap + self.TOLERANCE:
                ad_id, scope_id = pair
                return False, (
                    f"Ad {ad_id} in scope {scope_id} cumulative spend "
                    f"${total:.2f} exceeds ad cap ${cap:.2f}."
                )

        return True, None

    def _guardrails_pass(self, selected):
        if not selected:
            return True, None

        total_installs = 0.0
        total_uninstalls = 0.0
        market_totals = {}

        for option in selected:
            for component in option["components"]:
                installs = component["projected_installs"]
                uninstalls = component["projected_uninstalls"]

                total_installs += installs
                total_uninstalls += uninstalls

                market = component["market"]
                totals = market_totals.setdefault(
                    market,
                    {"installs": 0.0, "uninstalls": 0.0},
                )
                totals["installs"] += installs
                totals["uninstalls"] += uninstalls

        if total_installs <= 0:
            return False, "Projected installs must be positive."

        combined_rate = 100.0 * total_uninstalls / total_installs

        if (
            self.secondary_limit_pct is not None
            and combined_rate > self.secondary_limit_pct + 1e-9
        ):
            return False, (
                f"Combined uninstall rate {combined_rate:.2f}% "
                f"exceeds {self.secondary_limit_pct:.2f}%."
            )

        if self.market_uninstall_cap_pct is not None:
            for market, totals in market_totals.items():
                if totals["installs"] <= 0:
                    return False, (
                        f"{market}: projected installs must be positive."
                    )

                rate = (
                    100.0 * totals["uninstalls"] / totals["installs"]
                )

                if rate > self.market_uninstall_cap_pct + 1e-9:
                    return False, (
                        f"{market} uninstall rate {rate:.2f}% "
                        f"exceeds market cap "
                        f"{self.market_uninstall_cap_pct:.2f}%."
                    )

        return True, None

    @staticmethod
    def _conflicts_pass(selected):
        selected_ids = {
            option["option_id"] for option in selected
        }

        for option in selected:
            if option["conflicts_with"] & selected_ids:
                return False

        return True

    def _selection_is_valid(self, selected):
        if not self._conflicts_pass(selected):
            return False, "Selected options contain a conflict."

        spend = sum(item["spend_usd"] for item in selected)
        if spend > self.budget_usd + self.TOLERANCE:
            return False, "Selected options exceed the total budget."

        caps_ok, caps_error = self._caps_pass(selected)
        if not caps_ok:
            return False, caps_error

        guardrails_ok, guardrail_error = self._guardrails_pass(
            selected
        )
        if not guardrails_ok:
            return False, guardrail_error

        return True, None

    def solve(self):
        prepared = []
        rejected = []

        seen_ids = set()

        for option in self.options:
            option_id = option.get("option_id")

            if option_id and str(option_id) in seen_ids:
                rejected.append({
                    "option_id": option_id,
                    "reason": "Duplicate option_id.",
                })
                continue

            if option_id:
                seen_ids.add(str(option_id))

            result, error = self._prepare_option(option)

            if error:
                rejected.append({
                    "option_id": option_id,
                    "reason": error,
                })
            else:
                prepared.append(result)

        best = None
        invalid_selection_reasons = {}

        # Enumerate complete combinations. No option is prorated.
        for count in range(len(prepared) + 1):
            for combination in combinations(prepared, count):
                selected = list(combination)

                valid, reason = self._selection_is_valid(selected)
                if not valid:
                    invalid_selection_reasons[
                        tuple(item["option_id"] for item in selected)
                    ] = reason
                    continue

                total_spend = sum(
                    item["spend_usd"] for item in selected
                )
                total_outcomes = sum(
                    item["projected_outcomes"] for item in selected
                )

                candidate = {
                    "selected": selected,
                    "spend": total_spend,
                    "outcomes": total_outcomes,
                }

                if best is None:
                    best = candidate
                    continue

                # Primary objective: maximize projected outcomes.
                # Tie-break 1: spend less.
                # Tie-break 2: choose fewer options.
                if (
                    candidate["outcomes"] > best["outcomes"]
                    or (
                        candidate["outcomes"] == best["outcomes"]
                        and candidate["spend"] < best["spend"]
                        - self.TOLERANCE
                    )
                    or (
                        candidate["outcomes"] == best["outcomes"]
                        and abs(candidate["spend"] - best["spend"])
                        <= self.TOLERANCE
                        and len(candidate["selected"])
                        < len(best["selected"])
                    )
                ):
                    best = candidate

        if best is None:
            best = {
                "selected": [],
                "spend": 0.0,
                "outcomes": 0.0,
            }

        allocations = []
        executed_components = []

        total_installs = 0.0
        total_uninstalls = 0.0
        market_metrics = {}

        for option in best["selected"]:
            for component in option["components"]:
                allocation = {
                    "option_id": option["option_id"],
                    "market": component["market"],
                    "ad_variant_id": component["ad_variant_id"],
                    "scope": {
                        "scope_id": component["scope_id"],
                    },
                    "allocation_usd": round(
                        component["spend_usd"], 2
                    ),
                    "projected_outcomes": component[
                        "projected_outcomes"
                    ],
                    "projected_installs": component[
                        "projected_installs"
                    ],
                    "projected_uninstalls": component[
                        "projected_uninstalls"
                    ],
                }
                allocations.append(allocation)

                # Exact component format accepted by the fixed-option
                # validator's executed_components argument.
                executed_components.append({
                    "option_id": option["option_id"],
                    "market": component["market"],
                    "ad_variant_id": component["ad_variant_id"],
                    "spend_usd": round(
                        component["spend_usd"], 2
                    ),
                })

                installs = component["projected_installs"]
                uninstalls = component["projected_uninstalls"]

                total_installs += installs
                total_uninstalls += uninstalls

                market = component["market"]
                metrics = market_metrics.setdefault(
                    market,
                    {"installs": 0.0, "uninstalls": 0.0},
                )
                metrics["installs"] += installs
                metrics["uninstalls"] += uninstalls

        combined_rate = (
            100.0 * total_uninstalls / total_installs
            if total_installs > 0 else None
        )

        for market, metrics in market_metrics.items():
            installs = metrics["installs"]
            metrics["uninstall_rate_pct"] = (
                100.0 * metrics["uninstalls"] / installs
                if installs > 0 else None
            )

        allocated = round(best["spend"], 2)
        unallocated = round(self.budget_usd - allocated, 2)

        return {
            "booking_mode": "indivisible_booking",
            "selected_option_ids": [
                item["option_id"] for item in best["selected"]
            ],
            "allocations": allocations,
            "executed_components": executed_components,
            "total_allocated": allocated,
            "unallocated": unallocated,
            "projected_outcomes": best["outcomes"],
            "projected_installs": total_installs,
            "projected_uninstalls": total_uninstalls,
            "combined_uninstall_rate_pct": combined_rate,
            "market_metrics": market_metrics,
            "rejected_options": rejected,
            "budget_valid": (
                allocated <= self.budget_usd + self.TOLERANCE
            ),
        }
