
import json
from pathlib import Path

from config import OUTPUT_DIR


REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def serialize_json_array(value, column_name):
    """Validate and serialize a JSON array of objects."""

    if value is None:
        return "null"

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {column_name}: {exc}"
            ) from exc

    if isinstance(value, dict):
        value = [value]

    if not isinstance(value, list):
        raise TypeError(
            f"{column_name} must contain a JSON array, "
            f"received {type(value).__name__}"
        )

    if not all(isinstance(item, dict) for item in value):
        raise TypeError(
            f"{column_name} must contain only objects."
        )

    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def save_output(results: list[dict], filename: str = "output.csv") -> str:
    """Write challenge output using the exact required schema."""

    import pandas as pd

    output_path = Path(OUTPUT_DIR).parent / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for result in results:
        row = {}

        for column in REQUIRED_COLUMNS:
            if column not in result:
                raise ValueError(
                    f"Missing required output field: {column}"
                )

            value = result[column]

            if column in JSON_COLUMNS:
                value = serialize_json_array(value, column)

            row[column] = value

        rows.append(row)

    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    return str(output_path.resolve())
