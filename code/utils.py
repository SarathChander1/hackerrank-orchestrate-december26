import os
import pandas as pd
from config import OUTPUT_DIR


def save_output(results: list[dict], filename: str = "allocation_results.csv") -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, filename)
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    return out_path