import pandas as pd
import json
from pandas.errors import EmptyDataError
from typing import List

RAW_PATH = "data/raw_kcc.csv"
CLEAN_PATH = "data/clean_kcc.csv"
JSON_PATH = "data/kcc_qa_pairs.json"

def _find_columns(columns: List[str]) -> List[str]:
    # support common variants of column names
    cols = [c for c in columns]
    lower = {c.lower(): c for c in cols}
    mapped = []
    for want in ("question", "answer"):
        if want in lower:
            mapped.append(lower[want])
        else:
            # try capitalized variants
            for alt in cols:
                if alt.lower() == want:
                    mapped.append(alt)
                    break
    return mapped


def clean_and_export(raw_path: str = RAW_PATH,
                     out_csv: str = CLEAN_PATH,
                     out_json: str = JSON_PATH) -> None:
    try:
        df = pd.read_csv(raw_path)
    except FileNotFoundError:
        print(f"File not found: {raw_path}. Create the file or check the path and try again.")
        return
    except EmptyDataError:
        print(f"No data found in {raw_path}. Ensure the CSV has a header row like: Question,Answer")
        return

    if df.empty:
        print(f"{raw_path} is empty. Nothing to do.")
        return

    cols = _find_columns(list(df.columns))
    if len(cols) != 2:
        print(f"Expected columns 'Question' and 'Answer' (case-insensitive). Found: {list(df.columns)}")
        return

    df = df[cols].dropna()
    df = df.drop_duplicates()

    if df.empty:
        print("No valid QA rows found after dropping NA/duplicates.")
        return

    df.to_csv(out_csv, index=False)

    qa_pairs = df.to_dict(orient="records")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"Data cleaned and saved to {out_csv} and {out_json}.")


if __name__ == '__main__':
    clean_and_export()