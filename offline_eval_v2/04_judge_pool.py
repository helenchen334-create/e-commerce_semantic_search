import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

# Path Handling
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

SYSTEM = """You are an expert search relevance judge for a premium beauty e-commerce store.
Your goal is to determine if a product is a valid result for a specific user query.

RUBRIC FOR RELEVANCE (0-3):
3 (Highly Relevant): Exact match for intent, brand, and specified attributes.
2 (Relevant): Correct category/type; a perfect functional substitute.
1 (Somewhat Relevant): Related but NOT a direct substitute.
0 (Irrelevant): No logical relation.

CONSERVATIVE RULES:
1. Different Brand: Max score 1.
2. Product Type Mismatch: Score 1 or 2.
3. Near-misses: Score 0 or 1.
4. When in doubt, choose the lower score.

OUTPUT FORMAT:
Output ONLY the integer (0, 1, 2, or 3). No reasoning. No text.
"""


def build_user_prompt(query: str, title: str, brand: str, cat: str, desc: Any) -> str:
    desc_str = str(desc) if desc is not None and not pd.isna(desc) else ""
    desc_truncated = desc_str[:600]
    return f"""USER QUERY: "{query}"

PRODUCT METADATA:
- Title: {title}
- Brand: {brand}
- Category: {cat}
- Description: {desc_truncated}

RELEVANCE SCORE:"""


def process_row(client, model, row):
    """Worker function to process a single row."""
    prompt = build_user_prompt(
        query=str(row["query"]),
        title=str(row.get("title", "N/A")),
        brand=str(row.get("brand", "N/A")),
        cat=str(row.get("category_path", "N/A")),
        desc=row.get("description", "")
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=1
        )
        out = (resp.choices[0].message.content or "").strip()
        rel = int(out)
        return {"qid": row["qid"], "asin": row["asin"], "relevance": max(0, min(3, rel))}
    except Exception:
        return {"qid": row["qid"], "asin": row["asin"], "relevance": 0}


def main():
    ap = argparse.ArgumentParser()
    default_pool = os.path.join(current_dir, "out", "pool.csv")
    default_out = os.path.join(current_dir, "out", "judgments.csv")

    ap.add_argument("--pool", type=str, default=default_pool)
    ap.add_argument("--out", type=str, default=default_out)
    ap.add_argument("--model", type=str, default=os.getenv("JUDGE_MODEL", "gpt-4o-mini"))
    ap.add_argument("--workers", type=int, default=20, help="Number of parallel workers")
    ap.add_argument("--max_rows", type=int, default=None)
    args = ap.parse_args()

    if not os.path.exists(args.pool):
        print(f"❌ Error: Pool file not found at {args.pool}")
        return

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.read_csv(args.pool).fillna("")
    if args.max_rows:
        df = df.head(args.max_rows)

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Convert dataframe to list of dicts for thread processing
    records = df.to_dict('records')
    results = []

    print(f"🚀 Judging {len(records):,} pairs using {args.model} with {args.workers} parallel workers...")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Map tasks to workers
        futures = {executor.submit(process_row, client, args.model, rec): rec for rec in records}

        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluation"):
            results.append(future.result())

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out, index=False)
    print(f"✅ Judgments saved to {args.out}")


if __name__ == "__main__":
    main()