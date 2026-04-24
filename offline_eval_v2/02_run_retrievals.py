import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm

# Ensure we can import ingest_and_search
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

try:
    from ingest_and_search import semantic_search
    from search_with_intents import expand_query
except ImportError as e:
    raise e


def _row_common(qid: str, query: str, model: str, rank: int, item: dict) -> dict:
    return {
        "qid": qid, "query": query, "model": model, "rank": rank,
        "asin": item.get("asin"),
        "title": item.get("title"),
        "brand": item.get("brand"),
        "main_category": item.get("main_category"),
        "description": item.get("description"),
        "stage1_score": item.get("stage1_score"),
    }


def run_retrieval_for_mode(dfq, mode, k, k_candidates, outfile):
    results = []
    print(f"🔎 Running mode='{mode}' for {len(dfq)} queries...")

    for _, row in tqdm(dfq.iterrows(), total=len(dfq)):
        qid, q = str(row["qid"]), str(row["query"])

        # Apply Query Expansion (Strategy 3)
        expanded = expand_query(q)

        # Call the updated semantic_search with specific mode
        res = semantic_search(q, expanded_query=expanded, k_doc=k_candidates, k_final=k, mode=mode)

        for r, item in enumerate(res, 1):
            results.append(_row_common(qid, q, mode, r, item))

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    df.to_csv(outfile, index=False)
    print(f"✅ Saved {mode} results to {outfile}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=str, required=True)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--k_candidates", type=int, default=3000)
    ap.add_argument("--out_hybrid", type=str, required=True)
    ap.add_argument("--out_bm25", type=str, required=True)
    ap.add_argument("--out_semantic", type=str, required=True)
    args = ap.parse_args()

    # dfq = pd.read_csv(args.queries)
    dfq = pd.read_csv(args.queries, encoding="cp1252")

    # 1. Run Hybrid
    run_retrieval_for_mode(dfq, "hybrid", args.k, args.k_candidates, args.out_hybrid)

    # 2. Run BM25 Only (Real baseline)
    run_retrieval_for_mode(dfq, "bm25", args.k, args.k_candidates, args.out_bm25)

    # 3. Run Semantic Only (Real baseline: 4 Vectors Combined)
    run_retrieval_for_mode(dfq, "semantic", args.k, args.k_candidates, args.out_semantic)


if __name__ == "__main__":
    main()