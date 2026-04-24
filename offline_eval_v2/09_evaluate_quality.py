import sys
import os
import pandas as pd
import json
import time
import argparse
from sklearn.metrics import ndcg_score

# --------------------------------------------------------------------------
# 1. SETUP PATHS
# --------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../'))

if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from ingest_and_search import get_client, get_conn
    from search_with_intents import multi_intent_search, get_reranker
except ImportError as e:
    print(f"❌ Import Error: Could not find project modules in {project_root}")
    raise e

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
K_METRIC = 10  # Evaluate NDCG@10


def hydrate_with_metadata(products):
    """
    Takes a list of product dicts (which might only have ASIN/Title),
    queries the Postgres DB, and attaches 'rating' and 'review_count'.
    """
    if not products:
        return []

    # Extract ASINs
    asins = [p.get('asin') for p in products if p.get('asin')]
    if not asins:
        return products

    # Create a lookup map
    meta_map = {}

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                # Safe parameterized query for IN clause
                placeholders = ','.join(['%s'] * len(asins))

                # ⚠️ FIX: Use 'rating_avg' and 'rating_count' per your DB schema
                query = f"""
                    SELECT asin, rating_avg, rating_count 
                    FROM amazon.products 
                    WHERE asin IN ({placeholders})
                """
                cur.execute(query, tuple(asins))
                rows = cur.fetchall()

                for r in rows:
                    # r[0]=asin, r[1]=rating_avg, r[2]=rating_count
                    meta_map[r[0]] = {
                        'rating': float(r[1]) if r[1] is not None else 0.0,
                        'review_count': int(r[2]) if r[2] is not None else 0
                    }
    except Exception as e:
        print(f"⚠️ Metadata Hydration Failed: {e}")
        return products

    # Attach back to products
    for p in products:
        asin = p.get('asin')
        if asin in meta_map:
            p['rating'] = meta_map[asin]['rating']
            p['review_count'] = meta_map[asin]['review_count']
        else:
            # If not found, default to 0
            if 'rating' not in p: p['rating'] = 0.0
            if 'review_count' not in p: p['review_count'] = 0

    return products


def get_llm_judgement(query, products):
    """
    Uses GPT-4o-mini to grade the relevance of the Top K results.
    """
    if not products:
        return []

    # Construct the Prompt
    items_text = ""
    for i, p in enumerate(products, 1):
        items_text += f"{i}. {p.get('brand', '')} - {p.get('title', '')}\n"

    prompt = f"""
    You are a search relevance evaluator for an e-commerce beauty store.

    User Query: "{query}"

    Rate the relevance of the following products on a scale of 0-3:
    3: Exact Match (Solves the user's specific problem or intent perfectly)
    2: Highly Relevant (Good substitute or broader category match)
    1: Related (Accessory, or tangentially related)
    0: Irrelevant (Completely wrong category or intent)

    Products to Rate:
    {items_text}

    Output ONLY a JSON list of integers, e.g., [3, 2, 0, 1]. Do not write any explanation.
    """

    try:
        client = get_client()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        content = response.choices[0].message.content.strip()

        if content.startswith("```"):
            content = content.replace("```json", "").replace("```", "")

        scores = json.loads(content)

        if len(scores) != len(products):
            return scores[:len(products)] if len(scores) > len(products) else scores + [0] * (
                        len(products) - len(scores))

        return scores

    except Exception as e:
        print(f" ⚠️ LLM Error: {e}")
        return [0] * len(products)


def calculate_metrics(relevance_scores):
    if not relevance_scores:
        return 0.0, 0.0

    true_relevance = [relevance_scores]
    k = len(relevance_scores)
    predicted_scores = [list(range(k, 0, -1))]

    ndcg = ndcg_score(true_relevance, predicted_scores, k=k)
    relevant_items = sum(1 for s in relevance_scores if s >= 2)
    precision = relevant_items / k

    return precision, ndcg


def main():
    parser = argparse.ArgumentParser(description="Evaluate Search Quality (NDCG)")
    parser.add_argument("--queries", type=str, required=True, help="Path to queries.csv")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries to run (for testing)")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "vanilla"],
                        help="full = Full Pipeline, vanilla = Hybrid Baseline")
    parser.add_argument("--out", type=str, default=None, help="Path to save the output CSV")

    parser.add_argument("--k_rerank", type=int, default=20,
                        help="How many items to send to the Cross-Encoder. 20 is faster than 50.")

    args = parser.parse_args()

    # Load Queries
    try:
        df = pd.read_csv(args.queries, encoding="utf-8")
    except UnicodeDecodeError:
        print("⚠️ UTF-8 failed, trying CP1252 (Excel format)...")
        df = pd.read_csv(args.queries, encoding="cp1252")
    if args.limit:
        df = df.head(args.limit)

    print(f"🚀 Starting Evaluation in mode='{args.mode}' for {len(df)} queries...")
    print(f"ℹ️  Re-ranking Depth: Top {args.k_rerank} items (Full Mode Only)")
    print("-" * 80)
    print(f"{'QID':<6} | {'Query':<30} | {'Status':<20}")
    print("-" * 80)

    results_data = []
    total_ndcg = 0.0
    total_prec = 0.0
    valid_count = 0

    # Pre-load reranker if needed
    if args.mode == "full":
        print("⏳ Pre-loading Cross-Encoder model (this may take a moment)...")
        _ = get_reranker()
        print("✅ Model loaded.")

    start_time_all = time.time()

    for idx, row in df.iterrows():
        qid = str(row.get('qid', f'q{idx}'))
        query = row['query']

        print(f"{qid:<6} | {query[:28]:<30} | ", end="", flush=True)

        t0 = time.time()

        # A. Search
        try:
            search_results = multi_intent_search(
                query,
                k_semantic=1000,
                k_review=args.k_rerank,
                mode=args.mode
            )
            top_k = search_results[:K_METRIC]

            # Hydrate with CORRECT metadata keys
            top_k = hydrate_with_metadata(top_k)

            t1 = time.time()
            search_dur = t1 - t0
        except Exception as e:
            print(f"❌ Error: {e}")
            continue

        if not top_k:
            print(f"⚠️ No Results")
            results_data.append({"qid": qid, "query": query, "ndcg": 0.0, "precision": 0.0})
            continue

        # B. Judge
        relevance_scores = get_llm_judgement(query, top_k)
        t2 = time.time()
        judge_dur = t2 - t1

        # C. Calculate
        prec, ndcg = calculate_metrics(relevance_scores)

        total_ndcg += ndcg
        total_prec += prec
        valid_count += 1

        print(f"Search: {search_dur:.1f}s | Judge: {judge_dur:.1f}s | NDCG: {ndcg:.2f}")

        results_data.append({
            "qid": qid,
            "query": query,
            "ndcg": ndcg,
            "precision": prec,
            "top_1_item": top_k[0].get('title', '')[:100],
            # Use safe get() in case hydration failed for some items
            "avg_rating": sum(float(p.get('rating', 0.0) or 0.0) for p in top_k) / len(top_k),
            "review_count": sum(int(p.get('review_count', 0) or 0) for p in top_k) / len(top_k),
            "new_items": sum(1 for p in top_k if int(p.get('review_count', 0) or 0) < 15)
        })

    print("-" * 80)
    total_dur = time.time() - start_time_all
    if valid_count > 0:
        avg_ndcg = total_ndcg / valid_count
        avg_prec = total_prec / valid_count
        print(f"✅ FINAL RESULTS ({args.mode.upper()}):")
        print(f"   Avg NDCG@10:      {avg_ndcg:.4f}")
        print(f"   Avg Precision@10: {avg_prec:.4f}")
        print(f"   Total Time:       {total_dur / 60:.1f} minutes")
    else:
        print("❌ No valid results processed.")

    if args.out:
        out_file = args.out
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
    else:
        out_file = f"evaluation_results_{args.mode}.csv"

    pd.DataFrame(results_data).to_csv(out_file, index=False)
    print(f"\n📄 Detailed results saved to {out_file}")


if __name__ == "__main__":
    main()