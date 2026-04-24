import sys
import os
import argparse
import random
import pandas as pd
import psycopg2
import json
from tqdm import tqdm

# --------------------------------------------------------------------------
# 1. SETUP PATHS
# --------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
# Assumes this script is in 'offline_eval_v2/' (one level deep)
project_root = os.path.abspath(os.path.join(current_dir, '../'))

if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from ingest_and_search import get_client, SCHEMA
except ImportError:
    print(f"❌ Error: Could not import 'ingest_and_search'.")
    print(f"   Python is looking in: {sys.path}")
    sys.exit(1)


# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
def get_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=int(os.getenv("PG_PORT", "5433")),
        dbname=os.getenv("PG_DB", "amazon_semantic"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PWD", ""),
    )


def fetch_beauty_products_pool(n=500):
    """
    Fetches a large pool of products to allow for category filtering.
    """
    print(f"📦 Fetching product pool ({n} items) for categorization...")

    sql = f"""
        SELECT asin, title, brand, main_category 
        FROM {SCHEMA}.products 
        WHERE title IS NOT NULL AND length(title) > 10
        ORDER BY random() 
        LIMIT {n}
    """
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql)
        cols = [desc[0] for desc in cur.description]
        results = [dict(zip(cols, row)) for row in cur.fetchall()]
    return results


def classify_category(p):
    """Simple keyword matching to categorize products."""
    text = (str(p.get('title', '')) + ' ' + str(p.get('main_category', ''))).lower()

    # 1. Hair Detection
    hair_keywords = ['hair', 'shampoo', 'conditioner', 'wig', 'extension', 'scalp', 'curl', 'comb', 'brush', 'braid']
    if any(k in text for k in hair_keywords):
        return 'hair'

    # 2. Cosmetics & Skin (Target)
    cosmetic_keywords = [
        'skin', 'face', 'makeup', 'lipstick', 'mascara', 'foundation',
        'eye', 'shadow', 'blush', 'palette', 'concealer', 'powder',
        'cream', 'lotion', 'serum', 'moisturiz', 'cleanser', 'acne',
        'anti-aging', 'perfume', 'fragrance', 'nail', 'polish'
    ]
    if any(k in text for k in cosmetic_keywords):
        return 'cosmetic'

    return 'other'


def get_balanced_product_set(pool, target_n):
    """
    Filters the pool to reduce Hair products and maximize Cosmetics.
    """
    buckets = {'hair': [], 'cosmetic': [], 'other': []}

    for p in pool:
        cat = classify_category(p)
        buckets[cat].append(p)

    # --- DISTRIBUTION RULES ---
    # 1. Cap Hair at 10%
    max_hair = int(target_n * 0.10)

    # 2. Fill the rest primarily with Cosmetics
    selected = []

    # Add Hair (up to limit)
    selected.extend(buckets['hair'][:max_hair])

    # Calculate remaining slots
    needed = target_n - len(selected)

    # Fill with Cosmetics
    cosmetics_to_take = buckets['cosmetic'][:needed]
    selected.extend(cosmetics_to_take)

    # If we still need more, fill with 'Other'
    remaining_needed = target_n - len(selected)
    if remaining_needed > 0:
        selected.extend(buckets['other'][:remaining_needed])

    # Final fallback if still short
    if len(selected) < target_n:
        leftover_hair = buckets['hair'][max_hair:]
        needed_final = target_n - len(selected)
        selected.extend(leftover_hair[:needed_final])

    print(f"📊 Product Mix for Query Generation:")
    print(f"   - Cosmetics/Skin: {len(cosmetics_to_take)}")
    print(f"   - Hair: {len(buckets['hair'][:max_hair])} (Capped)")
    print(f"   - Other: {len(buckets['other'][:remaining_needed]) if remaining_needed > 0 else 0}")

    random.shuffle(selected)
    return selected[:target_n]


def generate_synthetic_query(client, product, qtype):
    title = product.get('title', '')
    brand = product.get('brand', '')

    if qtype == 'short':
        instruction = "Generate a very short, broad search query (1-3 words) a user would type. E.g., 'face wash', 'red lipstick'."
    elif qtype == 'medium':
        instruction = "Generate a specific but concise query (3-6 words) including brand or key feature. E.g., 'cerave foaming cleanser', 'matte finish lipstick'."
    else:  # long
        instruction = "Generate a detailed, natural language query (6+ words) including specific needs/problems. E.g., 'gentle face wash for oily sensitive skin', 'best anti-aging cream for wrinkles'."

    prompt = f"""
    Product Title: "{title}"
    Brand: "{brand}"

    Task: {instruction}

    Constraints:
    1. If this is NOT a beauty/personal care product (e.g., kitchen, toy, auto), return "SKIP".
    2. Do NOT include words like "pack", "count", "oz".
    3. Output ONLY the query text.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=30
        )
        # Strip spaces and quotes
        clean_query = response.choices[0].message.content.strip().strip('"').strip("'")
        return clean_query
    except Exception:
        return "SKIP"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="Number of queries to generate")
    parser.add_argument("--out", type=str, default="queries_v3.csv")
    args = parser.parse_args()

    client = get_client()

    # 1. Fetch a large pool (5x target) to allow for filtering
    pool = fetch_beauty_products_pool(n=args.n * 5)

    # 2. Filter to reduce Hair and boost Cosmetics
    products = get_balanced_product_set(pool, args.n + 20)

    # 3. Define New Distribution: 40% Long, 50% Medium, 10% Short
    n_long = int(args.n * 0.40)
    n_medium = int(args.n * 0.50)
    n_short = args.n - n_long - n_medium

    target_mix = ['long'] * n_long + ['medium'] * n_medium + ['short'] * n_short
    random.shuffle(target_mix)

    final_queries = []
    seen_queries = set()

    print(f"🚀 Generating {args.n} queries ({n_long} Long, {n_medium} Medium, {n_short} Short)...")

    prod_idx = 0
    pbar = tqdm(total=args.n)

    while len(final_queries) < args.n and prod_idx < len(products):
        qtype = target_mix[len(final_queries)]
        product = products[prod_idx]
        prod_idx += 1

        query = generate_synthetic_query(client, product, qtype)

        if query == "SKIP" or "SKIP" in query: continue
        if query.lower() in seen_queries: continue
        if len(query) < 2: continue

        seen_queries.add(query.lower())
        qid = f"q{len(final_queries) + 1:04d}"

        final_queries.append({
            "qid": qid,
            "query": query,
            "qtype": qtype
        })
        pbar.update(1)

    pbar.close()

    # Save
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    pd.DataFrame(final_queries).to_csv(out_path, index=False)
    print(f"\n✅ Saved {len(final_queries)} balanced queries to: {out_path}")


if __name__ == "__main__":
    main()