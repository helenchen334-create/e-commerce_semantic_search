import time
from tqdm import tqdm
from psycopg2.extras import execute_batch

# Import the shared logic you already have
from ingest_and_search import get_conn, SCHEMA
from search_with_intents import compute_global_mean_rating, compute_review_scores


def main():
    print("🚀 Starting Offline Score Refresh (The 'Nightly Job')...")
    start_time = time.time()

    with get_conn() as conn:
        # 1. Calculate Global Mean (C) once for the whole catalog
        C = compute_global_mean_rating(conn)
        print(f"   Global Mean Rating (C): {C:.3f}")

        # 2. Fetch ALL products (ASIN and raw rating data)
        print("   Fetching catalog...")
        with conn.cursor() as cur:
            cur.execute(f"SELECT asin, rating_avg, rating_count FROM {SCHEMA}.products")
            rows = cur.fetchall()

        # Convert to list of dicts for the helper function
        all_products = [{"asin": r[0], "rating_avg": r[1], "rating_count": r[2]} for r in rows]
        total_products = len(all_products)
        print(f"   Found {total_products:,} products to update.")

        # 3. Process in Batches (to keep memory usage low)
        BATCH_SIZE = 1000
        # Default weights for the "Base" score (Query time will adjust these, but we need a base value)
        w1, w2, w3 = 0.4, 0.4, 0.2
        m = 50.0

        print(f"   Computing scores in batches of {BATCH_SIZE}...")

        with conn.cursor() as cur:
            for i in tqdm(range(0, total_products, BATCH_SIZE), unit="batch"):
                batch = all_products[i: i + BATCH_SIZE]

                # A. The Heavy Lift: Fetch reviews & compute formulas
                # This calls the exact same function used in your search logic
                scored_batch = compute_review_scores(conn, batch, C, m, w1, w2, w3)

                # B. Bulk Update DB
                updates = [
                    (
                        p["bayesian_rating"],
                        p["review_count_weight"],
                        p["sentiment_score"],
                        p["review_score"],
                        p["asin"]
                    )
                    for p in scored_batch
                ]

                sql = f"""
                    UPDATE {SCHEMA}.products 
                    SET bayesian_rating=%s, review_count_weight=%s, sentiment_score=%s, review_score=%s 
                    WHERE asin=%s
                """
                execute_batch(cur, sql, updates, page_size=BATCH_SIZE)
                conn.commit()

    elapsed = time.time() - start_time
    print(f"\n✅ Offline Refresh Complete in {elapsed:.1f} seconds.")
    print("   Real-time search will now use these cached values.")


if __name__ == "__main__":
    main()