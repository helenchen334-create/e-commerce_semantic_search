import os
import argparse
import pandas as pd
import psycopg2
from sqlalchemy import create_engine


def get_db_metadata(asin_list):
    """
    Connects to the database and retrieves the latest metadata for the given ASINs.
    Updated to use environment variables and the correct port (5433).
    """
    import os

    # Use environment variables for security and consistency
    DB_PARAMS = {
        "host": os.getenv("PG_HOST", "localhost"),
        "port": int(os.getenv("PG_PORT", "5433")),  # Match your terminal output
        "database": os.getenv("PG_DB", "amazon_semantic"),
        "user": os.getenv("PG_USER", "postgres"),
        "password": os.getenv("PG_PWD", "")  # This will now use "postgres"
    }

    try:
        conn = psycopg2.connect(**DB_PARAMS)
        asin_tuple = tuple(asin_list)

        query = """
                SELECT asin, \
                       title, \
                       brand, \
                       main_category, \
                       description
                FROM amazon.products
                WHERE asin IN %s \
                """

        print(f"🔍 Fetching metadata for {len(asin_list):,} unique products from DB...")
        df_meta = pd.read_sql(query, conn, params=(asin_tuple,))
        conn.close()
        return df_meta
    except Exception as e:
        print(f"❌ Database Error: {e}")
        # Return empty df so the script can still run, but with empty results
        return pd.DataFrame(columns=["asin", "title", "brand", "main_category", "description"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", type=str, default="out/retrievals_hybrid.csv")
    ap.add_argument("--bm25", type=str, default="out/retrievals_bm25.csv")
    ap.add_argument("--semantic", type=str, default="out/retrievals_semantic.csv")
    ap.add_argument("--out", type=str, default="out/pool.csv")
    args = ap.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # 1. Load retrieval results
    print("📂 Loading retrieval files...")
    h = pd.read_csv(args.hybrid)
    b = pd.read_csv(args.bm25)
    s = pd.read_csv(args.semantic)

    # 2. Extract unique query-ASIN pairs (the skeleton of the pool)
    # We only keep qid, query, and asin here; metadata comes from the DB
    keep_base = ["qid", "query", "asin"]
    pool_base = pd.concat([h[keep_base], b[keep_base], s[keep_base]], axis=0)
    pool_base = pool_base.drop_duplicates(subset=["qid", "asin"])

    # 3. Hydrate the pool with real metadata from the database
    unique_asins = pool_base["asin"].unique().tolist()
    metadata = get_db_metadata(unique_asins)

    # 4. Merge metadata back into the pool
    # This ensures that even if one retrieval model had empty columns, the pool is full
    final_pool = pd.merge(pool_base, metadata, on="asin", how="left")

    # 5. Clean up and Sort
    # Fill any missing metadata with 'N/A' to prevent LLM Judge errors
    final_pool = final_pool.fillna("N/A")
    final_pool = final_pool.sort_values(["qid", "asin"]).reset_index(drop=True)

    # 6. Save results
    final_pool.to_csv(args.out, index=False)
    print(f"✅ Pool built and hydrated -> {args.out}")
    print(f"📊 Total unique pairs: {len(final_pool):,}")

    # Quick Validation check
    empty_desc = (final_pool['description'] == "N/A").sum()
    print(f"ℹ️ Note: {empty_desc:,} products still have empty descriptions in the DB.")


if __name__ == "__main__":
    main()