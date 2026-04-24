import psycopg2
from ingest_and_search import get_conn, SCHEMA


def add_indices():
    print("🚀 Building HNSW Vector Indices (Safe Mode)...")
    print("ℹ️  Note: Parallel workers disabled to bypass Docker memory limit.")
    print("⏳ This may take 5-10 minutes. Please wait...")

    commands = [
        # CRITICAL FIX: Disable parallel build to avoid Docker /dev/shm (64MB) overflow
        "SET max_parallel_maintenance_workers = 0;",
        # Use process RAM instead of Shared Memory
        "SET maintenance_work_mem = '256MB';",

        # 2. Add HNSW Index for Title (The most important one)
        f"CREATE INDEX IF NOT EXISTS idx_vec_title ON {SCHEMA}.index_docs USING hnsw (embedding_title halfvec_cosine_ops);",

        # 3. Add HNSW Index for Description
        f"CREATE INDEX IF NOT EXISTS idx_vec_desc ON {SCHEMA}.index_docs USING hnsw (embedding_details halfvec_cosine_ops);",

        # 4. Add HNSW Index for Brand
        f"CREATE INDEX IF NOT EXISTS idx_vec_brand ON {SCHEMA}.index_docs USING hnsw (embedding_brand halfvec_cosine_ops);",

        # 5. Add HNSW Index for Main Category
        f"CREATE INDEX IF NOT EXISTS idx_vec_cat ON {SCHEMA}.index_docs USING hnsw (embedding_main_cat halfvec_cosine_ops);"
    ]

    with get_conn() as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            for sql in commands:
                print(f"   Executing: {sql[:60]}...")
                cur.execute(sql)

    print("\n✅ Indices built! Your search should now be < 3 seconds.")


if __name__ == "__main__":
    add_indices()