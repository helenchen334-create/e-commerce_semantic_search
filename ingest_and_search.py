import os, sys, json, gzip, math, time
import backoff
import glob  # <--- NEW: Added for file scanning
from typing import Iterable, Dict, Any, List, Tuple, Optional
from tqdm import tqdm
from contextlib import contextmanager
import argparse
from datetime import datetime

# ---- OpenAI (official SDK v1) ----
try:
    from openai import OpenAI
except ImportError:
    print("Please: pip install openai", file=sys.stderr);
    raise

# ---- Postgres ----
try:
    import psycopg2
    from psycopg2.extras import execute_batch, Json
except ImportError:
    print("Please: pip install psycopg2-binary", file=sys.stderr);
    raise

# ----------------------------
# Config
# ----------------------------
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", "5433"))
PG_DB = os.getenv("PG_DB", "amazon_semantic")
PG_USER = os.getenv("PG_USER", "postgres")
PG_PWD = os.getenv("PG_PWD", "")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", None)

EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072
SCHEMA = "amazon"


# ----------------------------
# Database Helpers
# ----------------------------
@contextmanager
def get_conn():
    conn = psycopg2.connect(
        host=PG_HOST, port=PG_PORT, dbname=PG_DB, user=PG_USER, password=PG_PWD
    )
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:
            pass


def reset_for_ingest():
    """Clear all tables to start each ingest run from a clean slate."""
    print("🧹 Clearing old data...")
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(f"TRUNCATE {SCHEMA}.index_docs, {SCHEMA}.reviews, {SCHEMA}.products RESTART IDENTITY CASCADE;")
        conn.commit()


# NEW: Helper to only reset reviews for your specific request
def reset_reviews_only():
    print("🧹 Clearing ONLY reviews table...")
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(f"TRUNCATE {SCHEMA}.reviews RESTART IDENTITY;")
        conn.commit()


def ensure_schema_and_tables():
    print("DEBUG: Starting ensure_schema_and_tables (3072-dim edition)...")

    ddl_tables = f"""
    CREATE SCHEMA IF NOT EXISTS {SCHEMA};
    CREATE EXTENSION IF NOT EXISTS vector;
    SET search_path TO {SCHEMA}, public;

    CREATE TABLE IF NOT EXISTS products (
      asin TEXT PRIMARY KEY,
      title TEXT,
      brand TEXT,
      price NUMERIC(10,2),
      main_category TEXT,
      description TEXT,
      specs_json JSONB,
      image_urls_json JSONB,
      rating_avg NUMERIC(3,2),
      rating_count INTEGER,
      bm25_text TEXT,
      tsv tsvector,
      bayesian_rating      NUMERIC(5,3),
      review_count_weight  NUMERIC(5,3),
      sentiment_score      NUMERIC(5,3),
      review_score         NUMERIC(6,3)
    );

    -- UPDATED: Added helpful_vote column
    CREATE TABLE IF NOT EXISTS reviews (
      review_id SERIAL PRIMARY KEY,
      asin TEXT,
      rating NUMERIC(3,1),
      title TEXT,
      review_text TEXT,
      review_time TIMESTAMPTZ,
      verified BOOLEAN,
      reviewer_id TEXT,
      helpful_vote INTEGER DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_reviews_asin ON reviews(asin);

    CREATE TABLE IF NOT EXISTS index_docs (
      doc_id BIGSERIAL PRIMARY KEY,
      asin TEXT,
      doc_type TEXT,
      text TEXT,
      embedding halfvec(3072), 
      tsv tsvector
    );
    """

    print("DEBUG: Connecting to DB...")
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA};")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(ddl_tables)

        # UPDATED: Alter table for existing dbs to add helpful_vote if missing
        cur.execute(f"ALTER TABLE {SCHEMA}.reviews ADD COLUMN IF NOT EXISTS helpful_vote INTEGER DEFAULT 0;")

        # Vector columns
        for col in ["embedding_title", "embedding_main_cat", "embedding_brand", "embedding_details"]:
            cur.execute(f"ALTER TABLE {SCHEMA}.index_docs ADD COLUMN IF NOT EXISTS {col} halfvec(3072);")

        conn.commit()
    print("DEBUG: ensure_schema_and_tables DONE.")
    _migrate_doc_type_to_text()


def _migrate_doc_type_to_text():
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT data_type FROM information_schema.columns WHERE table_schema='{SCHEMA}' AND table_name='index_docs' AND column_name='doc_type'")
        row = cur.fetchone()
        if row and row[0].lower() != "text":
            cur.execute(f"ALTER TABLE {SCHEMA}.index_docs ALTER COLUMN doc_type TYPE text USING doc_type::text;")
            conn.commit()


# ----------------------------
# Ingestion Logic
# ----------------------------
def open_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    if path.endswith(".gz"):
        f = gzip.open(path, "rt", encoding="utf-8")
    else:
        f = open(path, "r", encoding="utf-8")
    with f:
        for line in f:
            if not line.strip(): continue
            try:
                yield json.loads(line)
            except:
                continue


def to_number(x) -> Optional[float]:
    try:
        return float(str(x).replace("$", "").replace(",", "").strip()) if x else None
    except:
        return None


def product_from_meta(row: Dict[str, Any]) -> Optional[Tuple]:
    asin = str(row.get("asin") or row.get("parent_asin") or "").strip()
    if not asin: return None
    title = row.get("title")
    brand = row.get("brand") or row.get("store")
    brand = brand.strip() if isinstance(brand, str) else None
    cat_list = row.get("category") or row.get("categories", [])
    if cat_list and isinstance(cat_list[0], list):
        category_path = " > ".join(cat_list[0])
    elif isinstance(cat_list, list):
        category_path = ", ".join([str(c) for c in cat_list if c])
    else:
        category_path = None
    main_cat = row.get("main_category") or category_path
    desc = row.get("description")
    if isinstance(desc, list): desc = " ".join([str(x) for x in desc if x])
    bm25_text = " ".join([str(x) for x in [title, brand, main_cat, desc] if x])
    return (
        asin, title, brand, to_number(row.get("price")), main_cat, desc,
        Json(row.get("details")), Json(row.get("imageURLHighRes")),
        to_number(row.get("average_rating")), row.get("rating_number"), bm25_text
    )


def upsert_products(meta_path: str):
    print(f"📦 Upserting products from {meta_path}...")
    rows, inserted = [], 0
    with get_conn() as conn, conn.cursor() as cur:
        for obj in open_jsonl(meta_path):
            tup = product_from_meta(obj)
            if tup: rows.append(tup)
            if len(rows) >= 1000:
                _batch_insert_products(cur, rows)
                inserted += len(rows)
                rows = []
                print(f"  Inserted {inserted:,} products...", end='\r')
        if rows:
            _batch_insert_products(cur, rows)
            inserted += len(rows)
        conn.commit()
    print(f"\n✅ Products upsert complete. Total: {inserted:,}")


def _batch_insert_products(cur, rows):
    sql = f"""
    INSERT INTO {SCHEMA}.products
      (asin, title, brand, price, main_category, description, specs_json, image_urls_json, rating_avg, rating_count, bm25_text, tsv)
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, to_tsvector('english', coalesce(%s,'')))
    ON CONFLICT (asin) DO UPDATE SET
      title=EXCLUDED.title, brand=EXCLUDED.brand, price=EXCLUDED.price, main_category=EXCLUDED.main_category,
      description=EXCLUDED.description, bm25_text=EXCLUDED.bm25_text,
      tsv=to_tsvector('english', coalesce(EXCLUDED.bm25_text,''));
    """
    rows_with_tsv = [r + (r[-1],) for r in rows]
    execute_batch(cur, sql, rows_with_tsv, page_size=500)


def insert_reviews(reviews_path: str):
    print(f"📝 Ingesting reviews from {reviews_path}...")
    rows, inserted = [], 0
    with get_conn() as conn, conn.cursor() as cur:
        for obj in open_jsonl(reviews_path):
            asin = obj.get("asin") or obj.get("parent_asin")
            if not asin: continue

            rating = to_number(obj.get("rating") or obj.get("overall"))
            title = obj.get("title")
            text = obj.get("text") or obj.get("reviewText") or ""
            r_id = obj.get("user_id") or obj.get("reviewerID")

            # UPDATED: Parse helpful_vote
            helpful = obj.get("helpful_vote", 0)
            if isinstance(helpful, list): helpful = 0  # Handle edge cases
            try:
                helpful = int(helpful)
            except:
                helpful = 0

            ts_val = obj.get("timestamp") or obj.get("unixReviewTime")
            ts = None
            if ts_val:
                try:
                    ts = datetime.fromtimestamp(ts_val / 1000.0) if ts_val > 1000000000000 else datetime.fromtimestamp(
                        ts_val)
                except:
                    pass

            verified = obj.get("verified_purchase") or obj.get("verified") or False

            # Added helpful as the last param
            rows.append((asin, rating, title, text, ts, verified, r_id, helpful))

            if len(rows) >= 2000:
                execute_batch(cur, f"""
                    INSERT INTO {SCHEMA}.reviews (asin, rating, title, review_text, review_time, verified, reviewer_id, helpful_vote)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, rows, page_size=500)
                inserted += len(rows)
                rows = []
                print(f"  Inserted {inserted:,} reviews...", end='\r')

        if rows:
            execute_batch(cur, f"""
                INSERT INTO {SCHEMA}.reviews (asin, rating, title, review_text, review_time, verified, reviewer_id, helpful_vote)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, rows, page_size=500)
            inserted += len(rows)

        conn.commit()
    print(f"\n✅ Reviews ingestion complete. Total: {inserted:,}")


def build_index_docs():
    print("🏗️ Building index_docs (text for embedding)...")
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(f"DELETE FROM {SCHEMA}.index_docs WHERE doc_type='product';")
        cur.execute(f"""
            INSERT INTO {SCHEMA}.index_docs (asin, doc_type, text, tsv)
            SELECT asin, 'product', 
                   trim(coalesce(title,'') || ' ' || coalesce(brand,'') || ' ' || coalesce(description,'')),
                   tsv
            FROM {SCHEMA}.products;
        """)
        conn.commit()
    print("✅ index_docs rebuilt.")


# ----------------------------
# Embeddings
# ----------------------------
client = None


def get_client():
    global client
    if client is None: client = OpenAI(api_key=OPENAI_API_KEY)
    return client


@backoff.on_exception(backoff.expo, (Exception), max_tries=5)
def embed_batch(texts: List[str]) -> List[List[float]]:
    cl = get_client()
    safe_texts = [str(t).replace("\x00", " ").strip() or " " for t in texts]
    safe_texts = [t[:8000] for t in safe_texts]
    resp = cl.embeddings.create(model=EMBED_MODEL, input=safe_texts, dimensions=EMBED_DIM)
    return [d.embedding for d in resp.data]


def populate_embeddings(batch_size: int = 64, max_rows: Optional[int] = None, overwrite: bool = False):
    CHUNK = 2000
    with get_conn() as conn, conn.cursor() as cur, conn.cursor() as wcur:
        condition = "WHERE doc_type = 'product'" if overwrite else "WHERE embedding_title IS NULL AND doc_type = 'product'"
        cur.execute(f"SELECT COUNT(*) FROM {SCHEMA}.index_docs {condition};")
        total_todo = cur.fetchone()[0]
        selected_limit = min(total_todo, max_rows) if max_rows else total_todo

        print(f"🚀 Embedding Phase | Overwrite={overwrite} | Model={EMBED_MODEL} ({EMBED_DIM} dims)")

        sql_fetch = f"""
            SELECT id.doc_id, p.title, p.main_category, p.brand, p.description
            FROM {SCHEMA}.index_docs id
            JOIN {SCHEMA}.products p ON id.asin = p.asin
            {condition}
            ORDER BY id.doc_id
        """
        if max_rows: sql_fetch += f" LIMIT {selected_limit}"
        cur.execute(sql_fetch)

        done = 0
        while True:
            rows = cur.fetchmany(CHUNK)
            if not rows: break
            ids, titles, cats, brands, descs = zip(*rows)

            t_vecs = embed_batch(list(titles))
            c_vecs = embed_batch(list(cats))
            b_vecs = embed_batch(list(brands))
            d_vecs = embed_batch(list(descs))

            for i in range(len(ids)):
                wcur.execute(
                    f"UPDATE {SCHEMA}.index_docs SET "
                    "embedding_title=%s, embedding_main_cat=%s, embedding_brand=%s, embedding_details=%s "
                    "WHERE doc_id=%s",
                    (t_vecs[i], c_vecs[i], b_vecs[i], d_vecs[i], ids[i])
                )
            done += len(ids)
            conn.commit()
            print(f"  Processed {done:,}/{selected_limit:,}", end='\r')
        print("")


def semantic_search(query: str, expanded_query: str = None,
                    k_doc: int = 200, k_final: int = 50,
                    mode: str = "hybrid",
                    **kwargs) -> List[Dict[str, Any]]:
    # ... (Same semantic_search logic as before, omitted for brevity as it is imported by other file)
    # Note: To keep file completely standalone, paste the previous Semantic Search logic here.
    # For now, I will assume you kept the logic I gave you in the previous turn.
    # JUST IN CASE: Here is the logic again to ensure "Drop-in" works.
    q_vec = None
    if mode in ["hybrid", "semantic"]:
        q_vec = embed_batch([query])[0]
    bm25_q = expanded_query if expanded_query else query

    cte_title = f"SELECT asin, ROW_NUMBER() OVER (ORDER BY embedding_title <=> %s::halfvec) as r FROM {SCHEMA}.index_docs WHERE doc_type='product' AND embedding_title IS NOT NULL ORDER BY embedding_title <=> %s::halfvec LIMIT {k_doc}"
    cte_brand = f"SELECT asin, ROW_NUMBER() OVER (ORDER BY embedding_brand <=> %s::halfvec) as r FROM {SCHEMA}.index_docs WHERE doc_type='product' AND embedding_brand IS NOT NULL ORDER BY embedding_brand <=> %s::halfvec LIMIT {k_doc}"
    cte_cat = f"SELECT asin, ROW_NUMBER() OVER (ORDER BY embedding_main_cat <=> %s::halfvec) as r FROM {SCHEMA}.index_docs WHERE doc_type='product' AND embedding_main_cat IS NOT NULL ORDER BY embedding_main_cat <=> %s::halfvec LIMIT {k_doc}"
    cte_desc = f"SELECT asin, ROW_NUMBER() OVER (ORDER BY embedding_details <=> %s::halfvec) as r FROM {SCHEMA}.index_docs WHERE doc_type='product' AND embedding_details IS NOT NULL ORDER BY embedding_details <=> %s::halfvec LIMIT {k_doc}"
    cte_text = f"SELECT asin, ROW_NUMBER() OVER (ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC) as r FROM {SCHEMA}.index_docs WHERE doc_type='product' AND tsv IS NOT NULL ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC LIMIT {k_doc}"

    parts, params, unions = [], [], []
    if mode in ["hybrid", "semantic"]:
        parts.extend([f"vec_title AS ({cte_title})", f"vec_brand AS ({cte_brand})", f"vec_cat AS ({cte_cat})",
                      f"vec_desc AS ({cte_desc})"])
        params.extend([q_vec, q_vec, q_vec, q_vec, q_vec, q_vec, q_vec, q_vec])
        unions.extend(
            [f"SELECT asin, 1.0/(60+r) as score FROM {x}" for x in ["vec_title", "vec_brand", "vec_cat", "vec_desc"]])
    if mode in ["hybrid", "bm25"]:
        parts.append(f"ft AS ({cte_text})")
        params.extend([bm25_q, bm25_q])
        unions.append("SELECT asin, 1.0/(60+r) as score FROM ft")

    sql = f"""
    WITH {', '.join(parts)},
    combined AS ({' UNION ALL '.join(unions)}),
    final_scores AS (SELECT asin, SUM(score) as stage1_score FROM combined GROUP BY asin)
    SELECT s.stage1_score, p.asin, p.title, p.brand, p.main_category, p.description, p.price, p.rating_avg, p.rating_count, p.bayesian_rating, p.sentiment_score, p.review_count_weight, p.review_score
    FROM final_scores s JOIN {SCHEMA}.products p ON s.asin = p.asin
    ORDER BY s.stage1_score DESC LIMIT {k_final};
    """
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["ingest", "ingest_reviews_only", "embed", "search"])

    # Existing single-file arguments
    ap.add_argument("--meta", help="Path to single meta.jsonl")
    ap.add_argument("--reviews", help="Path to single reviews.jsonl")

    # NEW: Folder argument for bulk ingestion
    ap.add_argument("--data_dir", help="Path to folder containing multiple category files (scans recursively)")

    ap.add_argument("--query", type=str)
    ap.add_argument("--batch_embed", type=int, default=64)
    ap.add_argument("--max_embed", type=int, default=None)
    ap.add_argument("--overwrite_embeddings", action="store_true")
    args = ap.parse_args()

    ensure_schema_and_tables()

    if args.phase == "ingest":
        reset_for_ingest()  # Clears DB once at the start

        # --- CHANGED: Logic to handle Folder vs Single File ---
        if args.data_dir:
            if not os.path.isdir(args.data_dir):
                print(f"❌ Error: {args.data_dir} is not a directory.")
                return

            print(f"📂 Scanning directory: {args.data_dir} ...")
            # Recursively find all files in the folder
            all_files = glob.glob(os.path.join(args.data_dir, "**"), recursive=True)

            # Simple heuristic: Identify files by name
            # Amazon datasets usually are "meta_Category.json.gz" or "reviews_Category.json.gz"
            meta_files = sorted([
                f for f in all_files
                if "meta" in os.path.basename(f).lower()
                   and (f.endswith(".jsonl") or f.endswith(".gz") or f.endswith(".json"))
            ])

            review_files = sorted([
                f for f in all_files
                if "review" in os.path.basename(f).lower()
                   and (f.endswith(".jsonl") or f.endswith(".gz") or f.endswith(".json"))
            ])

            print(f"   Found {len(meta_files)} Product Metadata files.")
            print(f"   Found {len(review_files)} Review files.")

            # 1. Ingest all Product Metadata files found
            for m_file in meta_files:
                print(f"   👉 Processing Meta: {os.path.basename(m_file)}")
                upsert_products(m_file)

            # 2. Ingest all Review files found
            for r_file in review_files:
                print(f"   👉 Processing Reviews: {os.path.basename(r_file)}")
                insert_reviews(r_file)

        else:
            # Fallback to original single-file behavior
            if args.meta: upsert_products(args.meta)
            if args.reviews: insert_reviews(args.reviews)
        # -----------------------------------------------------

        build_index_docs()

    elif args.phase == "ingest_reviews_only":
        if not args.reviews and not args.data_dir:
            print("❌ Error: Must provide --reviews or --data_dir for this phase.")
            return

        reset_reviews_only()

        if args.data_dir:
            all_files = glob.glob(os.path.join(args.data_dir, "**"), recursive=True)
            review_files = sorted([
                f for f in all_files
                if "review" in os.path.basename(f).lower()
                   and (f.endswith(".jsonl") or f.endswith(".gz") or f.endswith(".json"))
            ])
            for r_file in review_files:
                insert_reviews(r_file)
        else:
            insert_reviews(args.reviews)

        print("✅ Review ingestion (update) complete.")

    elif args.phase == "embed":
        populate_embeddings(args.batch_embed, args.max_embed, args.overwrite_embeddings)

    elif args.phase == "search":
        res = semantic_search(args.query, expanded_query=args.query, k_final=20, mode="hybrid")
        for r in res:
            # Added safe handling for None titles just in case
            title_display = (r['title'] or "No Title")[:60]
            print(f"{r['stage1_score']:.4f} | {r['asin']} | {title_display}")


if __name__ == "__main__":
    main()