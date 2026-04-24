"""
Multi-intent search logic for Amazon shopping semantic search.

Strategies Implemented:
1. Multi-Field RRF Retrieval (Stage 1)
2. Review-Quality Scoring (Stage 2 - Complex)
3. Cross-Encoder Re-Ranking (Stage 3 - LOCAL FAST)
(Query Expansion - Strategy 3 - DISABLED for Latency)
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Iterable, List, Dict, Tuple, Optional, Any
import re
import os
import json

# ---- NEW IMPORT: Local Re-ranking ----
try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None
    print("⚠️ Warning: sentence-transformers not installed. Re-ranking will be skipped.")

import psycopg2
from psycopg2.extras import Json, execute_batch
from tqdm import tqdm

try:
    from ingest_and_search import get_client, SCHEMA, get_conn, semantic_search
except ImportError:
    raise ImportError("Could not import from ingest_and_search.py")

# Global model cache (Singleton pattern)
_RERANKER_MODEL = None


def get_reranker():
    """
    Loads the local CrossEncoder model.
    The model is downloaded once (~80MB) and cached.
    """
    global _RERANKER_MODEL
    if _RERANKER_MODEL is None and CrossEncoder is not None:
        print("⚡ Loading Local Re-ranker (ms-marco-MiniLM-L-6-v2)...")
        _RERANKER_MODEL = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    return _RERANKER_MODEL


# ---------------------------------------------------------------------------
# Strategy 3: Query Expansion (DISABLED FOR PERFORMANCE)
# ---------------------------------------------------------------------------
def expand_query(query: str) -> Optional[str]:
    """
    Legacy function kept for compatibility with 02_run_retrievals.py.
    Now returns None to disable the latency-heavy LLM call.
    """
    return None

    # --- DISABLED CODE BELOW (Uncomment if needed later) ---
    # if len(query.split()) > 6: return query
    # prompt = f"""Generate 2-3 relevant synonyms..."""
    # ... (LLM Call) ...


# ---------------------------------------------------------------------------
# Stage 1: Blended Recall (Hybrid RRF)
# ---------------------------------------------------------------------------
def blended_recall(query: str, expanded_query: str = None, k_final: int = 1000, k_doc: int = 3000) -> List[
    Dict[str, Any]]:
    """
    Performs Hybrid Search (BM25 + Vector) and merges via RRF.
    """
    return semantic_search(query, expanded_query=expanded_query, k_final=k_final, k_doc=k_doc)


# ---------------------------------------------------------------------------
# Stage 2: Business Logic Scoring
# ---------------------------------------------------------------------------
def compute_global_mean_rating(conn) -> float:
    """Fetch global average rating (C) for Bayesian Average."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT AVG(rating_avg) FROM {SCHEMA}.products WHERE rating_count > 0")
        row = cur.fetchone()
        return float(row[0]) if row and row[0] else 4.0


def compute_review_scores(conn, products: List[Dict], C: float, m: float,
                          w1: float, w2: float, w3: float, **kwargs) -> List[Dict]:
    """
    Applies the "Business Aware" formula:
    Score = w1*Bayesian + w2*Decay + w3*LogPopularity
    """
    if not products:
        return []

    asins = [p['asin'] for p in products]

    # 1. Fetch Dynamic Data (Real-time check of ratings/reviews)
    placeholders = ",".join(["%s"] * len(asins))

    sql = f"""
        SELECT asin, rating_avg, rating_count, 
               bayesian_rating, sentiment_score 
        FROM {SCHEMA}.products
        WHERE asin IN ({placeholders})
    """

    with conn.cursor() as cur:
        cur.execute(sql, asins)
        rows = cur.fetchall()

    stats_map = {row[0]: row for row in rows}  # asin -> data

    max_reviews = 50000.0  # Approximate max for log normalization

    for p in products:
        asin = p['asin']
        if asin not in stats_map:
            p['review_score'] = 0.0
            continue

        _, r_avg, r_count, bayes_pre, sent_pre = stats_map[asin]

        # A. Bayesian Average
        if bayes_pre is not None:
            bayesian_avg = float(bayes_pre)
            v = float(r_count) if r_count else 0
        else:
            v = float(r_count) if r_count else 0
            R = float(r_avg) if r_avg else 0.0
            bayesian_avg = (v / (v + m)) * R + (m / (v + m)) * C

        # B. Popularity (Log)
        pop_score = math.log(1 + v) / math.log(1 + max_reviews)

        # C. Sentiment Decay
        sent_score = float(sent_pre) if sent_pre is not None else (bayesian_avg / 5.0)

        # Normalize inputs to 0-1 range roughly
        s_bayes_norm = bayesian_avg / 5.0
        s_sent_norm = sent_score / 5.0

        # FINAL FORMULA
        final_quality = (w1 * s_bayes_norm) + (w2 * s_sent_norm) + (w3 * pop_score)

        p['review_score'] = final_quality

    return products


# ---------------------------------------------------------------------------
# Stage 3: Re-Ranking
# ---------------------------------------------------------------------------
def local_rerank(query: str, products: List[Dict], top_n: int = 10) -> List[Dict]:
    """
    Uses Cross-Encoder to re-order the top N products.
    """
    model = get_reranker()
    if not model or not products:
        return products[:top_n]

    pairs = []
    for p in products:
        text = f"{p.get('brand', '')} {p.get('title', '')}"
        pairs.append([query, text])

    # Score
    scores = model.predict(pairs, batch_size=32)

    for i, p in enumerate(products):
        p['_relevance_score'] = float(scores[i])

    products.sort(key=lambda x: x['_relevance_score'], reverse=True)
    return products[:top_n]


# ---------------------------------------------------------------------------
# Main Search Function (UPDATED: Option A - Safety Cut)
# ---------------------------------------------------------------------------
def multi_intent_search(query: str, k_semantic: int = 1000, k_review: int = 50,
                        w1: float = 0.4, w2: float = 0.4, w3: float = 0.2, m: float = 50.0,
                        mode: str = "full", **kwargs) -> List[Dict[str, Any]]:
    """
    Args:
        mode (str): 'full' = Hybrid + Biz Logic + Rerank
                    'vanilla' = Hybrid RRF Only (Baseline)
    """
    # 0. Apply Expansion -> DISABLED
    expanded = expand_query(query)

    # 1. Retrieve Candidates (Stage 1)
    # We fetch 1000 to ensure RRF has enough depth to find the best overlap
    candidates = blended_recall(query, expanded_query=expanded, k_final=k_semantic, k_doc=3000)
    if not candidates: return []

    # --- MODE CHECK: If 'vanilla', stop here ---
    if mode == "vanilla":
        # For baseline, we return the raw Stage 1 results (Top 50)
        return candidates[:k_review]

    # --- FULL PIPELINE ---

    # ⚠️ OPTION A: THE SAFETY CUT ⚠️
    # We restrict Stage 2 to the Top 200 semantically relevant items.
    # This prevents high-rated but irrelevant items (e.g. rank 900) from jumping to rank 1.
    k_safety = 200
    candidates_safe = candidates[:k_safety]

    # 2. Compute/Fetch Quality Scores (Stage 2)
    # Now we only score the safe items.
    with get_conn() as conn:
        C = compute_global_mean_rating(conn)
        scored_candidates = compute_review_scores(conn, candidates_safe, C, m, w1, w2, w3, **kwargs)

    # Sort by Business Score (Review Score)
    scored_sorted = sorted(scored_candidates, key=lambda x: x["review_score"], reverse=True)

    # Take top K for expensive Re-ranking
    top_candidates = scored_sorted[:k_review]

    # 3. Cross-Encoder Re-Ranking (Stage 3)
    final_results = local_rerank(query, top_candidates, top_n=len(top_candidates))

    return final_results