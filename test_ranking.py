import argparse
import time
from search_with_intents import multi_intent_search, get_reranker

def main():
    parser = argparse.ArgumentParser(description="Test the full Multi-Intent Search Pipeline")
    parser.add_argument("query", type=str, help="Search query (e.g., 'best moisturizing lipstick')")
    parser.add_argument("--k_semantic", type=int, default=1000, help="Initial candidate pool size (Stage 1)")
    parser.add_argument("--k_review", type=int, default=50, help="Items to score and send to LLM (Stage 2)")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. SERVER STARTUP SIMULATION (The "Caching" Step)
    # ------------------------------------------------------------------
    # We load the model BEFORE processing the user query.
    # In a real web server (e.g., FastAPI/Flask), this happens only once when the server boots.
    print("\n⏳ [SERVER STARTUP] Pre-loading AI Models...")
    startup_start = time.time()
    get_reranker()  # <--- This forces the model into RAM immediately
    print(f"✅ Server Ready! (Startup took {time.time() - startup_start:.2f}s)")

    # ------------------------------------------------------------------
    # 2. RUN THE QUERY (Production Speed)
    # ------------------------------------------------------------------
    print(f"\n🚀 Starting Search for: '{args.query}'")
    print("-" * 60)
    print(f"1. Hybrid Search (RRF) .......... Retrieving Top {args.k_semantic}")
    print(f"2. Quality Scoring .............. Ranking Top {args.k_review} by Review Score")
    print(f"3. Local Re-Ranking ............. Selecting Top 10 from {args.k_review} candidates")
    print("-" * 60)

    # Start the timer strictly for the SEARCH (ignoring startup time)
    start_time = time.time()

    results = multi_intent_search(
        args.query,
        k_semantic=args.k_semantic,
        k_review=args.k_review
    )

    elapsed = time.time() - start_time

    if not results:
        print("❌ No results found.")
        return

    print(f"\n✅ Final Top {len(results)} Results ({elapsed:.2f}s):\n")
    print(f"{'Rank':<4} | {'Review Score':<12} | {'Price':<8} | {'Title'}")
    print("-" * 100)

    for i, p in enumerate(results, 1):
        title = (p.get('title') or "No Title").strip()[:65]
        r_score = p.get('review_score', 0.0)

        price = p.get('price')
        price_str = f"${price:.2f}" if price is not None else "N/A"

        print(f"{i:<4} | {r_score:.4f}       | {price_str:<8} | {title}")
    print("-" * 100)

if __name__ == "__main__":
    main()