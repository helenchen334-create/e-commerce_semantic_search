import time
from search_with_intents import multi_intent_search, get_reranker


def main():
    # ---------------------------------------------------------
    # 1. SERVER STARTUP (Happens only once when you deploy)
    # ---------------------------------------------------------
    print("⏳ [SERVER STARTUP] Loading AI Models into Memory...")
    start_load = time.time()
    get_reranker()  # Forces model to load now
    print(f"✅ Server Ready! (Startup took {time.time() - start_load:.2f}s)\n")

    # ---------------------------------------------------------
    # 2. SIMULATE REAL USERS (Different Queries)
    # ---------------------------------------------------------
    user_queries = [
        "red lipstick for party",  # User A
        "strong hair gel for men",  # User B
        "organic dog food for puppy"  # User C
    ]

    for i, query in enumerate(user_queries):
        print(f"👤 User {i + 1} searches: '{query}'")
        start_time = time.time()

        # This is what happens in production
        results = multi_intent_search(query, k_semantic=1000, k_review=50)

        latency = time.time() - start_time
        print(f"   found {len(results)} results in {latency:.4f} seconds.\n")


if __name__ == "__main__":
    main()