import pandas as pd
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="Filter a massive pool down to Top K items per query.")

    # Input Retrievals (to determine who is in the Top K)
    parser.add_argument("--hybrid", type=str, required=True, help="Path to Hybrid retrieval CSV")
    parser.add_argument("--bm25", type=str, required=True, help="Path to BM25 retrieval CSV")
    parser.add_argument("--semantic", type=str, required=True, help="Path to Semantic retrieval CSV")

    # Input Massive Pool (The one with 1.6M rows)
    parser.add_argument("--pool_in", type=str, required=True, help="Path to the large, hydrated pool CSV")

    # Configuration
    parser.add_argument("--k", type=int, default=50, help="Depth to filter (default: 50)")

    # Output
    parser.add_argument("--out", type=str, required=True, help="Path to save the filtered pool")

    args = parser.parse_args()

    # check if files exist
    for fpath in [args.hybrid, args.bm25, args.semantic, args.pool_in]:
        if not os.path.exists(fpath):
            print(f"❌ Error: File not found: {fpath}")
            sys.exit(1)

    print(f"📂 Loading retrieval files to find Top {args.k}...")
    h = pd.read_csv(args.hybrid)
    b = pd.read_csv(args.bm25)
    s = pd.read_csv(args.semantic)

    # Filter each model to its Top K
    print(f"   - Filtering Hybrid/BM25/Semantic to Rank <= {args.k}")
    h_top = h[h['rank'] <= args.k][['qid', 'asin']]
    b_top = b[b['rank'] <= args.k][['qid', 'asin']]
    s_top = s[s['rank'] <= args.k][['qid', 'asin']]

    # Combine to find the "Union" of valid items
    combined = pd.concat([h_top, b_top, s_top])
    valid_pairs = combined.drop_duplicates(subset=['qid', 'asin'])

    # Create a set of tuples for O(1) lookup
    valid_set = set(zip(valid_pairs['qid'], valid_pairs['asin']))
    print(f"✅ Found {len(valid_set):,} unique items in the Union of Top {args.k}.")

    # Load the MASSIVE pool
    print(f"🌊 Loading massive pool from {args.pool_in}...")
    try:
        # Try-catch for common CSV encoding errors
        big_pool = pd.read_csv(args.pool_in, encoding="utf-8")
    except UnicodeDecodeError:
        print("⚠️ UTF-8 failed, trying CP1252...")
        big_pool = pd.read_csv(args.pool_in, encoding="cp1252")

    print(f"   - Original size: {len(big_pool):,} rows")

    # Filter the massive pool
    # Logic: Keep row ONLY if (qid, asin) is in our valid_set
    print("⏳ Applying filter (this might take a moment)...")

    # Create a tuple column for matching
    big_pool['key_tuple'] = list(zip(big_pool.qid, big_pool.asin))

    # Filter
    small_pool = big_pool[big_pool['key_tuple'].isin(valid_set)].copy()

    # Cleanup
    small_pool = small_pool.drop(columns=['key_tuple'])

    # Save
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    small_pool.to_csv(args.out, index=False)

    print("-" * 60)
    print(f"🎉 Success! Reduced pool from {len(big_pool):,} to {len(small_pool):,} rows.")
    print(f"💾 Saved to: {args.out}")
    print("-" * 60)


if __name__ == "__main__":
    main()