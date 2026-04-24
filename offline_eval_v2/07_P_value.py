import pandas as pd
from scipy import stats


# Load your metrics file (which contains specific scores per model)
# You might need to reload the raw recall data if metrics_summary is just averages.
# Let's reconstruct the per-query scores from the retrieval files + judgments.

# EASIER WAY:
# Let's just create a quick script to calculate the per-query Recall for BM25 vs Hybrid
# and run the T-test.

def load_and_score(retrieval_path, judgments_path, k=1000):
    df_ret = pd.read_csv(retrieval_path)
    df_judg = pd.read_csv(judgments_path)

    # Create judgment map: (qid, asin) -> relevance
    j_map = {(str(r.qid), str(r.asin)): int(r.relevance) for r in df_judg.itertuples(index=False)}

    scores = []
    # Group by Query ID
    for qid, group in df_ret.groupby("qid"):
        qid = str(qid)

        # Get all relevant ASINs for this query from the judgment file
        relevant_items = [k[1] for k, v in j_map.items() if k[0] == qid and v >= 2]
        total_relevant = len(relevant_items)

        if total_relevant == 0:
            continue  # Skip queries with no relevant items found in pool

        # Get retrieved items
        retrieved_asins = set(group.sort_values("rank").head(k)["asin"].astype(str))

        # Calculate Recall
        hits = sum(1 for asin in relevant_items if asin in retrieved_asins)
        recall = hits / total_relevant
        scores.append(recall)

    return scores


print("📊 Calculating Statistical Significance...")

# Paths
bm25_path = r"offline_eval_v2\out\retrievals_bm25_v6.csv"
hybrid_path = r"offline_eval_v2\out\retrievals_hybrid_v6.csv"
judge_path = r"offline_eval_v2\out\judgments_v6.csv"

# Get scores list
scores_bm25 = load_and_score(bm25_path, judge_path)
scores_hybrid = load_and_score(hybrid_path, judge_path)

# Ensure they are aligned (same length)
min_len = min(len(scores_bm25), len(scores_hybrid))
scores_bm25 = scores_bm25[:min_len]
scores_hybrid = scores_hybrid[:min_len]

# Run T-Test (Rel)
t_stat, p_value = stats.ttest_rel(scores_hybrid, scores_bm25)

print(f"\nResults (Hybrid vs BM25):")
print(f"Hybrid Mean Recall: {sum(scores_hybrid) / len(scores_hybrid):.4f}")
print(f"BM25 Mean Recall:   {sum(scores_bm25) / len(scores_bm25):.4f}")
print(f"P-Value: {p_value:.10f}")

if p_value < 0.05:
    print("✅ RESULT: Statistically Significant! (p < 0.05)")
else:
    print("❌ RESULT: Not significant.")