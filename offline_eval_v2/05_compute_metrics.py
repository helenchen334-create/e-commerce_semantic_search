import os
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", type=str, default="out/retrievals_hybrid.csv")
    ap.add_argument("--bm25", type=str, default="out/retrievals_bm25.csv")
    ap.add_argument("--semantic", type=str, default="out/retrievals_semantic.csv")
    ap.add_argument("--judgments", type=str, default="out/judgments.csv")
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--out", type=str, default="out/metrics_summary.csv")
    args = ap.parse_args()

    hy, bm, sem = pd.read_csv(args.hybrid), pd.read_csv(args.bm25), pd.read_csv(args.semantic)
    j = pd.read_csv(args.judgments)
    j_map = {(r.qid, r.asin): int(r.relevance) for r in j.itertuples(index=False)}

    def score_run(df_run: pd.DataFrame, model_name: str) -> pd.DataFrame:
        rows = []
        for qid, grp in df_run.groupby("qid"):
            # Get ASINs and their ground-truth relevance
            retrieved_asins = grp.sort_values("rank").head(args.k)["asin"].tolist()

            # Total relevant in the pool for this query (Rel >= 2)
            relevant_in_pool = [asin for (q, asin), rel in j_map.items() if q == qid and rel >= 2]
            total_relevant = len(relevant_in_pool)

            # Count how many of those relevant items were in the top K
            retrieved_relevant = sum(1 for a in retrieved_asins if j_map.get((qid, a), 0) >= 2)
            recall_k = (retrieved_relevant / total_relevant) if total_relevant > 0 else 0.0

            rows.append({"qid": qid, "model": model_name, f"recall@{args.k}": recall_k})
        return pd.DataFrame(rows)

    summary = pd.concat([score_run(hy, "hybrid"), score_run(bm, "bm25"), score_run(sem, "semantic")])
    summary_final = summary.groupby("model")[[f"recall@{args.k}"]].mean().reset_index()
    summary_final.to_csv(args.out, index=False)
    print(summary_final)


if __name__ == "__main__":
    main()