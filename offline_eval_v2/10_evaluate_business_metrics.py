import argparse
import pandas as pd
import sys
import os


def load_results(path):
    if not os.path.exists(path):
        print(f"❌ Error: File not found: {path}")
        sys.exit(1)
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        sys.exit(1)


def compute_metrics(df, label):
    """
    Computes business utility metrics from the results CSV.
    Expected columns (from 09_evaluate_quality.py):
    - 'avg_rating': The average rating of the top 10 items for that query
    - 'review_count': The average review count of the top 10 items
    - 'new_items': The count (0-10) of items with <15 reviews shown
    """
    # 1. Average Star Rating (Mean of the query-level averages)
    # We filter out 0s if necessary, but generally we want the raw mean
    avg_star = df['avg_rating'].mean()

    # 2. Average Review Count
    avg_reviews = df['review_count'].mean()

    # 3. New Item Visibility
    # 'new_items' column contains the count of new items per query (e.g., 2, 0, 5)
    # To get the visibility %, we sum all new items and divide by total items shown.
    # Total items shown = number_of_queries * 10 (assuming Top 10)
    total_slots = len(df) * 10
    total_new = df['new_items'].sum()

    vis_new = (total_new / total_slots) * 100 if total_slots > 0 else 0.0

    return {
        "Label": label,
        "Avg Star Rating": avg_star,
        "Avg Review Count": avg_reviews,
        "New Item Visibility": vis_new
    }


def main():
    # UPDATED ARGUMENTS: Now accepts --vanilla and --full instead of --queries
    parser = argparse.ArgumentParser(description="Compare Business Metrics between Vanilla and Full systems")
    parser.add_argument("--vanilla", type=str, required=True, help="Path to Vanilla results CSV (Stage 1)")
    parser.add_argument("--full", type=str, required=True, help="Path to Full System results CSV (Stage 1+2+3)")

    args = parser.parse_args()

    print("📊 Loading results...")
    df_v = load_results(args.vanilla)
    df_f = load_results(args.full)

    print(f"   - Vanilla: {len(df_v)} queries")
    print(f"   - Full:    {len(df_f)} queries")

    # Compute metrics for both files
    m_v = compute_metrics(df_v, "Vanilla (Stage 1)")
    m_f = compute_metrics(df_f, "Full (Stage 1+2+3)")

    # Print The Final Comparison Table
    print("\n✅ FINAL BUSINESS METRICS COMPARISON:")
    print("-" * 85)
    print(f"{'Metric':<25} | {'Vanilla (Stage 1)':<20} | {'Full (Stage 1+2+3)':<20} | {'Lift'}")
    print("-" * 85)

    metrics_list = ["Avg Star Rating", "Avg Review Count", "New Item Visibility"]

    for m in metrics_list:
        val_v = m_v[m]
        val_f = m_f[m]

        # Calculate Lift / Change
        if m == "New Item Visibility":
            # For percentages, we typically show the absolute percentage point change
            lift = val_f - val_v
            lift_str = f"{lift:+.1f}%"
            val_v_str = f"{val_v:.1f}%"
            val_f_str = f"{val_f:.1f}%"
        else:
            if val_v == 0:
                lift_str = "N/A"
            else:
                # Percentage change for standard numbers
                pct_change = ((val_f - val_v) / val_v) * 100
                lift_str = f"{pct_change:+.1f}%"

                # Special formatting for Star Rating (Absolute difference is clearer)
                if m == "Avg Star Rating":
                    diff = val_f - val_v
                    lift_str = f"{diff:+.2f} stars"

            val_v_str = f"{val_v:.4f}"
            val_f_str = f"{val_f:.4f}"

            if m == "Avg Review Count":
                val_v_str = f"{val_v:.1f}"
                val_f_str = f"{val_f:.1f}"

        print(f"{m:<25} | {val_v_str:<20} | {val_f_str:<20} | {lift_str}")

    print("-" * 85)


if __name__ == "__main__":
    main()