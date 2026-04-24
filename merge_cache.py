# merge_cache.py
# Combine the main llm_judgments.csv with any temporary .part-*.csv files

import pandas as pd
import glob
import os

# Use relative paths (your current folder is Amazon_Semantic_Search)
main = r"eval_out_300\llm_judgments.csv"
parts = glob.glob(r"eval_out_300\llm_judgments.part-*.csv")

dfs = []
if os.path.exists(main):
    dfs.append(pd.read_csv(main))

for p in parts:
    print("Merging", p)
    dfs.append(pd.read_csv(p))

if not dfs:
    print("⚠️ No cache files found.")
else:
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["query", "asin"])
    df.to_csv(main, index=False)
    print(f"✅ Merged {len(parts)} part files into {main}")
