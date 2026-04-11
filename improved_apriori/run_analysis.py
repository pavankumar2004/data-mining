"""
Main runner: Downloads VAERS data, applies Improved Apriori, generates results and visualizations.

Paper: Sarkar & Sun (2024) — "Improved Apriori Method for Safety Signal Detection
Using Post-Marketing Clinical Data", Mathematics 12(17), 2705.
"""

import os
import sys
import pandas as pd
import numpy as np

# ── Add project dir to path ──────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from download_vaers import build_transaction_matrix
from improved_apriori import run_all_params, improved_apriori, pruning_stats
from visualize import (
    plot_selected_pairs_by_threshold,
    plot_top_associations,
    plot_measure_comparison_heatmap,
    plot_venn_overlap,
    plot_ae_frequency_distribution,
)

OUTPUT_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 1: Load data
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 65)
print("  Improved Apriori — Safety Signal Detection (VAERS 2010–2019)")
print("  Sarkar & Sun (2024), Mathematics 12(17), 2705")
print("=" * 65)

print("\n[1] Loading VAERS transaction matrix...")
matrix, vax_cols, ae_cols = build_transaction_matrix()

n_reports = len(matrix)
print(f"\n  Reports  : {n_reports:,}")
print(f"  Vaccines : {len(vax_cols)}")
print(f"  AEs      : {len(ae_cols)}")

# Prevalence summary (Table description in paper)
ae_prevalence = matrix[ae_cols].sum().sort_values(ascending=False)
most_common_ae   = ae_prevalence.index[0]
most_uncommon_ae = ae_prevalence.index[-1]
print(f"\n  Most common AE   : {most_common_ae} ({ae_prevalence.iloc[0]} reports, "
      f"prevalence={ae_prevalence.iloc[0]/n_reports:.3f})")
print(f"  Rarest AE(s)     : {most_uncommon_ae} ({ae_prevalence.iloc[-1]} report(s))")

vax_prevalence = matrix[vax_cols].sum().sort_values(ascending=False)
print(f"\n  Most reported vaccine : {vax_prevalence.index[0]} ({vax_prevalence.iloc[0]} reports)")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 2: Plot AE frequency distribution
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n[2] Plotting AE frequency distribution...")
plot_ae_frequency_distribution(matrix, ae_cols, OUTPUT_DIR)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 3: Run Improved Apriori (all second params, all thresholds)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# minsup = 3 (as used in paper for VAERS real-data analysis)
MINSUP = 3

print(f"\n[3] Running Apriori with minsup={MINSUP} (all second parameters & thresholds)...")
thresholds = {
    "confidence": [0.4, 0.7],
    "PRR":        [1.0, 2.0],
    "RR":         [1.0, 2.0],
    "ROR":        [1.0, 2.0],
}
all_results = run_all_params(matrix, vax_cols, ae_cols, minsup=MINSUP, thresholds=thresholds)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 4: Print Table 4 equivalent
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n[4] ── COUNT OF SELECTED VACCINE–AE PAIRS (minsup=3) ──────────────")
print(f"  {'Parameter':<15}  {'Threshold':>10}  {'Selected Pairs':>15}")
print("  " + "-" * 45)
for param, thresh_list in thresholds.items():
    for thresh in thresh_list:
        cnt = len(all_results[param][thresh])
        print(f"  {param:<15}  {thresh:>10.1f}  {cnt:>15}")
    print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 5: Pruning statistics
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Support-filtered candidates (threshold=1 means only support filter matters)
support_only = all_results["ROR"][1.0]
stats = pruning_stats(len(vax_cols), len(ae_cols), len(support_only))
print("[5] ── PRUNING STATISTICS (Support filter: minsup=3) ──────────────")
for k, v in stats.items():
    print(f"  {k:<30}: {v}")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 6: Table 5 equivalent — top pairs found by ROR@2
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ror2_df = all_results["ROR"][2.0]
print(f"\n[6] ── TOP 10 PAIRS (Improved Apriori: ROR ≥ 2.0) ────────────────")
if not ror2_df.empty:
    display_cols = ["Vaccine", "AE", "Support", "ROR", "PRR", "RR", "Confidence"]
    top10 = ror2_df[display_cols].head(10)
    with pd.option_context("display.max_colwidth", 30, "display.width", 120):
        print(top10.to_string(index=False))
    top10.to_csv(os.path.join(OUTPUT_DIR, "top10_ROR_pairs.csv"), index=False)
else:
    print("  No pairs found at ROR ≥ 2.0. Try lowering threshold.")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 7: Confidence comparison: Classical vs Improved
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

conf04_df = all_results["confidence"][0.4]
print(f"\n[7] ── CLASSICAL APRIORI (Confidence ≥ 0.4) ──────────────────────")
print(f"  Selected pairs: {len(conf04_df)}")
if not conf04_df.empty:
    # What fraction have Death as AE?
    death_count = conf04_df["AE"].str.contains("DEATH", na=False).sum()
    print(f"  Pairs with DEATH as AE: {death_count} ({death_count/len(conf04_df)*100:.1f}%)")
    print("  (Paper reports 29/33 pairs were Death-related — confirms Confidence bias)")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 8: Visualizations
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n[8] Generating visualizations...")

plot_selected_pairs_by_threshold(all_results, OUTPUT_DIR)

if not ror2_df.empty:
    plot_top_associations(ror2_df, OUTPUT_DIR, param="ROR", threshold=2.0, top_n=20)
    plot_measure_comparison_heatmap(matrix, vax_cols, ae_cols, ror2_df.head(20), OUTPUT_DIR)
elif not all_results["ROR"][1.0].empty:
    plot_top_associations(all_results["ROR"][1.0], OUTPUT_DIR, param="ROR", threshold=1.0, top_n=20)
    plot_measure_comparison_heatmap(matrix, vax_cols, ae_cols, all_results["ROR"][1.0].head(20), OUTPUT_DIR)

plot_venn_overlap(all_results, threshold=2.0, conf_threshold=0.4, output_dir=OUTPUT_DIR)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 9: Save full results
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n[9] Saving full results to CSV...")
for param, thresh_dict in all_results.items():
    for thresh, df in thresh_dict.items():
        fname = f"{param}_thresh{thresh}.csv".replace(".", "p")
        out = os.path.join(OUTPUT_DIR, fname)
        df.to_csv(out, index=False)
print(f"  All CSVs saved to: {OUTPUT_DIR}")

print("\n" + "=" * 65)
print("  DONE! Results and plots are in:", OUTPUT_DIR)
print("=" * 65)
