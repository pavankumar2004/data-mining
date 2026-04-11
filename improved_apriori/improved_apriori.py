"""
Implements:
  - Classical Apriori  (Support + Confidence)
  - Improved Apriori   (Support + PRR / RR / ROR)
"""

import numpy as np
import pandas as pd
from typing import Literal

SecondParam = Literal["confidence", "PRR", "RR", "ROR"]


# ─────────────────────────────────────────────────────────────
#  Vectorized: compute all (vaccine × AE) contingency tables at once
# ─────────────────────────────────────────────────────────────

def compute_all_measures(
    mat: np.ndarray,
    vax_indices: list[int],
    ae_indices: list[int],
):
    """
    Vectorized computation of a, b, c, d for every (vax, ae) pair.
    Returns DataFrames of shape (n_vax, n_ae) for each measure.
    """
    V = mat[:, vax_indices].astype(np.float32)   # (N, n_vax)
    A = mat[:, ae_indices].astype(np.float32)    # (N, n_ae)

    N = mat.shape[0]

    # a[i,j] = reports with vaccine i AND ae j  => V.T @ A
    a = V.T @ A                                   # (n_vax, n_ae)
    b = V.sum(axis=0)[:, None] - a                # vax total - a
    c = A.sum(axis=0)[None, :] - a                # ae  total  - a
    d = N - a - b - c                             # rest

    # ── Disproportionality measures ──────────────────────────
    with np.errstate(divide="ignore", invalid="ignore"):
        # Confidence = a / (a+b)
        conf = np.where(a + b > 0, a / (a + b), 0.0)

        # PRR = a(c+d) / c(a+b)
        prr_num  = a * (c + d)
        prr_den  = c * (a + b)
        prr = np.where(prr_den > 0, prr_num / prr_den, np.inf)

        # RR = a*N / [(a+c)(a+b)]
        rr_den = (a + c) * (a + b)
        rr = np.where(rr_den > 0, (a * N) / rr_den, np.inf)

        # ROR = a*d / (b*c)
        ror_den = b * c
        ror = np.where(ror_den > 0, (a * d) / ror_den, np.inf)

    return a, b, c, d, conf, prr, rr, ror


# ─────────────────────────────────────────────────────────────
#  Main Apriori (vectorized)
# ─────────────────────────────────────────────────────────────

def improved_apriori(
    matrix: pd.DataFrame,
    vax_cols: list[str],
    ae_cols: list[str],
    minsup: int = 3,
    second_param: SecondParam = "ROR",
    threshold: float = 2.0,
) -> pd.DataFrame:
    """
    Run Improved (or Classical) Apriori on a binary transaction matrix.
    Fully vectorized over all (vaccine, AE) pairs using NumPy.
    """
    mat = matrix.values.astype(np.float32)
    col_index = {c: i for i, c in enumerate(matrix.columns)}

    vax_idx  = [col_index[v] for v in vax_cols if v in col_index]
    ae_idx   = [col_index[a] for a in ae_cols  if a in col_index]
    vax_names = [v for v in vax_cols if v in col_index]
    ae_names  = [a for a in ae_cols  if a in col_index]

    a, b, c, d, conf, prr, rr, ror = compute_all_measures(mat, vax_idx, ae_idx)

    param_map = {"confidence": conf, "PRR": prr, "RR": rr, "ROR": ror}
    measure_mat = param_map[second_param]

    # Boolean mask: support AND second-param thresholds
    mask = (a >= minsup) & (measure_mat >= threshold)

    rows_i, cols_j = np.where(mask)

    if len(rows_i) == 0:
        return pd.DataFrame()

    results = pd.DataFrame({
        "Vaccine":    [vax_names[i] for i in rows_i],
        "AE":         [ae_names[j]  for j in cols_j],
        "Support":    a[rows_i, cols_j].astype(int),
        "Confidence": conf[rows_i, cols_j].round(4),
        "PRR":        prr [rows_i, cols_j].round(4),
        "RR":         rr  [rows_i, cols_j].round(4),
        "ROR":        ror [rows_i, cols_j].round(4),
        "Selected_by": second_param,
    })

    return results.sort_values("ROR", ascending=True).reset_index(drop=True)


def run_all_params(
    matrix: pd.DataFrame,
    vax_cols: list[str],
    ae_cols: list[str],
    minsup: int = 3,
    thresholds: dict | None = None,
) -> dict[str, dict]:
    """
    Run Apriori for all four second parameters at specified thresholds.
    Returns: {param: {threshold: results_df}}
    """
    if thresholds is None:
        thresholds = {
            "confidence": [0.4, 0.7],
            "PRR":        [1.0, 2.0],
            "RR":         [1.0, 2.0],
            "ROR":        [1.0, 2.0],
        }

    all_results: dict[str, dict] = {}
    for param, thresh_list in thresholds.items():
        all_results[param] = {}
        for thresh in thresh_list:
            print(f"  Apriori: {param} ≥ {thresh} ...", end=" ", flush=True)
            df = improved_apriori(matrix, vax_cols, ae_cols, minsup, param, thresh)
            all_results[param][thresh] = df
            print(f"{len(df)} pairs")
    return all_results


def pruning_stats(n_vax: int, n_ae: int, n_support_pass: int) -> dict:
    total = n_vax * n_ae
    pruned = total - n_support_pass
    rate = pruned / total * 100 if total > 0 else 0
    return {
        "total_possible_rules":    total,
        "passed_support_filter":   n_support_pass,
        "pruned_by_support":       pruned,
        "pruning_rate_%":          round(rate, 2),
    }
