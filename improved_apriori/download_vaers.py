"""
Load and preprocess local VAERS data for Improved Apriori analysis.
Expects extracted VAERS files inside vaers_data/2025VAERSData/
"""

import os
import pandas as pd
import numpy as np

DATA_DIR  = os.path.join(os.path.dirname(__file__), "vaers_data")
LOCAL_DIR = os.path.join(DATA_DIR, "2025VAERSData")

SYMPTOMS_FILE = os.path.join(LOCAL_DIR, "2025VAERSSYMPTOMS.csv")
VAX_FILE      = os.path.join(LOCAL_DIR, "2025VAERSVAX.csv")

# Binary cache paths (much faster than CSV)
CACHE_MAT  = os.path.join(DATA_DIR, "matrix.npz")
CACHE_META = os.path.join(DATA_DIR, "metadata.npz")


def build_transaction_matrix() -> tuple[pd.DataFrame, list, list]:
    """
    Build binary transaction matrix: rows=reports, columns=vaccines+AEs.
    Returns (matrix_df, vaccine_cols, ae_cols)
    """
    if os.path.exists(CACHE_MAT) and os.path.exists(CACHE_META):
        print("Loading cached transaction matrix (binary)...")
        meta   = np.load(CACHE_META, allow_pickle=True)
        vax_cols   = list(meta["vax_cols"])
        ae_cols    = list(meta["ae_cols"])
        report_ids = list(meta["report_ids"])
        mat_npz    = np.load(CACHE_MAT)
        mat_data   = mat_npz["data"]
        matrix = pd.DataFrame(mat_data, index=report_ids,
                              columns=vax_cols + ae_cols)
        print(f"  Reports: {len(matrix):,}, Vaccines: {len(vax_cols)}, AEs: {len(ae_cols)}")
        return matrix, vax_cols, ae_cols

    print(f"Reading VAERS symptoms from:\n  {SYMPTOMS_FILE}")
    symptoms = pd.read_csv(SYMPTOMS_FILE, encoding="latin-1", low_memory=False)
    print(f"Reading VAERS vaccines from:\n  {VAX_FILE}")
    vaccines = pd.read_csv(VAX_FILE, encoding="latin-1", low_memory=False)

    symptoms.columns = [c.upper().strip() for c in symptoms.columns]
    vaccines.columns = [c.upper().strip() for c in vaccines.columns]

    SYM_ID       = "VAERS_ID"
    VAX_ID       = "VAERS_ID"
    VAX_TYPE_COL = "VAX_TYPE"

    # Expand SYMPTOM1..SYMPTOM5 → long format
    sym_cols = [c for c in symptoms.columns
                if c.startswith("SYMPTOM") and "VERSION" not in c]
    sym_long = (
        symptoms[[SYM_ID] + sym_cols]
        .melt(id_vars=SYM_ID, value_name="AE")
        .dropna(subset=["AE"])
    )
    sym_long["AE"] = sym_long["AE"].str.strip().str.upper()
    sym_long = sym_long[sym_long["AE"] != ""][[SYM_ID, "AE"]].drop_duplicates()

    vax_long = vaccines[[VAX_ID, VAX_TYPE_COL]].copy()
    vax_long[VAX_TYPE_COL] = vax_long[VAX_TYPE_COL].str.strip().str.upper()
    vax_long = (vax_long.dropna(subset=[VAX_TYPE_COL])
                        .pipe(lambda d: d[d[VAX_TYPE_COL] != ""])
                        .drop_duplicates())

    common_ids = sorted(set(sym_long[SYM_ID]) & set(vax_long[VAX_ID]))
    print(f"Reports with both vaccine & AE data: {len(common_ids):,}")

    sym_long = sym_long[sym_long[SYM_ID].isin(common_ids)]
    vax_long = vax_long[vax_long[VAX_ID].isin(common_ids)]

    # Top-47 vaccines (paper used 47)
    TOP_VAX = 47
    top_vaccines = vax_long[VAX_TYPE_COL].value_counts().head(TOP_VAX).index.tolist()
    vax_long = vax_long[vax_long[VAX_TYPE_COL].isin(top_vaccines)]

    final_ids = sorted(set(sym_long[SYM_ID]) & set(vax_long[VAX_ID]))
    sym_long  = sym_long[sym_long[SYM_ID].isin(final_ids)]
    vax_long  = vax_long[vax_long[VAX_ID].isin(final_ids)]
    print(f"After filtering to top-{TOP_VAX} vaccines: {len(final_ids):,} reports")

    print("Building binary pivot tables...")
    vax_pivot = (
        vax_long.groupby([VAX_ID, VAX_TYPE_COL]).size()
        .unstack(fill_value=0).clip(upper=1)
        .reindex(final_ids, fill_value=0)
    )
    sym_pivot = (
        sym_long.groupby([SYM_ID, "AE"]).size()
        .unstack(fill_value=0).clip(upper=1)
        .reindex(final_ids, fill_value=0)
    )
    sym_pivot = sym_pivot.loc[:, sym_pivot.sum() > 0]

    vax_cols = list(vax_pivot.columns)
    ae_cols  = list(sym_pivot.columns)
    matrix   = pd.concat([vax_pivot, sym_pivot], axis=1)
    matrix.index.name = "VAERS_ID"

    print(f"Matrix shape: {matrix.shape[0]:,} × {matrix.shape[1]}")

    # Save binary cache
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez_compressed(CACHE_MAT,  data=matrix.values.astype(np.uint8))
    np.savez(CACHE_META,
             vax_cols=vax_cols, ae_cols=ae_cols,
             report_ids=list(matrix.index))
    print("Binary cache saved.")

    return matrix, vax_cols, ae_cols


if __name__ == "__main__":
    matrix, vax_cols, ae_cols = build_transaction_matrix()
    print("\nSample vaccines:", vax_cols[:5])
    print("Sample AEs:",      ae_cols[:5])
