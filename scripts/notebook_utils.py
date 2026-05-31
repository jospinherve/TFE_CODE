"""Shared helper functions for the project notebooks.

Centralizes reusable logic to avoid copy/paste across notebooks.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


DEFAULT_Z_COLORS = np.array(
    [
        [1.0, 0.6, 0.8],
        [0.8, 0.0, 0.8],
        [0.3, 0.0, 0.8],
    ]
)


def extract_visit_data(
    df: pd.DataFrame,
    visit: str,
    biomarker_dict: Optional[Dict[str, Tuple[str, str]]] = None,
    subscore_dict: Optional[Dict[str, Dict[str, object]]] = None,
) -> pd.DataFrame:
    """Extract visit-level data and compute optional composite subscores."""
    df = df.reset_index(drop=True)
    result = pd.DataFrame({"PATNO": df["PATNO"].values})

    for col in ["AGE_AT_VISIT", "SEX", "COHORT", "NHY"]:
        vc = f"{col}_{visit}"
        if vc in df.columns:
            result[col] = df[vc].values

    if biomarker_dict:
        for bio in biomarker_dict:
            vc = f"{bio}_{visit}"
            if vc in df.columns:
                result[bio] = pd.to_numeric(df[vc], errors="coerce").values

    if subscore_dict:
        for name, info in subscore_dict.items():
            item_cols = [f"{item}_{visit}" for item in info["items"]]
            available = [c for c in item_cols if c in df.columns]
            if len(available) >= len(item_cols) * 0.8:
                vals = df[available].apply(pd.to_numeric, errors="coerce")
                n_missing = vals.isnull().sum(axis=1).values
                sums = vals.sum(axis=1).values
                sums[n_missing > len(available) * 0.2] = np.nan
                result[name] = sums

    stai_cols = [f"STAIAD{i}_{visit}" for i in range(1, 41)]
    stai_avail = [c for c in stai_cols if c in df.columns]
    if len(stai_avail) >= 35:
        vals = df[stai_avail].apply(pd.to_numeric, errors="coerce")
        n_miss = vals.isnull().sum(axis=1).values
        sums = vals.sum(axis=1).values
        sums[n_miss > 5] = np.nan
        result["STAI_TOTAL"] = sums

    ptcg_col = f"PTCGBOTH_{visit}"
    if ptcg_col in df.columns:
        result["PTCGBOTH"] = pd.to_numeric(df[ptcg_col], errors="coerce").values

    return result


class SimplifiedZscoreSuStaIn:
    """Simplified z-score SuStaIn-style model based on GMM event patterns."""

    def __init__(self, n_subtypes: int = 3, z_thresholds: Sequence[float] = (1, 2, 3), random_state: int = 42):
        self.n_subtypes = n_subtypes
        self.z_thresholds = list(z_thresholds)
        self.random_state = random_state

    def fit(
        self,
        X: np.ndarray,
        biomarker_names: Sequence[str],
        biomarker_directions: Optional[Dict[str, str]] = None,
    ) -> "SimplifiedZscoreSuStaIn":
        n_samples, n_biomarkers = X.shape
        if biomarker_directions is None:
            biomarker_directions = {b: "increasing" for b in biomarker_names}

        self.means_ = np.mean(X, axis=0)
        self.stds_ = np.std(X, axis=0)
        self.stds_[self.stds_ == 0] = 1

        X_z = np.zeros_like(X)
        for i, bio in enumerate(biomarker_names):
            if biomarker_directions.get(bio, "increasing") == "decreasing":
                X_z[:, i] = (self.means_[i] - X[:, i]) / self.stds_[i]
            else:
                X_z[:, i] = (X[:, i] - self.means_[i]) / self.stds_[i]
        self.X_zscore_ = X_z

        n_events = len(self.z_thresholds) * n_biomarkers
        event_matrix = np.zeros((n_samples, n_events))
        event_names = []
        for j, zt in enumerate(self.z_thresholds):
            for i in range(n_biomarkers):
                idx = j * n_biomarkers + i
                event_matrix[:, idx] = (X_z[:, i] >= zt).astype(int)
                event_names.append(f"{biomarker_names[i]}_z{zt}")
        self.event_matrix_ = event_matrix
        self.event_names_ = event_names

        self.stages_ = event_matrix.sum(axis=1)

        self.gmm_ = GaussianMixture(
            n_components=self.n_subtypes,
            random_state=self.random_state,
            covariance_type="full",
            n_init=5,
        )
        self.subtypes_ = self.gmm_.fit_predict(event_matrix)
        self.subtype_probs_ = self.gmm_.predict_proba(event_matrix)
        self.bic_ = self.gmm_.bic(event_matrix)
        self.aic_ = self.gmm_.aic(event_matrix)

        self.subtype_sequences_ = {}
        self.subtype_stats_ = {}
        for s in range(self.n_subtypes):
            mask = self.subtypes_ == s
            n_in = int(mask.sum())
            if n_in > 0:
                mean_z = X_z[mask].mean(axis=0)
                std_z = X_z[mask].std(axis=0)
                seq = np.argsort(mean_z)[::-1]
                self.subtype_sequences_[s] = {
                    "sequence": seq,
                    "biomarker_order": [biomarker_names[i] for i in seq],
                    "mean_zscores": mean_z,
                    "std_zscores": std_z,
                }
                self.subtype_stats_[s] = {
                    "n_subjects": n_in,
                    "mean_stage": float(self.stages_[mask].mean()),
                    "std_stage": float(self.stages_[mask].std()),
                }
        return self

    def get_results(self) -> Dict[str, object]:
        return {
            "subtypes": self.subtypes_,
            "stages": self.stages_,
            "subtype_probs": self.subtype_probs_,
            "subtype_sequences": self.subtype_sequences_,
            "subtype_stats": self.subtype_stats_,
            "event_matrix": self.event_matrix_,
            "event_names": self.event_names_,
            "X_zscore": self.X_zscore_,
            "bic": self.bic_,
            "aic": self.aic_,
        }


def build_pvd_from_df(df: pd.DataFrame, subtype_id: int, biomarkers: Sequence[str], z_thresholds: Sequence[float]) -> np.ndarray:
    """Build positional variance matrix from an enriched DataFrame with subtype labels."""
    mask = df["Subtype"] == subtype_id
    sub = df[mask]
    n_events = len(biomarkers) * len(z_thresholds)
    zscore_cols = [f"{b}_zscore" for b in biomarkers]
    zscores = sub[zscore_cols].values

    counts = np.zeros((n_events, n_events))
    for i in range(len(sub)):
        z = np.abs(zscores[i])
        events = []
        for k in range(len(biomarkers)):
            for j, zt in enumerate(z_thresholds):
                eidx = k * len(z_thresholds) + j
                events.append((eidx, z[k] - zt * 0.01 * j))
        events.sort(key=lambda x: -x[1])
        for pos, (eidx, _) in enumerate(events):
            if pos < n_events:
                counts[eidx, pos] += 1

    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts / row_sums


def plot_sustain_diagram(
    enriched_df: pd.DataFrame,
    subtype_id: int,
    biomarkers: Sequence[str],
    z_thresholds: Sequence[float],
    ax,
    biomarker_labels: Optional[Dict[str, str]] = None,
    z_colors: np.ndarray = DEFAULT_Z_COLORS,
) -> None:
    """Plot SuStaIn-style positional variance diagram from a DataFrame."""
    mask = enriched_df["Subtype"] == subtype_id
    n_sub = int(mask.sum())
    frac = n_sub / len(enriched_df)
    n_events = len(biomarkers) * len(z_thresholds)
    pvd = build_pvd_from_df(enriched_df, subtype_id, biomarkers, z_thresholds)

    img = np.ones((len(biomarkers), n_events, 3))
    for k in range(len(biomarkers)):
        for stage in range(n_events):
            color = np.array([1.0, 1.0, 1.0])
            for j in range(len(z_thresholds)):
                event_idx = k * len(z_thresholds) + j
                prob = pvd[event_idx, stage]
                color = color * (1 - prob) + z_colors[j] * prob
            img[k, stage] = np.clip(color, 0, 1)

    labels = [biomarker_labels.get(b, b) if biomarker_labels else b for b in biomarkers]
    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(biomarkers)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(range(n_events))
    ax.set_xticklabels(range(1, n_events + 1), fontsize=6)
    ax.set_xlabel("SuStaIn Stage", fontsize=10)
    ax.set_title(f"Subtype {subtype_id}  (f={frac:.2f}, n={n_sub})", fontsize=12, fontweight="bold")
    for x in range(n_events):
        ax.axvline(x - 0.5, color="white", linewidth=0.3, alpha=0.5)
    for y in range(len(biomarkers)):
        ax.axhline(y - 0.5, color="white", linewidth=0.3, alpha=0.5)


def plot_pvd(
    df: pd.DataFrame,
    subtype_id: int,
    biomarkers: Sequence[str],
    z_thresholds: Sequence[float],
    ax,
    biomarker_labels: Optional[Dict[str, str]] = None,
    z_colors: np.ndarray = DEFAULT_Z_COLORS,
) -> None:
    """Alias used in extended analysis notebook."""
    plot_sustain_diagram(df, subtype_id, biomarkers, z_thresholds, ax, biomarker_labels, z_colors)


def run_sustain_and_build_df(
    data_df: pd.DataFrame,
    biomarker_cols: Sequence[str],
    biomarker_dirs: Dict[str, str],
    n_subtypes: int,
    z_thresholds: Sequence[float] = (1, 2, 3),
):
    """Run simplified SuStaIn model and return an enriched DataFrame and results."""
    valid = data_df[list(biomarker_cols)].notna().all(axis=1)
    df_clean = data_df[valid].copy()
    X = df_clean[list(biomarker_cols)].values.astype(float)

    model = SimplifiedZscoreSuStaIn(n_subtypes=n_subtypes, z_thresholds=z_thresholds, random_state=42)
    model.fit(X, biomarker_cols, biomarker_dirs)
    res = model.get_results()

    df_clean["Subtype"] = res["subtypes"] + 1
    df_clean["Stage"] = res["stages"]
    for s in range(n_subtypes):
        df_clean[f"Prob_S{s+1}"] = res["subtype_probs"][:, s]
    for i, bio in enumerate(biomarker_cols):
        df_clean[f"{bio}_zscore"] = res["X_zscore"][:, i]

    return df_clean, res, model


def build_positional_variance_matrix(
    zscores: np.ndarray,
    labels: np.ndarray,
    subtype_id: int,
    biomarkers: Sequence[str],
    z_thresholds: Sequence[float],
) -> np.ndarray:
    """Build positional variance matrix from z-score array and subtype labels."""
    mask = labels == subtype_id
    z_sub = np.abs(zscores[mask])
    n_events = len(biomarkers) * len(z_thresholds)

    counts = np.zeros((n_events, n_events))
    for i in range(z_sub.shape[0]):
        z = z_sub[i]
        events = []
        for k in range(len(biomarkers)):
            for j, zt in enumerate(z_thresholds):
                event_idx = k * len(z_thresholds) + j
                events.append((event_idx, z[k] - zt * 0.01 * j))
        events.sort(key=lambda x: -x[1])
        for pos, (event_idx, _) in enumerate(events):
            if pos < n_events:
                counts[event_idx, pos] += 1

    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts / row_sums


def plot_sustain_pvd(
    zscores: np.ndarray,
    labels: np.ndarray,
    subtype_id: int,
    biomarkers: Sequence[str],
    z_thresholds: Sequence[float],
    z_colors: np.ndarray,
    biomarker_labels: Dict[str, str],
    ax,
) -> None:
    """Plot SuStaIn positional variance diagram from zscores and labels arrays."""
    mask = labels == subtype_id
    n_sub = int(mask.sum())
    frac = n_sub / len(labels)
    n_events = len(biomarkers) * len(z_thresholds)

    pvd = build_positional_variance_matrix(zscores, labels, subtype_id, biomarkers, z_thresholds)

    img = np.ones((len(biomarkers), n_events, 3))
    for k in range(len(biomarkers)):
        for stage in range(n_events):
            color = np.array([1.0, 1.0, 1.0])
            for j in range(len(z_thresholds)):
                event_idx = k * len(z_thresholds) + j
                prob = pvd[event_idx, stage]
                color = color * (1 - prob) + z_colors[j] * prob
            img[k, stage] = np.clip(color, 0, 1)

    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(biomarkers)))
    ax.set_yticklabels([biomarker_labels.get(b, b) for b in biomarkers], fontsize=9)
    ax.set_xticks(range(n_events))
    ax.set_xticklabels(range(1, n_events + 1), fontsize=7)
    ax.set_xlabel("SuStaIn Stage", fontsize=10)
    ax.set_title(f"Subtype {subtype_id}  (f={frac:.2f}, n={n_sub})", fontsize=12, fontweight="bold")

    for x in range(n_events):
        ax.axvline(x - 0.5, color="white", linewidth=0.3, alpha=0.5)
    for y in range(len(biomarkers)):
        ax.axhline(y - 0.5, color="white", linewidth=0.3, alpha=0.5)


def to_np(tensor):
    """Detach tensor to CPU numpy array."""
    return tensor.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# PPMI data-source merge helpers
# ---------------------------------------------------------------------------

# Column tokens that identify imaging/morphometry columns in the Excel sheets.
_EXCEL_IMAGING_TOKENS = frozenset(
    ["DATSCAN", "CAUDATE", "PUTAMEN", "GM_VOLUME", "IMAGEID", "MOYENNE", "MEDIANE", "WGP", "WRN", "WSN"]
)


def load_excel_imaging_wide(
    excel_path: str,
    visits: Sequence[str] = ("BL", "V04", "V06", "V08"),
) -> pd.DataFrame:
    """Load imaging- and Excel-only columns from Fichier_PrincipalV61.xlsx into wide format.

    For each visit sheet the function keeps every column absent from the
    ``result_4_wide_format.csv`` per-visit data — notably: DISEASE_DURATION,
    NP3TOT_ON/OFF, DOPA, NHY_ON/OFF, STAI_TOTAL, DATScan values, and MRI
    morphometry (Moyenne_*/Mediane_* for caudate, putamen, SN, …).

    The returned DataFrame is in wide format with column names suffixed by the
    visit code (e.g. ``DATSCAN_CAUDATE_R_V04``).  It can be merged with
    ``result_4_wide_format.csv`` on ``PATNO``.

    Parameters
    ----------
    excel_path : str or Path-like
        Path to ``Fichier_PrincipalV61.xlsx``.
    visits : sequence of str
        Visit sheet names to process (default: BL, V04, V06, V08).

    Returns
    -------
    pd.DataFrame
        Wide-format DataFrame indexed by ``PATNO``.
    """
    from pathlib import Path as _Path

    excel_path = _Path(excel_path)
    parts: list = []

    for visit in visits:
        try:
            df = pd.read_excel(excel_path, sheet_name=visit)
        except (ValueError, Exception):
            continue
        if "PATNO" not in df.columns:
            continue
        df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
        df = df.dropna(subset=["PATNO"]).copy()
        df["PATNO"] = df["PATNO"].astype(int)
        # Drop columns already present in the CSV wide file
        csv_dupes = {"COHORT", "AGE_AT_VISIT", "MCATOT", "NP1RTOT", "NP2PTOT", "NP3TOT",
                     "NP4TOT", "MSEADLG", "SDMTOTAL", "DVSD_SDM", "DVT_SDM", "PTCGBOTH",
                     "COGDECLN", "FNCDTCOG", "COGSTATE", "RVWNPSY", "COGCAT", "COGDXCL", "COGCHG",
                     "EVENT_ID"}
        extra_cols = [c for c in df.columns if c not in csv_dupes and c != "PATNO"]
        if not extra_cols:
            continue
        subset = df[["PATNO"] + extra_cols].copy()
        subset = subset.rename(columns={c: f"{c}_{visit}" for c in extra_cols})
        parts.append(subset.set_index("PATNO"))

    if not parts:
        return pd.DataFrame(columns=["PATNO"]).set_index("PATNO").reset_index()

    wide = pd.concat(parts, axis=1).reset_index()
    wide = wide.rename(columns={"index": "PATNO"})
    wide["PATNO"] = wide["PATNO"].astype(int)
    return wide


def load_excel_general_demographics(excel_path: str) -> pd.DataFrame:
    """Load patient-level demographics from the General sheet.

    Returns PATNO, EDUCYRS, PDDXDT, BIRTHDT — fields not available in the
    per-visit CSV data.
    """
    from pathlib import Path as _Path

    try:
        df = pd.read_excel(_Path(excel_path), sheet_name="General")
    except (ValueError, Exception):
        return pd.DataFrame(columns=["PATNO"])
    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)
    keep = [c for c in df.columns if c in {"PATNO", "EDUCYRS", "PDDXDT", "BIRTHDT"}]
    return df[keep]


def merge_ppmi_wide(
    csv_df: pd.DataFrame,
    excel_path: str,
    visits: Sequence[str] = ("BL", "V04", "V06", "V08"),
) -> pd.DataFrame:
    """Merge ``result_4_wide_format.csv`` with all relevant Excel columns.

    Adds to ``csv_df``:
    - Imaging biomarkers (DATScan, Moyenne/Mediane morphometry) per visit.
    - Excel-only clinical columns (DISEASE_DURATION, NP3TOT_ON/OFF, DOPA,
      NHY_ON/OFF, STAI_TOTAL) per visit.
    - Patient-level demographics (EDUCYRS, PDDXDT, BIRTHDT) from General sheet.

    ``csv_df`` values take precedence; Excel values fill remaining NaN.

    Parameters
    ----------
    csv_df : pd.DataFrame
        Wide DataFrame loaded from ``result_4_wide_format.csv``.
    excel_path : str or Path-like
        Path to ``Fichier_PrincipalV61.xlsx``.
    visits : sequence of str
        Visit sheets to pull extra columns from.

    Returns
    -------
    pd.DataFrame
        Enriched wide DataFrame (same rows as ``csv_df``, more columns).
    """
    excel_wide = load_excel_imaging_wide(excel_path, visits)
    general = load_excel_general_demographics(excel_path)

    result = csv_df.copy()
    result["PATNO"] = result["PATNO"].astype(int)

    # Merge imaging / extra per-visit columns
    if not excel_wide.empty and "PATNO" in excel_wide.columns:
        excel_wide["PATNO"] = excel_wide["PATNO"].astype(int)
        result = result.merge(excel_wide, on="PATNO", how="left", suffixes=("", "_XL"))
        # combine_first for any accidental overlapping column
        xl_cols = [c for c in result.columns if c.endswith("_XL")]
        for xl_col in xl_cols:
            base = xl_col[:-3]
            if base in result.columns:
                result[base] = result[base].combine_first(result[xl_col])
        result = result.drop(columns=xl_cols)

    # Merge patient-level demographics
    if not general.empty:
        result = result.merge(general, on="PATNO", how="left")

    return result
