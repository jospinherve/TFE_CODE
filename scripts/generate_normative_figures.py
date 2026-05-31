from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs" / "sustain_results" / "05_extended_pipeline"

CONSOLIDATED_LONG = BASE / "consolidated" / "extended_consolidated_long.csv"
ASSIGNMENTS = BASE / "longitudinal" / "extended_subscores_longitudinal_assignments.csv"
IMAGING_CHAR = BASE / "imaging" / "extended_subscores_imaging_characterization.csv"

OUT_DIR = BASE / "normative_modeling"
FIG_DIR = OUT_DIR / "figures"
CSV_DIR = OUT_DIR / "csv"

VISIT_ORDER = ["V04", "V06", "V08"]


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.titlesize": 14,
            "legend.fontsize": 10,
        }
    )


def select_core_biomarkers(df: pd.DataFrame) -> List[str]:
    candidates = [
        "NP1RTOT",
        "NP2PTOT",
        "NP3TOT",
        "MCATOT",
        "MSEADLG",
        "RBDSQ_TOTAL",
        "SCOPA_AUT_TOTAL",
        "QUIP_ANY_ICD",
    ]
    return [c for c in candidates if c in df.columns]


def prepare_longitudinal_frame() -> pd.DataFrame:
    long_df = pd.read_csv(CONSOLIDATED_LONG, low_memory=False)
    assignments = pd.read_csv(ASSIGNMENTS)

    merged = assignments.merge(long_df, on=["PATNO", "VISIT"], how="left")
    merged = merged[merged["VISIT"].isin(VISIT_ORDER)].copy()
    merged["VISIT"] = pd.Categorical(merged["VISIT"], categories=VISIT_ORDER, ordered=True)
    merged["Subtype"] = pd.to_numeric(merged["Subtype"], errors="coerce").astype("Int64")
    return merged


def compute_normative_scores(df: pd.DataFrame, biomarkers: List[str]) -> pd.DataFrame:
    out = df.copy()

    # Reference normative model at V04, per subtype.
    ref = out[out["VISIT"] == "V04"].copy()

    stats = (
        ref.groupby("Subtype", dropna=True)[biomarkers]
        .agg(["mean", "std"])
        .replace([np.inf, -np.inf], np.nan)
    )

    # Flatten multi-index columns: biomarker_mean / biomarker_std
    stats.columns = [f"{a}_{b}" for a, b in stats.columns]
    stats = stats.reset_index()

    out = out.merge(stats, on="Subtype", how="left")

    z_cols = []
    for b in biomarkers:
        mean_col = f"{b}_mean"
        std_col = f"{b}_std"
        z_col = f"Z_{b}"

        out[mean_col] = pd.to_numeric(out[mean_col], errors="coerce")
        out[std_col] = pd.to_numeric(out[std_col], errors="coerce").replace(0, np.nan)
        out[b] = pd.to_numeric(out[b], errors="coerce")

        out[z_col] = (out[b] - out[mean_col]) / out[std_col]
        z_cols.append(z_col)

    out["NORM_DEV_ABS_MEAN"] = out[z_cols].abs().mean(axis=1, skipna=True)
    return out


def plot_clinical_centiles(df: pd.DataFrame, biomarkers: List[str]) -> None:
    use = biomarkers[:6]
    n = len(use)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.8 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    for i, b in enumerate(use):
        ax = axes[i]
        tmp = df[["VISIT", "Subtype", b]].copy()
        tmp[b] = pd.to_numeric(tmp[b], errors="coerce")
        tmp = tmp.dropna(subset=[b, "Subtype", "VISIT"])
        if tmp.empty:
            ax.set_visible(False)
            continue

        # Median trend
        med = tmp.groupby(["Subtype", "VISIT"], observed=False)[b].median().reset_index(name="median")
        q10 = tmp.groupby(["Subtype", "VISIT"], observed=False)[b].quantile(0.10).reset_index(name="q10")
        q90 = tmp.groupby(["Subtype", "VISIT"], observed=False)[b].quantile(0.90).reset_index(name="q90")

        band = med.merge(q10, on=["Subtype", "VISIT"]).merge(q90, on=["Subtype", "VISIT"])

        for st in sorted(band["Subtype"].dropna().unique()):
            s = band[band["Subtype"] == st].sort_values("VISIT")
            ax.plot(s["VISIT"], s["median"], marker="o", linewidth=2, label=f"Subtype {int(st)}")
            ax.fill_between(s["VISIT"].astype(str), s["q10"], s["q90"], alpha=0.20)

        ax.set_title(f"{b} (median + 10-90%)")
        ax.set_xlabel("Visit")
        ax.set_ylabel("Score")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=max(2, len(labels)), frameon=True)
    fig.suptitle("Normative Clinical Centile Trajectories (Best Scenario: subscores)", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "normative_clinical_centiles_subscores.png", bbox_inches="tight")
    plt.close(fig)


def plot_normative_heatmap(df: pd.DataFrame, biomarkers: List[str]) -> None:
    z_cols = [f"Z_{b}" for b in biomarkers if f"Z_{b}" in df.columns]
    if not z_cols:
        return

    # Average absolute deviations by subtype x biomarker
    mat = df.groupby("Subtype", dropna=True)[z_cols].apply(lambda x: x.abs().mean(axis=0, skipna=True))
    mat.columns = [c.replace("Z_", "") for c in mat.columns]
    mat = mat.sort_index()

    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.heatmap(mat, cmap="mako", annot=True, fmt=".2f", cbar_kws={"label": "Mean |z-deviation|"}, ax=ax)
    ax.set_title("Normative Deviation Heatmap by Subtype (reference: V04)")
    ax.set_xlabel("Biomarker")
    ax.set_ylabel("Subtype")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "normative_deviation_heatmap_subscores.png", bbox_inches="tight")
    plt.close(fig)


def plot_deviation_distribution(df: pd.DataFrame) -> None:
    tmp = df[["VISIT", "Subtype", "NORM_DEV_ABS_MEAN"]].dropna().copy()
    if tmp.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.violinplot(
        data=tmp,
        x="VISIT",
        y="NORM_DEV_ABS_MEAN",
        hue="Subtype",
        inner="quartile",
        cut=0,
        linewidth=1,
        ax=ax,
    )
    ax.set_title("Distribution of Normative Deviation Severity")
    ax.set_xlabel("Visit")
    ax.set_ylabel("Mean absolute z-deviation")
    ax.legend(title="Subtype", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "normative_deviation_distribution_subscores.png", bbox_inches="tight")
    plt.close(fig)


def plot_imaging_profiles() -> None:
    img = pd.read_csv(IMAGING_CHAR)
    img = img[img["VISIT"].isin(VISIT_ORDER)].copy()
    img["VISIT"] = pd.Categorical(img["VISIT"], categories=VISIT_ORDER, ordered=True)

    preferred = [
        "DATSCAN_PUTAMEN_L",
        "DATSCAN_PUTAMEN_R",
        "DATSCAN_CAUDATE_L",
        "DATSCAN_CAUDATE_R",
        "GM_VOLUME",
        "Moyenne_STR_L",
    ]
    feats = [f for f in preferred if f in img.columns]
    if not feats:
        return

    n = len(feats)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.8 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    for i, feat in enumerate(feats):
        ax = axes[i]
        tmp = img[["VISIT", "Subtype", feat]].copy()
        tmp[feat] = pd.to_numeric(tmp[feat], errors="coerce")
        tmp = tmp.dropna()
        if tmp.empty:
            ax.set_visible(False)
            continue

        sns.lineplot(data=tmp, x="VISIT", y=feat, hue="Subtype", marker="o", linewidth=2.2, ax=ax)
        ax.set_title(f"{feat}")
        ax.set_xlabel("Visit")
        ax.set_ylabel("Mean value")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    for a in axes:
        lg = a.get_legend()
        if lg is not None:
            lg.remove()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=max(2, len(labels)), frameon=True)

    fig.suptitle("Imaging Profiles by Longitudinal Subtype (subscores scenario)", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "normative_imaging_profiles_subscores.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)

    setup_style()

    long_df = prepare_longitudinal_frame()
    biomarkers = select_core_biomarkers(long_df)
    if not biomarkers:
        raise RuntimeError("No expected core biomarkers found in consolidated long data.")

    scored = compute_normative_scores(long_df, biomarkers)
    scored.to_csv(CSV_DIR / "normative_scores_subscores.csv", index=False)

    plot_clinical_centiles(scored, biomarkers)
    plot_normative_heatmap(scored, biomarkers)
    plot_deviation_distribution(scored)
    plot_imaging_profiles()

    print("Normative modeling complete.")
    print(f"Biomarkers used: {biomarkers}")
    print(f"Figures saved in: {FIG_DIR}")
    print(f"Scores saved in: {CSV_DIR / 'normative_scores_subscores.csv'}")


if __name__ == "__main__":
    main()
