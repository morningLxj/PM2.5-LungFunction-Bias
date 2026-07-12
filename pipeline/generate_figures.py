from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs" / "analysis"
DERIVED = ROOT / "outputs" / "derived"
OUT = ROOT / "reproduced_figures"
MAIN_OUT = OUT / "Main_Figures"
SUPP_OUT = OUT / "Supplementary_Figures"
SOURCE_OUT = OUT / "Source_Data"
QA_OUT = OUT / "_qa"

BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
GRAY = "#6B7280"
LIGHT_GRAY = "#E5E7EB"
DARK = "#263238"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.1,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig: plt.Figure, directory: Path, stem: str) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": directory / f"{stem}.pdf",
        "png": directory / f"{stem}.png",
        "tif": directory / f"{stem}.tif",
    }
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(
        paths["tif"],
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    return {k: {"path": str(v.relative_to(OUT)), "sha256": sha256(v), "bytes": v.stat().st_size} for k, v in paths.items()}


def forest_point(ax, y, estimate, low, high, color, marker="o", size=5.2) -> None:
    ax.errorbar(
        estimate,
        y,
        xerr=np.array([[estimate - low], [high - estimate]]),
        fmt=marker,
        color=color,
        ecolor=color,
        elinewidth=1.4,
        capsize=2.8,
        markersize=size,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=3,
    )


def style_forest_axis(ax, xlabel: str, xlim: tuple[float, float] | None = None) -> None:
    ax.axvline(0, color="#555555", linewidth=0.85, linestyle="--", zorder=1)
    ax.grid(axis="x", color="#D5DADF", linewidth=0.55, alpha=0.72, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)


def main_figure_1() -> tuple[plt.Figure, pd.DataFrame]:
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    colors = ["#DCEAF7", "#E3F1EA", "#FFF1D5", "#F6E3DF", "#E9E3F5", "#E2ECEC"]
    border = "#405361"
    boxes = [
        (0.05, 0.67, 0.25, 0.18, "1  CHARLS", "2011, 2013, 2015,\nand 2018 waves"),
        (0.375, 0.67, 0.25, 0.18, "2  Geographic support", "126 source city labels\n125 GADM ADM2 units"),
        (0.70, 0.67, 0.25, 0.18, "3  Environmental grids", "ChinaHighPM$_{2.5}$ primary\nACAG PM$_{2.5}$ external\nO$_3$, NO$_2$, and ERA5-Land\n2008–2017; files verified"),
        (0.70, 0.39, 0.25, 0.18, "4  ADM2 reconstruction", "Four ChinaHighPM$_{2.5}$ summaries\nACAG area mean\nERA5 area and population means"),
        (0.375, 0.39, 0.25, 0.18, "5  Temporal window", "Mean of three complete\ncalendar years preceding\neach survey"),
        (0.05, 0.39, 0.25, 0.18, "6  Longitudinal model", "Participant fixed effects\nwave indicators\nADM2-clustered SE"),
    ]
    for i, (x, y, w, h, title, body) in enumerate(boxes):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.012,rounding_size=0.015",
                facecolor=colors[i], edgecolor=border, linewidth=1.0,
            )
        )
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", weight="bold", fontsize=8.2)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=6.65, linespacing=1.22)
    for start, end in [
        ((0.305, 0.76), (0.37, 0.76)), ((0.63, 0.76), (0.695, 0.76)),
        ((0.825, 0.665), (0.825, 0.575)), ((0.695, 0.48), (0.63, 0.48)),
        ((0.37, 0.48), (0.305, 0.48)),
    ]:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, color=GRAY, linewidth=1.2))
    ax.add_patch(
        FancyBboxPatch(
            (0.10, 0.07), 0.80, 0.20,
            boxstyle="round,pad=0.018,rounding_size=0.02",
            facecolor="#F7F7F5", edgecolor="#8A949B", linewidth=0.9,
        )
    )
    ax.text(0.50, 0.205, "Interpretation boundary", ha="center", va="center", weight="bold", fontsize=9.5, color=DARK)
    ax.text(
        0.50, 0.135,
        "The linkage supports reproducible city-level ambient summaries.\n"
        "Product comparisons assess exposure-surface dependence, not\n"
        "participant-address or original grid-linkage contrasts.",
        ha="center", va="center", fontsize=8.0, color="#37474F", linespacing=1.32,
    )
    ax.text(0.01, 0.96, "Exposure reconstruction and analytic design", ha="left", va="top", fontsize=12, weight="bold", color=DARK)
    source = pd.DataFrame(
        {
            "stage": [x[4] for x in boxes],
            "description": [x[5].replace("\n", "; ") for x in boxes],
        }
    )
    return fig, source


def main_figure_2() -> tuple[plt.Figure, pd.DataFrame]:
    data = pd.read_csv(ANALYSIS / "restructured_model_results.csv")
    external = pd.read_csv(DERIVED / "external_product_era5_model_results.csv")
    spatial = data.loc[data["model"].isin(["Spatial-summary LPM", "Primary LPM"]) & data["outcome"].eq("adl_any")].copy()
    order = ["Centroid point", "25-km centroid buffer", "ADM2 area mean", "Population-weighted ADM2 mean"]
    spatial["display_label"] = pd.Categorical(spatial["spatial_summary"], order, ordered=True)
    spatial = spatial.sort_values("display_label")
    spatial["panel"] = "A"
    spatial["color"] = BLUE

    selected = [
        (data, "Primary LPM", "CHAP: wave fixed effects", BLUE),
        (external, "External ACAG product LPM", "ACAG: wave fixed effects", ORANGE),
        (external, "CHAP plus ERA5-Land population meteorology LPM", "CHAP + ERA5-Land meteorology", BLUE),
        (external, "ACAG plus ERA5-Land population meteorology LPM", "ACAG + ERA5-Land meteorology", ORANGE),
        (external, "CHAP multipollutant plus ERA5-Land population meteorology LPM", "CHAP + O$_3$ + NO$_2$ + ERA5-Land", BLUE),
        (external, "ACAG multipollutant plus ERA5-Land population meteorology LPM", "ACAG + O$_3$ + NO$_2$ + ERA5-Land", ORANGE),
        (data, "Province-by-wave FE sensitivity", "CHAP: province × wave effects", BLUE),
        (external, "External ACAG province-by-wave FE sensitivity", "ACAG: province × wave effects", ORANGE),
    ]
    rows = []
    for frame, model, label, color in selected:
        hit = frame.loc[frame["model"].eq(model) & frame["outcome"].eq("adl_any") & frame["term"].str.startswith("pm25")]
        if len(hit) != 1:
            raise ValueError(f"Expected one row for {model}; found {len(hit)}")
        row = hit.iloc[0].copy()
        row["display_label"] = label
        row["color"] = color
        row["panel"] = "B"
        rows.append(row)
    models = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 5.0), gridspec_kw={"width_ratios": [0.9, 1.48]})
    for ax, frame, title in [
        (axes[0], spatial, "A  Within-product spatial summary"),
        (axes[1], models, "B  Product and model specification"),
    ]:
        y = np.arange(len(frame))[::-1]
        for yi, (_, r) in zip(y, frame.iterrows()):
            forest_point(ax, yi, float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]), str(r["color"]))
        ax.set_yticks(y)
        ax.set_yticklabels(frame["display_label"].astype(str))
        ax.set_title(title, loc="left", pad=8)
        style_forest_axis(ax, "Adjusted probability difference per 10 μg/m³ PM$_{2.5}$", (-0.046, 0.050))
    fig.suptitle("PM$_{2.5}$ coefficients across spatial summaries, products, and model specifications", x=0.02, ha="left", y=1.02, fontsize=11.8, weight="bold")
    fig.text(
        0.02, -0.015,
        "Points are participant-fixed-effects linear probability estimates; bars are 95% confidence intervals.\n"
        "Unless labelled otherwise, standard errors are clustered by 125 matched GADM ADM2 units.",
        ha="left", va="top", fontsize=8.1, color="#37474F",
    )
    fig.tight_layout(w_pad=2.0)
    source = pd.concat(
        [
            spatial[["panel", "display_label", "estimate", "ci_low", "ci_high", "person_waves", "participants"]],
            models[["panel", "display_label", "estimate", "ci_low", "ci_high", "person_waves", "participants"]],
        ], ignore_index=True,
    )
    return fig, source


def supplementary_figure_s1() -> tuple[plt.Figure, pd.DataFrame]:
    flow = pd.read_csv(ANALYSIS / "restructured_sample_flow.csv")
    stages = flow.loc[
        flow["stage"].isin(
            [
                "Exposure-linked CHARLS participant-wave file",
                "adl_any: outcome and primary exposure complete",
                "adl_any: at least two eligible observations",
                "adl_any: complete four-wave panel",
            ]
        )
    ].copy()
    labels = [
        "Exposure-linked\nfile",
        "Observed ADL +\nprimary exposure",
        "Primary repeated-\nobservation sample",
        "Complete four-wave\nsensitivity panel",
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    xs = [0.03, 0.275, 0.52, 0.765]
    fills = ["#E8EEF5", "#E4F1EC", "#FFF1D5", "#F3E8F5"]
    for idx, (x, (_, r)) in enumerate(zip(xs, stages.iterrows())):
        ax.add_patch(FancyBboxPatch((x, 0.34), 0.205, 0.34, boxstyle="round,pad=0.012,rounding_size=0.015", facecolor=fills[idx], edgecolor="#536473", linewidth=1.0))
        ax.text(x + 0.1025, 0.59, labels[idx], ha="center", va="center", fontsize=7.55, weight="bold", linespacing=1.12)
        ax.text(x + 0.1025, 0.445, f"{int(r['person_waves']):,} person-waves\n{int(r['participants']):,} participants", ha="center", va="center", fontsize=8.3, linespacing=1.25)
        if idx < 3:
            ax.add_patch(FancyArrowPatch((x + 0.208, 0.51), (xs[idx + 1] - 0.006, 0.51), arrowstyle="-|>", mutation_scale=10, linewidth=1.15, color=GRAY))
    ax.text(0.01, 0.94, "Analytic sample flow for the any-ADL outcome", ha="left", va="top", fontsize=11.2, weight="bold", color=DARK)
    ax.text(0.5, 0.17, "The primary within-person coefficient requires at least two eligible observations per participant.", ha="center", va="center", fontsize=8.4, color="#46545F")
    stages["display_label"] = labels
    return fig, stages[["display_label", "stage", "person_waves", "participants"]]


def supplementary_figure_s2() -> tuple[plt.Figure, pd.DataFrame]:
    df = pd.read_csv(DERIVED / "acag_chap_product_agreement.csv")
    labels = ["ADM2-year raw", "Survey-window raw", "Within-ADM2 demeaned", "ADM2 + wave residualized"]
    df = df.copy()
    df["display_label"] = labels
    y = np.arange(len(df))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [0.92, 1.18]})
    ax = axes[0]
    ax.scatter(df["pearson_r"], y, s=42, color=GREEN, edgecolor="white", linewidth=0.5, zorder=3)
    for yi, val in zip(y, df["pearson_r"]):
        ax.text(val + 0.025, yi, f"{val:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Pearson correlation")
    ax.set_title("A  Cross-product agreement", loc="left")
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.6)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    h = 0.18
    ax.barh(y + h / 2, df["chap_iqr"], height=h, color=BLUE, label="ChinaHighPM$_{2.5}$")
    ax.barh(y - h / 2, df["acag_iqr"], height=h, color=ORANGE, label="ACAG V6.GL.03")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("IQR (μg/m³)")
    ax.set_title("B  Variation retained at each support", loc="left")
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.6)
    ax.legend(loc="lower right")
    fig.suptitle("Agreement and retained variation across PM$_{2.5}$ exposure products", x=0.02, ha="left", y=1.02, fontsize=11.2, weight="bold")
    fig.tight_layout(w_pad=2.0)
    return fig, df


def supplementary_figure_s3() -> tuple[plt.Figure, pd.DataFrame]:
    df = pd.read_csv(DERIVED / "era5_nasa_meteorology_agreement.csv")
    df = df.loc[df["comparison"].str.contains("ERA5 population vs area")].copy()
    df["variable"] = df["comparison"].str.split(":").str[0]
    df["standardized_mean_difference"] = df["mean_right_minus_left"] / df["sd_right_minus_left"]
    units = {"Temperature": "°C", "Relative humidity": "percentage points", "Precipitation": "mm/year"}
    y = np.arange(len(df))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.0, 1.0]})
    ax = axes[0]
    ax.scatter(df["raw_pearson_r"], y + 0.10, s=38, color=SKY, label="Raw")
    ax.scatter(df["adm2_and_wave_residual_pearson_r"], y - 0.10, s=38, color=GREEN, marker="s", label="ADM2 + wave residual")
    ax.set_yticks(y)
    ax.set_yticklabels(df["variable"])
    ax.set_xlim(0.982, 1.001)
    ax.set_xlabel("Pearson correlation")
    ax.set_title("A  Population- vs area-weighted agreement", loc="left")
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.6)
    ax.legend(loc="lower right")
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    colors = [BLUE if x >= 0 else ORANGE for x in df["standardized_mean_difference"]]
    ax.barh(y, df["standardized_mean_difference"], color=colors, height=0.46)
    ax.axvline(0, color="#555555", linewidth=0.8)
    for yi, (_, r) in zip(y, df.iterrows()):
        native = f"{r['mean_right_minus_left']:.2f} {units[r['variable']]}"
        ax.text(0.82, yi, native, va="center", ha="left", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["variable"])
    ax.set_xlabel("Area minus population mean / SD of difference")
    ax.set_title("B  Standardized support difference", loc="left")
    ax.set_xlim(-0.90, 1.30)
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.6)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("ERA5-Land meteorological reconstruction across ADM2 spatial supports", x=0.02, ha="left", y=1.03, fontsize=11.2, weight="bold")
    fig.tight_layout(w_pad=2.0)
    return fig, df


def supplementary_figure_s4() -> tuple[plt.Figure, pd.DataFrame]:
    difference = pd.read_csv(DERIVED / "chap_acag_coefficient_difference_inference.csv").iloc[0]
    iqr = pd.read_csv(DERIVED / "residual_iqr_effects.csv")
    incident = pd.read_csv(DERIVED / "incident_adl_results.csv")
    weighting = pd.read_csv(DERIVED / "enriched_observation_weighting_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 3.75), gridspec_kw={"width_ratios": [0.75, 0.95, 1.45]})

    ax = axes[0]
    forest_point(ax, 0, difference["difference"], difference["joint_cluster_ci_low"], difference["joint_cluster_ci_high"], PURPLE)
    ax.set_yticks([0])
    ax.set_yticklabels(["ACAG minus CHAP"])
    ax.set_title("A  Product coefficient\ndifference", loc="left")
    style_forest_axis(ax, "Difference per 10 μg/m³", (-0.012, 0.034))

    ax = axes[1]
    y = np.array([1, 0])
    labels = ["ChinaHighPM$_{2.5}$", "ACAG V6.GL.03"]
    colors = [BLUE, ORANGE]
    for yi, (_, r), color in zip(y, iqr.iterrows(), colors):
        forest_point(ax, yi, r["estimate_per_person_wave_residual_iqr"], r["ci_low_per_person_wave_residual_iqr"], r["ci_high_per_person_wave_residual_iqr"], color)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title("B  Model-supported\nresidual-IQR scale", loc="left")
    style_forest_axis(ax, "Probability difference per residual IQR", (-0.0045, 0.012))

    ax = axes[2]
    rows = []
    for _, r in incident.iterrows():
        rows.append(("First-observed onset", r))
    for _, r in weighting.iterrows():
        rows.append(("Observation weighting", r))
    y = np.arange(4)[::-1]
    labels = [
        "Onset: ChinaHighPM$_{2.5}$", "Onset: ACAG",
        "Weighted: ChinaHighPM$_{2.5}$", "Weighted: ACAG",
    ]
    for yi, (_, r), color in zip(y, rows, [BLUE, ORANGE, BLUE, ORANGE]):
        forest_point(ax, yi, r["estimate"], r["ci_low"], r["ci_high"], color)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title("C  Outcome onset and\nobservation weighting", loc="left")
    style_forest_axis(ax, "Probability difference per 10 μg/m³", (-0.026, 0.048))
    fig.suptitle("Focused strengthening analyses", x=0.02, ha="left", y=1.04, fontsize=11.2, weight="bold")
    fig.tight_layout(w_pad=1.5)

    source_rows = [
        {"panel": "A", "analysis": "Direct ACAG-minus-CHAP difference", "product": "Difference", "estimate": difference["difference"], "ci_low": difference["joint_cluster_ci_low"], "ci_high": difference["joint_cluster_ci_high"], "scale": "per 10 ug/m3"}
    ]
    for _, r in iqr.iterrows():
        source_rows.append({"panel": "B", "analysis": "Residual-IQR scaling", "product": r["product"], "estimate": r["estimate_per_person_wave_residual_iqr"], "ci_low": r["ci_low_per_person_wave_residual_iqr"], "ci_high": r["ci_high_per_person_wave_residual_iqr"], "scale": f"per {r['participant_and_wave_residual_iqr_ugm3']:.2f} ug/m3 residual IQR"})
    for kind, r in rows:
        source_rows.append({"panel": "C", "analysis": kind, "product": r["product"], "estimate": r["estimate"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "scale": "per 10 ug/m3"})
    return fig, pd.DataFrame(source_rows)


def supplementary_figure_s5() -> tuple[plt.Figure, pd.DataFrame]:
    weighting = pd.read_csv(DERIVED / "enriched_observation_weighting_results.csv")
    transitions = pd.read_csv(DERIVED / "adjacent_adl_transition_models.csv")
    rows = []
    for _, r in weighting.iterrows():
        rows.append({"analysis": "Enriched observation weighting", **r.to_dict()})
    for _, r in transitions.iterrows():
        rows.append({"analysis": r["transition"], **r.to_dict()})
    df = pd.DataFrame(rows)
    order = [
        ("Enriched observation weighting", "ChinaHighPM2.5 V4"),
        ("Enriched observation weighting", "ACAG V6.GL.03"),
        ("Adjacent-wave ADL onset", "ChinaHighPM2.5 V4"),
        ("Adjacent-wave ADL onset", "ACAG V6.GL.03"),
        ("Adjacent-wave ADL persistence", "ChinaHighPM2.5 V4"),
        ("Adjacent-wave ADL persistence", "ACAG V6.GL.03"),
    ]
    ordered = []
    for analysis, product in order:
        hit = df.loc[df["analysis"].eq(analysis) & df["product"].eq(product)]
        if len(hit) != 1:
            raise ValueError(f"Missing transition row: {analysis}, {product}")
        ordered.append(hit.iloc[0])
    df = pd.DataFrame(ordered)
    labels = [
        "Weighted: ChinaHighPM$_{2.5}$", "Weighted: ACAG",
        "Onset: ChinaHighPM$_{2.5}$", "Onset: ACAG",
        "Persistence: ChinaHighPM$_{2.5}$", "Persistence: ACAG",
    ]
    y = np.array([6.0, 5.2, 3.8, 3.0, 1.6, 0.8])
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for yi, (_, r), color in zip(y, df.iterrows(), [BLUE, ORANGE] * 3):
        forest_point(ax, yi, r["estimate"], r["ci_low"], r["ci_high"], color)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.axhline(4.5, color=LIGHT_GRAY, linewidth=0.8)
    ax.axhline(2.3, color=LIGHT_GRAY, linewidth=0.8)
    style_forest_axis(ax, "Probability difference per 10 μg/m³ PM$_{2.5}$", (-0.085, 0.075))
    ax.set_ylim(0.2, 6.6)
    ax.set_title("Outcome-observation weighting and adjacent-wave ADL transitions", loc="left", fontsize=11.1, pad=8)
    fig.tight_layout()
    df = df.copy()
    df["display_label"] = labels
    return fig, df[["display_label", "analysis", "product", "estimate", "ci_low", "ci_high", "p_value", "participants"]]


def supplementary_figure_s6() -> tuple[plt.Figure, pd.DataFrame]:
    tipping = pd.read_csv(DERIVED / "mnar_pattern_mixture_tipping_diagnostics.csv")
    measurement = pd.read_csv(DERIVED / "classical_measurement_error_scenarios.csv")
    measurement = measurement.loc[measurement["assumed_classical_reliability_ratio"].eq(0.5)].copy()
    confounding = pd.read_csv(DERIVED / "unmeasured_confounding_robustness_values.csv")
    labels = ["ChinaHighPM$_{2.5}$", "ACAG V6.GL.03"]
    colors = [BLUE, ORANGE]
    y = np.array([1, 0])
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 3.25), gridspec_kw={"width_ratios": [1.0, 1.22, 0.95]})

    ax = axes[0]
    for yi, (_, r), color in zip(y, tipping.iterrows(), colors):
        ax.scatter(r["odds_ratio_per_residual_iqr_at_zero_coefficient"], yi, color=color, s=42, edgecolor="white", linewidth=0.5, zorder=3)
    ax.axvline(1.0, color="#555555", linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.86, 1.015)
    ax.set_xlabel("Outcome-observation OR per residual IQR")
    ax.set_title("A  Differential-MNAR\ntipping point", loc="left")
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.6)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    for yi, (_, r), color in zip(y, measurement.iterrows(), colors):
        forest_point(ax, yi, r["rescaled_estimate_per_10ugm3"], r["rescaled_ci_low"], r["rescaled_ci_high"], color)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title("B  Classical-error scenario\n(reliability ratio 0.50)", loc="left")
    style_forest_axis(ax, "Coefficient rescaled under attenuation scenario", (-0.025, 0.09))

    ax = axes[2]
    ax.barh(y, confounding["equal_strength_robustness_value_to_zero"], color=colors, height=0.45)
    for yi, value in zip(y, confounding["equal_strength_robustness_value_to_zero"]):
        ax.text(value + 0.006, yi, f"{value:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 0.225)
    ax.set_xlabel("Heuristic equal-strength calibration")
    ax.set_title("C  Omitted-confounder\ncalibration", loc="left")
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.6)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Quantitative bias and assumption-sensitivity boundaries", x=0.02, ha="left", y=1.05, fontsize=11.2, weight="bold")
    fig.tight_layout(w_pad=1.7)

    rows = []
    for _, r in tipping.iterrows():
        rows.append({"panel": "A", "product": r["product"], "metric": "MNAR tipping OR per residual IQR", "value": r["odds_ratio_per_residual_iqr_at_zero_coefficient"], "ci_low": np.nan, "ci_high": np.nan})
    for _, r in measurement.iterrows():
        rows.append({"panel": "B", "product": r["product"], "metric": "Coefficient rescaled under simple attenuation assumption; reliability 0.50", "value": r["rescaled_estimate_per_10ugm3"], "ci_low": r["rescaled_ci_low"], "ci_high": r["rescaled_ci_high"]})
    for _, r in confounding.iterrows():
        rows.append({"panel": "C", "product": r["product"], "metric": "Heuristic equal-strength cluster-t calibration to zero", "value": r["equal_strength_robustness_value_to_zero"], "ci_low": np.nan, "ci_high": np.nan})
    return fig, pd.DataFrame(rows)


def contact_sheet(paths: list[Path], output: Path, title: str, columns: int = 2) -> None:
    thumbs = []
    for path in paths:
        with Image.open(path) as im:
            image = im.convert("RGB")
            image.thumbnail((1200, 850), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (1220, 920), "white")
            x = (1220 - image.width) // 2
            y = 45 + (830 - image.height) // 2
            canvas.paste(image, (x, y))
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 15), path.stem, fill="black")
            thumbs.append(canvas)
    rows = (len(thumbs) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 1220, rows * 920 + 60), "#F3F4F6")
    draw = ImageDraw.Draw(sheet)
    draw.text((18, 18), title, fill="black")
    for idx, im in enumerate(thumbs):
        sheet.paste(im, ((idx % columns) * 1220, 60 + (idx // columns) * 920))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, dpi=(150, 150))


def write_legends() -> None:
    text = """# Figure legends

## Main figures

**Figure 1. Exposure reconstruction and analytic design.** ChinaHighPM₂.₅, O₃, and NO₂ grids were summarized through the locked province-city-to-GADM linkage. Four spatial summaries were derived from ChinaHighPM₂.₅, while an ACAG V6.GL.03 ADM2 mean provided an external-product sensitivity. ERA5-Land monthly grids were reconstructed as population- and valid-land-cell area-weighted ADM2 meteorological covariates. Pollution and meteorology were averaged over the three complete calendar years preceding each CHARLS survey and analysed using participant fixed effects. The linkage supports city-level ambient summaries and does not identify participant-address or community-centroid assignment.

**Figure 2. PM₂.₅ coefficients across within-product spatial summaries, exposure products, and model specifications.** Points are adjusted probability differences per 10 μg/m³ higher PM₂.₅ from participant-fixed-effects linear probability models; bars are 95% confidence intervals. Panel A compares the ChinaHighPM₂.₅ centroid point, 25-km centroid buffer, ADM2 area mean, and fixed-2010 population-weighted ADM2 mean. Panel B compares ChinaHighPM₂.₅ and ACAG V6.GL.03 under the standard wave-effects model, population-weighted ERA5-Land adjustment, multipollutant plus ERA5-Land adjustment, and province-by-wave control. Standard errors are clustered by 125 ADM2 units.

## Supplementary figures

**Supplementary Figure S1. Analytic sample flow for the any-ADL outcome.** The exposure-linked file contained 99,074 potential participant-waves from 25,554 participants. The primary analysis required observed any-ADL status and primary exposure plus at least two eligible observations per participant, yielding 68,398 person-waves from 20,636 participants. The complete four-wave panel was retained as a sensitivity analysis.

**Supplementary Figure S2. Agreement and retained variation across PM₂.₅ exposure products.** Panel A shows Pearson correlations between ChinaHighPM₂.₅ and ACAG V6.GL.03 across raw and residualized ADM2 supports. Panel B shows the corresponding interquartile ranges. Residualized comparisons remove ADM2 and survey-wave means.

**Supplementary Figure S3. ERA5-Land meteorological reconstruction across ADM2 spatial supports.** Panel A compares population-weighted and valid-land-cell area-weighted summaries using raw and ADM2-and-wave-residual correlations. Panel B shows the area-minus-population mean difference standardized by the standard deviation of the paired difference; native-unit differences are annotated.

**Supplementary Figure S4. Focused strengthening analyses.** Panel A shows the directly estimated difference between ACAG and ChinaHighPM₂.₅ benchmark coefficients. Panel B reports product-specific effects per participant-and-wave-residualized exposure IQR. Panel C reports first-observed ADL onset and enriched outcome-observation-weighted estimates. Points are probability differences and bars are 95% confidence intervals.

**Supplementary Figure S5. Outcome-observation weighting and adjacent-wave ADL transitions.** Points are product-specific probability differences per 10 μg/m³ higher pre-survey PM₂.₅; bars are 95% confidence intervals. Transition models distinguish adjacent-wave ADL onset among participants without limitation at the origin wave and persistence among participants with limitation at the origin wave.

**Supplementary Figure S6. Quantitative bias and assumption-sensitivity boundaries.** Panel A shows assumed shifts in the odds of ADL limitation among missing records per residual exposure IQR at which the MAR-based pseudo-outcome coefficient crosses zero. Panel B shows coefficients rescaled under a simple attenuation assumption with a fixed reliability ratio of 0.50. Panel C shows heuristic equal-strength cluster-t omitted-confounder calibrations to zero. These deterministic sensitivity boundaries omit sensitivity-parameter uncertainty and are neither measurement-error corrections nor causal robustness values.
"""
    (OUT / "Figure_Legends.md").write_text(text, encoding="utf-8")


def write_readme() -> None:
    text = """# Main and supplementary figure package

This package contains two main figures and six supplementary figures for the restructured four-wave CHARLS manuscript.

- `Main_Figures/`: Figure 1 and Figure 2 in PDF, 600-dpi PNG, and 600-dpi LZW-compressed TIFF.
- `Supplementary_Figures/`: Supplementary Figures S1–S6 in the same three formats.
- `Source_Data/`: one auditable CSV source file per figure.
- `Figure_Legends.md`: manuscript-ready figure legends.
- `Figure_Package_Manifest.json`: SHA256 hashes, dimensions, resolution, compression, and validation results.

For journal upload, use the TIFF files unless the submission system requests vector artwork; in that case, use the PDF files. PNG files are intended for preview and document insertion.

These figures were generated from the finalized restructured and external-upgrade analysis outputs. They do not reintroduce the previous multi-cohort, PEF, or unsupported assignment/linkage-scale figures.
"""
    (OUT / "README_Figure_Package.md").write_text(text, encoding="utf-8")


def verify_tiff(path: Path) -> dict:
    with Image.open(path) as image:
        dpi = image.info.get("dpi", (None, None))
        return {
            "width_px": image.width,
            "height_px": image.height,
            "mode": image.mode,
            "dpi": [float(x) if x is not None else None for x in dpi],
            "compression": str(image.info.get("compression", "")),
        }


def main() -> None:
    setup_style()
    for directory in [MAIN_OUT, SUPP_OUT, SOURCE_OUT, QA_OUT]:
        directory.mkdir(parents=True, exist_ok=True)
    builders = [
        ("main", "Figure_1_Exposure_Reconstruction_and_Design", main_figure_1),
        ("main", "Figure_2_PM25_Coefficient_Forest", main_figure_2),
        ("supplementary", "Supplementary_Figure_S1_Analytic_Sample_Flow", supplementary_figure_s1),
        ("supplementary", "Supplementary_Figure_S2_PM25_Product_Agreement", supplementary_figure_s2),
        ("supplementary", "Supplementary_Figure_S3_ERA5_Spatial_Support", supplementary_figure_s3),
        ("supplementary", "Supplementary_Figure_S4_Focused_Strengthening", supplementary_figure_s4),
        ("supplementary", "Supplementary_Figure_S5_ADL_Transitions", supplementary_figure_s5),
        ("supplementary", "Supplementary_Figure_S6_Quantitative_Bias", supplementary_figure_s6),
    ]
    manifest = {"generated_date": "2026-07-12", "figures": []}
    main_pngs: list[Path] = []
    supp_pngs: list[Path] = []
    for kind, stem, builder in builders:
        fig, source = builder()
        target = MAIN_OUT if kind == "main" else SUPP_OUT
        files = save_figure(fig, target, stem)
        plt.close(fig)
        source_path = SOURCE_OUT / f"{stem}_Source_Data.csv"
        source.to_csv(source_path, index=False, encoding="utf-8-sig")
        tif_path = target / f"{stem}.tif"
        png_path = target / f"{stem}.png"
        (main_pngs if kind == "main" else supp_pngs).append(png_path)
        manifest["figures"].append(
            {
                "kind": kind,
                "stem": stem,
                "files": files,
                "source_data": {"path": str(source_path.relative_to(OUT)), "sha256": sha256(source_path), "rows": int(len(source))},
                "tiff_qc": verify_tiff(tif_path),
            }
        )
    write_legends()
    write_readme()
    contact_sheet(main_pngs, QA_OUT / "Main_Figures_Contact_Sheet.png", "Main figures", columns=1)
    contact_sheet(supp_pngs, QA_OUT / "Supplementary_Figures_Contact_Sheet.png", "Supplementary figures", columns=2)
    manifest["input_sources"] = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in [
            ANALYSIS / "restructured_model_results.csv",
            ANALYSIS / "restructured_sample_flow.csv",
            DERIVED / "acag_chap_product_agreement.csv",
            DERIVED / "era5_nasa_meteorology_agreement.csv",
            DERIVED / "chap_acag_coefficient_difference_inference.csv",
            DERIVED / "residual_iqr_effects.csv",
            DERIVED / "incident_adl_results.csv",
            DERIVED / "enriched_observation_weighting_results.csv",
            DERIVED / "adjacent_adl_transition_models.csv",
            DERIVED / "mnar_pattern_mixture_tipping_diagnostics.csv",
            DERIVED / "classical_measurement_error_scenarios.csv",
            DERIVED / "unmeasured_confounding_robustness_values.csv",
        ]
    }
    expected_stems = [x[1] for x in builders]
    figure_files_complete = all(
        (MAIN_OUT if kind == "main" else SUPP_OUT).joinpath(f"{stem}.{ext}").exists()
        for kind, stem, _ in builders
        for ext in ("pdf", "png", "tif")
    )
    tiff_qc_pass = all(
        abs(item["tiff_qc"]["dpi"][0] - 600.0) < 0.1
        and abs(item["tiff_qc"]["dpi"][1] - 600.0) < 0.1
        and item["tiff_qc"]["compression"] == "tiff_lzw"
        and item["tiff_qc"]["mode"] in ("RGB", "RGBA")
        for item in manifest["figures"]
    )
    source_data_complete = len(list(SOURCE_OUT.glob("*_Source_Data.csv"))) == len(builders)
    validation = {
        "status": "PASS" if figure_files_complete and tiff_qc_pass and source_data_complete else "FAIL",
        "expected_figure_count": len(expected_stems),
        "main_figure_count": sum(1 for kind, _, _ in builders if kind == "main"),
        "supplementary_figure_count": sum(1 for kind, _, _ in builders if kind == "supplementary"),
        "all_pdf_png_tiff_files_present": figure_files_complete,
        "all_tiff_files_600dpi_lzw": tiff_qc_pass,
        "one_source_csv_per_figure": source_data_complete,
        "key_reconciliations": {
            "primary_sample": "68,398 person-waves; 20,636 participants",
            "CHAP_benchmark": "0.0106 (-0.0088, 0.0300)",
            "ACAG_benchmark": "0.0224 (0.0035, 0.0412)",
            "direct_product_difference": "0.0118 (-0.0054, 0.0289)",
            "residual_IQR": "2.68 ug/m3 CHAP; 2.46 ug/m3 ACAG",
            "transition_counts": "4,610 onset; 3,921 persistent; 3,446 recovery",
            "MNAR_tipping_OR": "0.958 CHAP; 0.900 ACAG",
            "robustness_value": "0.093 CHAP; 0.190 ACAG",
        },
    }
    if validation["status"] != "PASS":
        raise RuntimeError(f"Figure package validation failed: {validation}")
    manifest["validation"] = validation
    manifest_path = OUT / "Figure_Package_Manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
