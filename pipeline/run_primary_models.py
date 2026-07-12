from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logsumexp
from statsmodels.discrete.conditional_models import ConditionalLogit


ROOT = Path(__file__).resolve().parents[1]
INPUT = (
    ROOT
    / "EXTERNAL_DATA_UPGRADE_20260711"
    / "derived"
    / "charls_multipollutant_analysis_upgrade.csv"
)
OUT = ROOT / "CHARLS_MULTIPOLLUTANT_RESTRUCTURED_20260711" / "analysis"

PM = {
    "Centroid point": "pm25_point_presurvey_ma3_10",
    "25-km centroid buffer": "pm25_buffer25km_presurvey_ma3_10",
    "ADM2 area mean": "pm25_adm2_mean_presurvey_ma3_10",
    "Population-weighted ADM2 mean": "pm25_population_weighted_presurvey_ma3_10",
}
O3_ADM2 = "o3_adm2_mean_presurvey_ma3_10"
NO2_ADM2 = "no2_adm2_mean_presurvey_ma3_10"
MET = [
    "temperature_2m_c_presurvey_ma3",
    "relative_humidity_2m_pct_presurvey_ma3",
    "precipitation_corrected_mm_presurvey_ma3",
]


def load_data() -> pd.DataFrame:
    x = pd.read_csv(INPUT, low_memory=False)
    x["age"] = pd.to_numeric(x["age"], errors="coerce")
    for source in [
        "pm25_point_presurvey_ma3",
        "pm25_buffer25km_presurvey_ma3",
        "pm25_adm2_mean_presurvey_ma3",
        "pm25_population_weighted_presurvey_ma3",
        "o3_adm2_mean_presurvey_ma3",
        "no2_adm2_mean_presurvey_ma3",
    ]:
        x[f"{source}_10"] = pd.to_numeric(x[source], errors="coerce") / 10.0
    if x.groupby("ID")["city_cluster"].nunique().max() != 1:
        raise RuntimeError("Participants are not nested within ADM2 units")
    return x


def within(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return data[columns] - data.groupby("ID")[columns].transform("mean")


def full_rank_columns(design: pd.DataFrame, protected: list[str]) -> tuple[list[str], list[str]]:
    if np.linalg.matrix_rank(design.to_numpy(dtype=float)) == design.shape[1]:
        return list(design.columns), []
    keep: list[str] = []
    rank = 0
    ordered = protected + [c for c in design.columns if c not in protected]
    for column in ordered:
        candidate = design[keep + [column]].to_numpy(dtype=float)
        new_rank = int(np.linalg.matrix_rank(candidate))
        if new_rank > rank:
            keep.append(column)
            rank = new_rank
    return keep, [c for c in design.columns if c not in keep]


def prepare_repeated(
    data: pd.DataFrame,
    outcome: str,
    needed: list[str],
    balanced: bool = False,
) -> pd.DataFrame:
    x = data.dropna(subset=["ID", "city_cluster", "wave", outcome] + needed).copy()
    x = x.sort_values(["ID", "wave"])
    sizes = x.groupby("ID").size()
    minimum = 4 if balanced else 2
    eligible = sizes[sizes >= minimum].index
    x = x.loc[x["ID"].isin(eligible)].copy()
    if balanced:
        wave_count = x.groupby("ID")["wave"].nunique()
        x = x.loc[x["ID"].isin(wave_count[wave_count == 4].index)].copy()
    return x


def fit_linear_fe(
    data: pd.DataFrame,
    outcome: str,
    exposures: list[str],
    temporal: str,
    model_label: str,
    spatial_summary: str,
    add_meteorology: bool = False,
    additional_covariates: list[str] | None = None,
    balanced: bool = False,
    effect_measure: str = "Probability difference",
    cluster_col: str = "city_cluster",
    cluster_level: str = "ADM2",
) -> tuple[list[dict[str, object]], dict[str, object]]:
    continuous = exposures.copy()
    if temporal in {"age", "age+wave"}:
        continuous.append("age")
    if additional_covariates is not None:
        continuous.extend(additional_covariates)
    elif add_meteorology:
        continuous.extend(MET)
    required = continuous.copy()
    if temporal == "wave+baseline-age-group":
        required.append("age")
    x = prepare_repeated(data, outcome, required, balanced=balanced)
    transformed = within(x, [outcome] + continuous)
    y = transformed[outcome]
    design = transformed[continuous].copy()
    wave_specs = {
        "wave",
        "age+wave",
        "wave+baseline-age-group",
        "wave+province-wave",
        "wave+province-trend",
        "wave+city-trend",
    }
    if temporal in wave_specs:
        wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", dtype=float)
        wave_dm = wave - wave.groupby(x["ID"]).transform("mean")
        wave_dm = wave_dm.iloc[:, :-1]
        design = pd.concat([design, wave_dm], axis=1)
    if temporal == "wave+baseline-age-group":
        baseline_age = x.groupby("ID")["age"].transform("first")
        age_group = pd.cut(
            baseline_age,
            bins=[-np.inf, 59, 69, np.inf],
            labels=["lt60", "60to69", "ge70"],
        )
        interactions = {}
        for group in ["60to69", "ge70"]:
            indicator = age_group.astype(str).eq(group).astype(float)
            for column in wave_dm.columns:
                raw = wave[column] * indicator
                interactions[f"{column}_x_age_{group}"] = raw - raw.groupby(x["ID"]).transform("mean")
        design = pd.concat([design, pd.DataFrame(interactions, index=x.index)], axis=1)
    elif temporal == "wave+province-wave":
        provinces = sorted(x["province"].dropna().unique())
        interactions = {}
        for province in provinces[1:]:
            indicator = x["province"].eq(province).astype(float)
            for column in wave_dm.columns:
                raw = wave[column] * indicator
                interactions[f"{column}_x_province_{province}"] = raw - raw.groupby(x["ID"]).transform("mean")
        design = pd.concat([design, pd.DataFrame(interactions, index=x.index)], axis=1)
    elif temporal in {"wave+province-trend", "wave+city-trend"}:
        group_col = "province" if temporal == "wave+province-trend" else "city_cluster"
        groups = sorted(x[group_col].dropna().unique())
        interactions = {}
        # Use actual survey year because the final interval (2015-2018) is
        # longer than the preceding two-year intervals.
        time = pd.to_numeric(x["survey_year"], errors="coerce").astype(float)
        for group in groups[1:]:
            raw = time * x[group_col].eq(group).astype(float)
            interactions[f"trend_x_{group_col}_{group}"] = raw - raw.groupby(x["ID"]).transform("mean")
        design = pd.concat([design, pd.DataFrame(interactions, index=x.index)], axis=1)
    keep, dropped = full_rank_columns(design, protected=exposures)
    fitted = sm.OLS(y, design[keep]).fit(
        cov_type="cluster",
        cov_kwds={"groups": x[cluster_col], "use_correction": True},
        use_t=True,
    )
    within_fit = fitted.predict(design[keep])
    reconstructed = x.groupby("ID")[outcome].transform("mean").to_numpy() + within_fit
    diagnostics = {
        "model": model_label,
        "outcome": outcome,
        "temporal_specification": temporal,
        "person_waves": int(len(x)),
        "participants": int(x["ID"].nunique()),
        "adm2_clusters": int(x["city_cluster"].nunique()),
        "cluster_level": cluster_level,
        "inference_clusters": int(x[cluster_col].nunique()),
        "rank": int(np.linalg.matrix_rank(design[keep].to_numpy(dtype=float))),
        "columns_retained": "; ".join(keep),
        "columns_dropped_collinear": "; ".join(dropped),
        "fitted_min": float(np.min(reconstructed)),
        "fitted_max": float(np.max(reconstructed)),
        "fitted_outside_0_1_pct": float(100 * np.mean((reconstructed < 0) | (reconstructed > 1))),
    }
    rows = []
    for exposure in exposures:
        ci = fitted.conf_int().loc[exposure]
        rows.append(
            {
                "model": model_label,
                "outcome": outcome,
                "spatial_summary": spatial_summary,
                "temporal_specification": temporal,
                "term": exposure,
                "effect_measure": effect_measure,
                "estimate": float(fitted.params[exposure]),
                "ci_low": float(ci.iloc[0]),
                "ci_high": float(ci.iloc[1]),
                "p_value": float(fitted.pvalues[exposure]),
                "person_waves": int(len(x)),
                "participants": int(x["ID"].nunique()),
                "adm2_clusters": int(x["city_cluster"].nunique()),
                "cluster_level": cluster_level,
                "inference_clusters": int(x[cluster_col].nunique()),
                "balanced_four_wave": bool(balanced),
            }
        )
    return rows, diagnostics


def cluster_sandwich(
    hessian: np.ndarray,
    scores: np.ndarray,
    clusters: np.ndarray,
) -> np.ndarray:
    bread = np.linalg.pinv(-hessian)
    score_frame = pd.DataFrame(scores)
    score_frame["cluster"] = clusters
    cluster_scores = score_frame.groupby("cluster").sum().drop(columns=[]).to_numpy()
    meat = cluster_scores.T @ cluster_scores
    g = cluster_scores.shape[0]
    correction = g / (g - 1) if g > 1 else 1.0
    return correction * bread @ meat @ bread


def conditional_design(x: pd.DataFrame, exposures: list[str]) -> pd.DataFrame:
    wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", dtype=float)
    if wave.shape[1] > 1:
        wave = wave.iloc[:, 1:]
    return pd.concat([x[exposures].reset_index(drop=True), wave.reset_index(drop=True)], axis=1)


def fit_conditional_logit(
    data: pd.DataFrame,
    outcome: str,
    exposure: str,
    spatial_summary: str = "ADM2 area mean",
    model_label: str = "Conditional logistic FE; wave indicators",
) -> dict[str, object]:
    x = prepare_repeated(data, outcome, [exposure])
    variation = x.groupby("ID")[outcome].agg(["min", "max"])
    switchers = variation.index[variation["min"] != variation["max"]]
    x = x.loc[x["ID"].isin(switchers)].copy().sort_values(["ID", "wave"]).reset_index(drop=True)
    exog = conditional_design(x, [exposure])
    model = ConditionalLogit(x[outcome].to_numpy(), exog.to_numpy(), groups=x["ID"].to_numpy())
    result = model.fit(method="BFGS", maxiter=300, disp=False)
    participant_ids = list(dict.fromkeys(x["ID"].tolist()))
    cluster_by_participant = x.groupby("ID", sort=False)["city_cluster"].first()
    scores = np.vstack([model.score_grp(i, result.params) for i in range(model._n_groups)])
    clusters = np.asarray([cluster_by_participant.loc[i] for i in participant_ids])
    covariance = cluster_sandwich(model.hessian(result.params), scores, clusters)
    se = math.sqrt(float(covariance[0, 0]))
    beta = float(result.params[0])
    z = beta / se
    g = int(pd.Series(clusters).nunique())
    critical = float(stats.t.ppf(0.975, g - 1))
    return {
        "model": model_label,
        "outcome": outcome,
        "spatial_summary": spatial_summary,
        "temporal_specification": "wave",
        "term": exposure,
        "effect_measure": "Odds ratio",
        "estimate": math.exp(beta),
        "ci_low": math.exp(beta - critical * se),
        "ci_high": math.exp(beta + critical * se),
        "p_value": float(2 * stats.t.sf(abs(z), g - 1)),
        "person_waves": int(len(x)),
        "participants": int(x["ID"].nunique()),
        "adm2_clusters": int(x["city_cluster"].nunique()),
        "cluster_level": "ADM2",
        "inference_clusters": g,
        "balanced_four_wave": False,
    }


def conditional_poisson_components(
    params: np.ndarray,
    group_y: list[np.ndarray],
    group_x: list[np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    loglike = 0.0
    score = np.zeros_like(params, dtype=float)
    hessian = np.zeros((len(params), len(params)), dtype=float)
    group_scores = []
    for y, x in zip(group_y, group_x):
        xb = x @ params
        weights = np.exp(xb - logsumexp(xb))
        sum_y = float(y.sum())
        mean_x = weights @ x
        score_g = y @ x - sum_y * mean_x
        centered = x - mean_x
        covariance_x = centered.T @ (centered * weights[:, None])
        loglike += float(y @ xb - sum_y * logsumexp(xb))
        score += score_g
        hessian -= sum_y * covariance_x
        group_scores.append(score_g)
    return loglike, score, hessian, np.vstack(group_scores)


def fit_conditional_poisson(
    data: pd.DataFrame,
    outcome: str,
    exposure: str,
    spatial_summary: str,
) -> dict[str, object]:
    x = prepare_repeated(data, outcome, [exposure])
    totals = x.groupby("ID")[outcome].sum()
    informative = totals.index[totals > 0]
    x = x.loc[x["ID"].isin(informative)].copy().sort_values(["ID", "wave"]).reset_index(drop=True)
    exog = conditional_design(x, [exposure])
    participant_ids = list(dict.fromkeys(x["ID"].tolist()))
    group_y = [group[outcome].to_numpy(dtype=float) for _, group in x.groupby("ID", sort=False)]
    group_x = [exog.loc[group.index].to_numpy(dtype=float) for _, group in x.groupby("ID", sort=False)]

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        ll, score, _, _ = conditional_poisson_components(params, group_y, group_x)
        return -ll, -score

    result = minimize(
        fun=lambda params: objective(params)[0],
        x0=np.zeros(exog.shape[1], dtype=float),
        jac=lambda params: objective(params)[1],
        method="BFGS",
        options={"maxiter": 500, "gtol": 1e-6},
    )
    gradient_norm = float(np.linalg.norm(result.jac))
    if not result.success and gradient_norm > 1e-3:
        raise RuntimeError(
            f"Conditional Poisson failed for {outcome}: {result.message}; gradient={gradient_norm}"
        )
    params = np.asarray(result.x, dtype=float)
    _, _, hessian, scores = conditional_poisson_components(params, group_y, group_x)
    cluster_by_participant = x.groupby("ID", sort=False)["city_cluster"].first()
    clusters = np.asarray([cluster_by_participant.loc[i] for i in participant_ids])
    covariance = cluster_sandwich(hessian, scores, clusters)
    se = math.sqrt(float(covariance[0, 0]))
    beta = float(params[0])
    z = beta / se
    g = int(pd.Series(clusters).nunique())
    critical = float(stats.t.ppf(0.975, g - 1))
    return {
        "model": "Conditional Poisson FE; wave indicators",
        "outcome": outcome,
        "spatial_summary": spatial_summary,
        "temporal_specification": "wave",
        "term": exposure,
        "effect_measure": "Rate ratio",
        "estimate": math.exp(beta),
        "ci_low": math.exp(beta - critical * se),
        "ci_high": math.exp(beta + critical * se),
        "p_value": float(2 * stats.t.sf(abs(z), g - 1)),
        "person_waves": int(len(x)),
        "participants": int(x["ID"].nunique()),
        "adm2_clusters": int(x["city_cluster"].nunique()),
        "cluster_level": "ADM2",
        "inference_clusters": g,
        "balanced_four_wave": False,
    }


def sample_flow(data: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "stage": "Exposure-linked CHARLS participant-wave file",
            "person_waves": len(data),
            "participants": data["ID"].nunique(),
        }
    ]
    for outcome in ["adl_any", "adl5", "mobility7", "poor_self_health"]:
        complete = data.dropna(subset=[outcome, PM["ADM2 area mean"], "wave", "city_cluster"])
        repeated = prepare_repeated(data, outcome, [PM["ADM2 area mean"]])
        balanced = prepare_repeated(data, outcome, [PM["ADM2 area mean"]], balanced=True)
        rows.extend(
            [
                {
                    "stage": f"{outcome}: outcome and primary exposure complete",
                    "person_waves": len(complete),
                    "participants": complete["ID"].nunique(),
                },
                {
                    "stage": f"{outcome}: at least two eligible observations",
                    "person_waves": len(repeated),
                    "participants": repeated["ID"].nunique(),
                },
                {
                    "stage": f"{outcome}: complete four-wave panel",
                    "person_waves": len(balanced),
                    "participants": balanced["ID"].nunique(),
                },
            ]
        )
    return pd.DataFrame(rows)


def clustered_t_stat(y: np.ndarray, design: np.ndarray, cluster_codes: np.ndarray) -> tuple[np.ndarray, float]:
    n, k = design.shape
    xtx_inv = np.linalg.pinv(design.T @ design)
    beta = xtx_inv @ design.T @ y
    residual = y - design @ beta
    g = int(cluster_codes.max()) + 1
    scores = np.zeros((g, k), dtype=float)
    np.add.at(scores, cluster_codes, design * residual[:, None])
    correction = (g / (g - 1)) * ((n - 1) / (n - k))
    covariance = correction * xtx_inv @ (scores.T @ scores) @ xtx_inv
    t_value = float(beta[0] / math.sqrt(covariance[0, 0]))
    return beta, t_value


def wild_cluster_bootstrap_province(data: pd.DataFrame, repetitions: int = 999) -> pd.DataFrame:
    exposure = PM["ADM2 area mean"]
    x = prepare_repeated(data, "adl_any", [exposure])
    transformed = within(x, ["adl_any", exposure])
    wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", dtype=float)
    wave_dm = wave - wave.groupby(x["ID"]).transform("mean")
    design_frame = pd.concat([transformed[[exposure]], wave_dm], axis=1)
    keep, _ = full_rank_columns(design_frame, protected=[exposure])
    design = design_frame[keep].to_numpy(dtype=float)
    y = transformed["adl_any"].to_numpy(dtype=float)
    province_codes, province_labels = pd.factorize(x["province"], sort=True)
    beta, observed_t = clustered_t_stat(y, design, province_codes)

    nuisance = design[:, 1:]
    restricted_beta = np.linalg.pinv(nuisance.T @ nuisance) @ nuisance.T @ y
    restricted_fit = nuisance @ restricted_beta
    restricted_residual = y - restricted_fit
    rng = np.random.default_rng(20260711)
    exceed = 0
    for _ in range(repetitions):
        weights = rng.choice(np.array([-1.0, 1.0]), size=len(province_labels))
        y_star = restricted_fit + restricted_residual * weights[province_codes]
        _, t_star = clustered_t_stat(y_star, design, province_codes)
        exceed += int(abs(t_star) >= abs(observed_t))
    p_value = (exceed + 1) / (repetitions + 1)
    return pd.DataFrame(
        [
            {
                "model": "Participant FE LPM with wave indicators",
                "exposure": exposure,
                "cluster_level": "Province",
                "clusters": len(province_labels),
                "repetitions": repetitions,
                "estimate": float(beta[0]),
                "observed_t": observed_t,
                "wild_cluster_bootstrap_p": p_value,
            }
        ]
    )


def descriptive_outputs(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary = prepare_repeated(data, "adl_any", [PM["ADM2 area mean"]])
    first = primary.sort_values(["ID", "wave"]).drop_duplicates("ID")
    characteristics = [
        {"measure": "Participants", "value": float(primary["ID"].nunique()), "detail": "n"},
        {"measure": "Person-waves", "value": float(len(primary)), "detail": "n"},
        {"measure": "Age at first eligible observation", "value": float(first["age"].mean()), "detail": f"SD {first['age'].std():.2f}"},
        {"measure": "Women", "value": float(100 * first["ragender"].eq(2).mean()), "detail": "%"},
        {
            "measure": "Rural residence",
            "value": float(100 * first["rural"].dropna().eq(1).mean()),
            "detail": f"% among {int(first['rural'].notna().sum())} nonmissing",
        },
        {
            "measure": "Current smoking",
            "value": float(100 * first["rsmoken"].dropna().eq(1).mean()),
            "detail": f"% among {int(first['rsmoken'].notna().sum())} nonmissing",
        },
        {"measure": "Any ADL limitation", "value": float(100 * primary["adl_any"].mean()), "detail": "% of person-waves"},
        {"measure": "Mean ADL count", "value": float(primary["adl5"].mean()), "detail": f"SD {primary['adl5'].std():.2f}"},
        {"measure": "Mean mobility count", "value": float(primary["mobility7"].mean()), "detail": f"SD {primary['mobility7'].std():.2f}"},
        {"measure": "Poor self-rated health", "value": float(100 * primary["poor_self_health"].mean()), "detail": "% of nonmissing person-waves"},
    ]
    exposure_rows = []
    for label, column in {
        **PM,
        "ADM2 O3 mean": O3_ADM2,
        "ADM2 NO2 mean": NO2_ADM2,
    }.items():
        values = primary[column]
        demeaned = values - primary.groupby("ID")[column].transform("mean")
        participant_means = primary.groupby("ID")[column].mean()
        exposure_rows.append(
            {
                "exposure_summary": label,
                "unit": "per 10 concentration units",
                "mean": float(values.mean()),
                "sd_total": float(values.std()),
                "sd_within_person": float(demeaned.std()),
                "sd_between_person": float(participant_means.std()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
            }
        )
    city_wave = primary.drop_duplicates(["city_cluster", "wave"])
    correlation_columns = list(PM.values()) + [O3_ADM2, NO2_ADM2]
    correlations = city_wave[correlation_columns].corr().reset_index().rename(columns={"index": "exposure"})
    within_city = city_wave[correlation_columns] - city_wave.groupby("city_cluster")[correlation_columns].transform("mean")
    within_correlations = within_city.corr().reset_index().rename(columns={"index": "exposure"})
    agreement = pd.DataFrame(
        [
            {
                "comparison": "Centroid point minus ADM2 area mean",
                "mean_difference_per_10": float(
                    (city_wave[PM["Centroid point"]] - city_wave[PM["ADM2 area mean"]]).mean()
                ),
                "sd_difference_per_10": float(
                    (city_wave[PM["Centroid point"]] - city_wave[PM["ADM2 area mean"]]).std()
                ),
            },
            {
                "comparison": "25-km buffer minus ADM2 area mean",
                "mean_difference_per_10": float(
                    (city_wave[PM["25-km centroid buffer"]] - city_wave[PM["ADM2 area mean"]]).mean()
                ),
                "sd_difference_per_10": float(
                    (city_wave[PM["25-km centroid buffer"]] - city_wave[PM["ADM2 area mean"]]).std()
                ),
            },
            {
                "comparison": "Population-weighted ADM2 mean minus ADM2 area mean",
                "mean_difference_per_10": float(
                    (city_wave[PM["Population-weighted ADM2 mean"]] - city_wave[PM["ADM2 area mean"]]).mean()
                ),
                "sd_difference_per_10": float(
                    (city_wave[PM["Population-weighted ADM2 mean"]] - city_wave[PM["ADM2 area mean"]]).std()
                ),
            },
        ]
    )
    return (
        pd.DataFrame(characteristics),
        pd.DataFrame(exposure_rows),
        correlations,
        within_correlations,
        agreement,
    )


def identifying_variation(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = list(PM.values()) + [O3_ADM2, NO2_ADM2]
    primary = prepare_repeated(data, "adl_any", columns)
    wave = pd.get_dummies(primary["wave"].astype(int), prefix="wave", dtype=float)
    wave_dm = wave - wave.groupby(primary["ID"]).transform("mean")
    wave_dm = wave_dm.iloc[:, :-1]
    residuals = {}
    rows = []
    for column in columns:
        within_exposure = within(primary, [column])[column].to_numpy(dtype=float)
        model = sm.OLS(within_exposure, wave_dm.to_numpy(dtype=float)).fit()
        residual = np.asarray(model.resid, dtype=float)
        residuals[column] = residual
        q25, q75 = np.quantile(residual, [0.25, 0.75])
        rows.append(
            {
                "exposure": column,
                "residual_sd_per_10_units": float(np.std(residual, ddof=1)),
                "residual_iqr_per_10_units": float(q75 - q25),
                "residual_sd_original_units": float(10 * np.std(residual, ddof=1)),
                "residual_iqr_original_units": float(10 * (q75 - q25)),
            }
        )
    residual_frame = pd.DataFrame(residuals)
    correlations = residual_frame.corr()
    vif = {}
    pollutant_columns = [PM["ADM2 area mean"], O3_ADM2, NO2_ADM2]
    for column in pollutant_columns:
        others = [c for c in pollutant_columns if c != column]
        r2 = sm.OLS(residual_frame[column], sm.add_constant(residual_frame[others])).fit().rsquared
        vif[column] = 1.0 / (1.0 - r2)
    variation = pd.DataFrame(rows)
    variation["multipollutant_vif"] = variation["exposure"].map(vif)
    return variation, correlations.reset_index().rename(columns={"index": "exposure"})


def selection_comparison(data: pd.DataFrame) -> pd.DataFrame:
    included_ids = set(prepare_repeated(data, "adl_any", [PM["ADM2 area mean"]])["ID"].unique())
    baseline = data.sort_values(["ID", "wave"]).drop_duplicates("ID").copy()
    baseline["included"] = baseline["ID"].isin(included_ids)
    baseline["female"] = baseline["ragender"].eq(2).astype(float)
    variables = {
        "Age": "age",
        "Female": "female",
        "Rural residence": "rural",
        "Current smoking": "rsmoken",
        "BMI": "rbmi",
        "Any ADL limitation": "adl_any",
        "ADM2 PM2.5 pre-survey MA3 (per 10 ug/m3)": PM["ADM2 area mean"],
    }
    rows = []
    for label, column in variables.items():
        a = pd.to_numeric(baseline.loc[baseline["included"], column], errors="coerce").dropna()
        b = pd.to_numeric(baseline.loc[~baseline["included"], column], errors="coerce").dropna()
        pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
        smd = (a.mean() - b.mean()) / pooled if pooled and np.isfinite(pooled) else np.nan
        rows.append(
            {
                "characteristic": label,
                "included_n_nonmissing": len(a),
                "included_mean_or_proportion": float(a.mean()),
                "excluded_n_nonmissing": len(b),
                "excluded_mean_or_proportion": float(b.mean()),
                "standardized_mean_difference": float(smd),
            }
        )
    return pd.DataFrame(rows)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []

    # Primary and spatial-summary sensitivity analyses.
    for summary, exposure in PM.items():
        rr, dd = fit_linear_fe(
            data,
            "adl_any",
            [exposure],
            temporal="wave",
            model_label="Primary LPM" if summary == "ADM2 area mean" else "Spatial-summary LPM",
            spatial_summary=summary,
        )
        rows.extend(rr)
        diagnostics.append(dd)

    # Prespecified alternative temporal specifications.
    for temporal in ["age", "age+wave", "wave+baseline-age-group"]:
        rr, dd = fit_linear_fe(
            data,
            "adl_any",
            [PM["ADM2 area mean"]],
            temporal=temporal,
            model_label=f"Temporal sensitivity: {temporal}",
            spatial_summary="ADM2 area mean",
        )
        rows.extend(rr)
        diagnostics.append(dd)

    for temporal, label in [
        ("wave+province-wave", "Province-by-wave FE sensitivity"),
        ("wave+province-trend", "Province-specific linear-trend sensitivity"),
        ("wave+city-trend", "ADM2-specific linear-trend sensitivity"),
    ]:
        rr, dd = fit_linear_fe(
            data,
            "adl_any",
            [PM["ADM2 area mean"]],
            temporal=temporal,
            model_label=label,
            spatial_summary="ADM2 area mean",
        )
        rows.extend(rr)
        diagnostics.append(dd)

    # Population-weighted PM2.5 sensitivity under stronger regional time controls.
    for temporal, label in [
        ("wave+province-wave", "Population-weighted province-by-wave FE sensitivity"),
        ("wave+province-trend", "Population-weighted province-specific linear-trend sensitivity"),
        ("wave+city-trend", "Population-weighted ADM2-specific linear-trend sensitivity"),
    ]:
        rr, dd = fit_linear_fe(
            data,
            "adl_any",
            [PM["Population-weighted ADM2 mean"]],
            temporal=temporal,
            model_label=label,
            spatial_summary="Population-weighted ADM2 mean",
        )
        rows.extend(rr)
        diagnostics.append(dd)

    # Broader spatial-correlation sensitivity using province clusters.
    rr, dd = fit_linear_fe(
        data,
        "adl_any",
        [PM["ADM2 area mean"]],
        temporal="wave",
        model_label="Province-cluster sensitivity LPM",
        spatial_summary="ADM2 area mean",
        cluster_col="province",
        cluster_level="Province",
    )
    rows.extend(rr)
    diagnostics.append(dd)

    # Multipollutant and meteorology models.
    for copollutant, label in [
        (O3_ADM2, "PM2.5 plus O3 LPM"),
        (NO2_ADM2, "PM2.5 plus NO2 LPM"),
    ]:
        rr, dd = fit_linear_fe(
            data,
            "adl_any",
            [PM["ADM2 area mean"], copollutant],
            temporal="wave",
            model_label=label,
            spatial_summary="ADM2 area mean",
        )
        rows.extend(rr)
        diagnostics.append(dd)

    multipollutants = [PM["ADM2 area mean"], O3_ADM2, NO2_ADM2]
    rr, dd = fit_linear_fe(
        data,
        "adl_any",
        multipollutants,
        temporal="wave",
        model_label="Multipollutant LPM",
        spatial_summary="ADM2 area mean",
    )
    rows.extend(rr)
    diagnostics.append(dd)
    rr, dd = fit_linear_fe(
        data,
        "adl_any",
        multipollutants,
        temporal="wave",
        model_label="Multipollutant plus meteorology LPM",
        spatial_summary="ADM2 area mean",
        add_meteorology=True,
    )
    rows.extend(rr)
    diagnostics.append(dd)

    # Selection and nonlinear binary-outcome sensitivity analyses.
    rr, dd = fit_linear_fe(
        data,
        "adl_any",
        [PM["ADM2 area mean"]],
        temporal="wave",
        model_label="Balanced four-wave LPM",
        spatial_summary="ADM2 area mean",
        balanced=True,
    )
    rows.extend(rr)
    diagnostics.append(dd)
    rows.append(fit_conditional_logit(data, "adl_any", PM["ADM2 area mean"]))

    rr, dd = fit_linear_fe(
        data,
        "adl_any",
        [PM["Population-weighted ADM2 mean"]],
        temporal="wave",
        model_label="Population-weighted balanced four-wave LPM",
        spatial_summary="Population-weighted ADM2 mean",
        balanced=True,
    )
    rows.extend(rr)
    diagnostics.append(dd)
    rows.append(
        fit_conditional_logit(
            data,
            "adl_any",
            PM["Population-weighted ADM2 mean"],
            spatial_summary="Population-weighted ADM2 mean",
            model_label="Population-weighted conditional logistic FE; wave indicators",
        )
    )

    # Secondary outcomes: count-family primary models and linear-FE comparators.
    for outcome in ["adl5", "mobility7"]:
        rows.append(fit_conditional_poisson(data, outcome, PM["ADM2 area mean"], "ADM2 area mean"))
        rr, dd = fit_linear_fe(
            data,
            outcome,
            [PM["ADM2 area mean"]],
            temporal="wave",
            model_label="Linear FE count sensitivity",
            spatial_summary="ADM2 area mean",
            effect_measure="Mean difference",
        )
        rows.extend(rr)
        diagnostics.append(dd)

    rr, dd = fit_linear_fe(
        data,
        "poor_self_health",
        [PM["ADM2 area mean"]],
        temporal="wave",
        model_label="Secondary LPM",
        spatial_summary="ADM2 area mean",
    )
    rows.extend(rr)
    diagnostics.append(dd)

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "restructured_model_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(diagnostics).to_csv(
        OUT / "restructured_model_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    sample_flow(data).to_csv(OUT / "restructured_sample_flow.csv", index=False, encoding="utf-8-sig")
    wild_cluster_bootstrap_province(data).to_csv(
        OUT / "province_wild_cluster_bootstrap.csv", index=False, encoding="utf-8-sig"
    )

    characteristics, exposure_variation, correlations, within_correlations, agreement = descriptive_outputs(data)
    characteristics.to_csv(OUT / "primary_sample_characteristics.csv", index=False, encoding="utf-8-sig")
    exposure_variation.to_csv(OUT / "exposure_variation.csv", index=False, encoding="utf-8-sig")
    correlations.to_csv(OUT / "city_wave_exposure_correlations.csv", index=False, encoding="utf-8-sig")
    within_correlations.to_csv(
        OUT / "within_city_change_correlations.csv", index=False, encoding="utf-8-sig"
    )
    agreement.to_csv(OUT / "spatial_summary_agreement.csv", index=False, encoding="utf-8-sig")
    identifying, identifying_correlations = identifying_variation(data)
    identifying.to_csv(OUT / "identifying_exposure_variation.csv", index=False, encoding="utf-8-sig")
    identifying_correlations.to_csv(
        OUT / "identifying_exposure_correlations.csv", index=False, encoding="utf-8-sig"
    )
    selection_comparison(data).to_csv(
        OUT / "selection_comparison.csv", index=False, encoding="utf-8-sig"
    )

    exposure_columns = [v for v in PM.values()] + [O3_ADM2, NO2_ADM2]
    data.groupby("wave")[exposure_columns].agg(["count", "mean", "std", "min", "max"]).to_csv(
        OUT / "exposure_descriptives_by_wave.csv", encoding="utf-8-sig"
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    run()
