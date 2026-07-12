from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "EXTERNAL_DATA_UPGRADE_20260711" / "derived" / "charls_multiproduct_era5_analysis_upgrade.csv"
DERIVED = ROOT / "EXTERNAL_DATA_UPGRADE_20260711" / "derived"

CHAP = "pm25_adm2_mean_presurvey_ma3_10"
ACAG = "pm25_acag_v6gl03_adm2_mean_presurvey_ma3_10"
OUTCOME = "adl_any"
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20260712


def within(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return data[columns] - data.groupby("ID")[columns].transform("mean")


def prepare_primary(data: pd.DataFrame) -> pd.DataFrame:
    x = data.dropna(subset=["ID", "city_cluster", "wave", OUTCOME, CHAP, ACAG]).copy()
    x = x.sort_values(["ID", "wave"])
    sizes = x.groupby("ID").size()
    x = x.loc[x["ID"].isin(sizes.index[sizes >= 2])].copy()
    if x.groupby("ID")["city_cluster"].nunique().max() != 1:
        raise RuntimeError("Participants are not nested within ADM2 units")
    return x


def fe_design(x: pd.DataFrame, exposure: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    transformed = within(x, [OUTCOME, exposure])
    wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", dtype=float)
    wave_dm = wave - wave.groupby(x["ID"]).transform("mean")
    wave_dm = wave_dm.iloc[:, :-1]
    design = pd.concat([transformed[[exposure]], wave_dm], axis=1)
    return transformed[OUTCOME].to_numpy(float), design.to_numpy(float), list(design.columns)


def fit_fe_cluster(x: pd.DataFrame, exposure: str) -> tuple[object, np.ndarray, np.ndarray, list[str]]:
    y, design, names = fe_design(x, exposure)
    fitted = sm.OLS(y, design).fit(
        cov_type="cluster",
        cov_kwds={"groups": x["city_cluster"], "use_correction": True},
        use_t=True,
    )
    return fitted, y, design, names


def cluster_score_components(
    x: pd.DataFrame,
    y: np.ndarray,
    design: np.ndarray,
    params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    clusters = pd.Index(sorted(x["city_cluster"].unique()))
    cluster_codes = pd.Categorical(x["city_cluster"], categories=clusters).codes
    k = design.shape[1]
    xtx = np.zeros((len(clusters), k, k), dtype=float)
    xty = np.zeros((len(clusters), k), dtype=float)
    scores = np.zeros((len(clusters), k), dtype=float)
    residual = y - design @ params
    for g in range(len(clusters)):
        mask = cluster_codes == g
        xg = design[mask]
        yg = y[mask]
        xtx[g] = xg.T @ xg
        xty[g] = xg.T @ yg
        scores[g] = xg.T @ residual[mask]
    return clusters.to_numpy(), xtx, xty, scores


def joint_product_difference(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    chap_fit, y_chap, x_chap, chap_names = fit_fe_cluster(x, CHAP)
    acag_fit, y_acag, x_acag, acag_names = fit_fe_cluster(x, ACAG)
    if not np.array_equal(y_chap, y_acag):
        raise RuntimeError("CHAP and ACAG models do not use the same outcome vector")
    if chap_names[1:] != acag_names[1:]:
        raise RuntimeError("CHAP and ACAG nuisance designs differ")

    clusters, chap_xtx, chap_xty, chap_scores = cluster_score_components(
        x, y_chap, x_chap, np.asarray(chap_fit.params)
    )
    clusters2, acag_xtx, acag_xty, acag_scores = cluster_score_components(
        x, y_acag, x_acag, np.asarray(acag_fit.params)
    )
    if not np.array_equal(clusters, clusters2):
        raise RuntimeError("Cluster order differs between product models")

    bread_chap = np.linalg.inv(x_chap.T @ x_chap)
    bread_acag = np.linalg.inv(x_acag.T @ x_acag)
    influence_chap = (chap_scores @ bread_chap.T)[:, 0]
    influence_acag = (acag_scores @ bread_acag.T)[:, 0]
    g = len(clusters)
    n = len(x)
    k = x_chap.shape[1]
    correction = (g / (g - 1)) * ((n - 1) / (n - k))
    se_chap_joint = math.sqrt(correction * float(np.sum(influence_chap**2)))
    se_acag_joint = math.sqrt(correction * float(np.sum(influence_acag**2)))
    if not np.isclose(se_chap_joint, float(chap_fit.bse[0]), rtol=2e-6, atol=2e-8):
        raise RuntimeError("Joint CHAP score SE does not reproduce the fitted cluster SE")
    if not np.isclose(se_acag_joint, float(acag_fit.bse[0]), rtol=2e-6, atol=2e-8):
        raise RuntimeError("Joint ACAG score SE does not reproduce the fitted cluster SE")

    influence_delta = influence_acag - influence_chap
    delta = float(acag_fit.params[0] - chap_fit.params[0])
    se_delta = math.sqrt(correction * float(np.sum(influence_delta**2)))
    df = g - 1
    critical = float(stats.t.ppf(0.975, df))
    t_value = delta / se_delta
    p_value = float(2 * stats.t.sf(abs(t_value), df))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_delta: list[float] = []
    for _ in range(BOOTSTRAP_DRAWS):
        counts = rng.multinomial(g, np.repeat(1.0 / g, g))
        try:
            beta_chap = np.linalg.solve(
                np.tensordot(counts, chap_xtx, axes=(0, 0)),
                np.tensordot(counts, chap_xty, axes=(0, 0)),
            )[0]
            beta_acag = np.linalg.solve(
                np.tensordot(counts, acag_xtx, axes=(0, 0)),
                np.tensordot(counts, acag_xty, axes=(0, 0)),
            )[0]
        except np.linalg.LinAlgError:
            continue
        bootstrap_delta.append(float(beta_acag - beta_chap))
    if len(bootstrap_delta) < int(0.99 * BOOTSTRAP_DRAWS):
        raise RuntimeError("Too many singular paired-cluster bootstrap samples")
    boot = np.asarray(bootstrap_delta)
    boot_low, boot_high = np.quantile(boot, [0.025, 0.975])
    boot_p = float(
        min(
            1.0,
            2
            * min(
                (np.sum(boot <= 0) + 1) / (len(boot) + 1),
                (np.sum(boot >= 0) + 1) / (len(boot) + 1),
            ),
        )
    )

    result = pd.DataFrame(
        [
            {
                "comparison": "ACAG minus ChinaHighPM2.5 benchmark coefficient",
                "effect_measure": "Difference in probability-difference coefficients per 10 ug/m3",
                "chap_estimate": float(chap_fit.params[0]),
                "acag_estimate": float(acag_fit.params[0]),
                "difference": delta,
                "joint_cluster_se": se_delta,
                "joint_cluster_ci_low": delta - critical * se_delta,
                "joint_cluster_ci_high": delta + critical * se_delta,
                "joint_cluster_p_value": p_value,
                "paired_cluster_bootstrap_ci_low": float(boot_low),
                "paired_cluster_bootstrap_ci_high": float(boot_high),
                "paired_cluster_bootstrap_p_value": boot_p,
                "bootstrap_draws_retained": int(len(boot)),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "person_waves": int(len(x)),
                "participants": int(x["ID"].nunique()),
                "adm2_clusters": g,
            }
        ]
    )
    product_rows = pd.DataFrame(
        [
            {
                "product": "ChinaHighPM2.5 V4",
                "exposure": CHAP,
                "estimate_per_10ugm3": float(chap_fit.params[0]),
                "ci_low": float(chap_fit.conf_int()[0, 0]),
                "ci_high": float(chap_fit.conf_int()[0, 1]),
                "p_value": float(chap_fit.pvalues[0]),
                "cluster_se": float(chap_fit.bse[0]),
            },
            {
                "product": "ACAG V6.GL.03",
                "exposure": ACAG,
                "estimate_per_10ugm3": float(acag_fit.params[0]),
                "ci_low": float(acag_fit.conf_int()[0, 0]),
                "ci_high": float(acag_fit.conf_int()[0, 1]),
                "p_value": float(acag_fit.pvalues[0]),
                "cluster_se": float(acag_fit.bse[0]),
            },
        ]
    )
    return result, product_rows


def residualized_iqr_effects(x: pd.DataFrame, product_rows: pd.DataFrame) -> pd.DataFrame:
    output = []
    for exposure in [CHAP, ACAG]:
        raw = x[exposure].to_numpy(float) * 10.0
        within_exposure = x[exposure] - x.groupby("ID")[exposure].transform("mean")
        wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", dtype=float)
        wave_dm = wave - wave.groupby(x["ID"]).transform("mean")
        wave_dm = wave_dm.iloc[:, :-1].to_numpy(float)
        gamma = np.linalg.lstsq(wave_dm, within_exposure.to_numpy(float), rcond=None)[0]
        residual_person_wave = (within_exposure.to_numpy(float) - wave_dm @ gamma) * 10.0
        person_iqr = float(np.quantile(residual_person_wave, 0.75) - np.quantile(residual_person_wave, 0.25))

        cell = x[["city_cluster", "wave", exposure]].drop_duplicates(["city_cluster", "wave"]).copy()
        city_dummies = pd.get_dummies(cell["city_cluster"], drop_first=True, dtype=float)
        wave_dummies = pd.get_dummies(cell["wave"].astype(int), drop_first=True, dtype=float)
        nuisance = sm.add_constant(pd.concat([city_dummies, wave_dummies], axis=1), has_constant="add")
        cell_fit = sm.OLS(cell[exposure].to_numpy(float) * 10.0, nuisance.to_numpy(float)).fit()
        cell_residual = np.asarray(cell_fit.resid)
        cell_iqr = float(np.quantile(cell_residual, 0.75) - np.quantile(cell_residual, 0.25))

        row = product_rows.loc[product_rows["exposure"].eq(exposure)].iloc[0]
        scale = person_iqr / 10.0
        output.append(
            {
                "product": row["product"],
                "exposure": exposure,
                "total_mean_ugm3": float(np.mean(raw)),
                "participant_and_wave_residual_iqr_ugm3": person_iqr,
                "adm2_and_wave_residual_iqr_ugm3": cell_iqr,
                "estimate_per_10ugm3": float(row["estimate_per_10ugm3"]),
                "ci_low_per_10ugm3": float(row["ci_low"]),
                "ci_high_per_10ugm3": float(row["ci_high"]),
                "estimate_per_person_wave_residual_iqr": float(row["estimate_per_10ugm3"] * scale),
                "ci_low_per_person_wave_residual_iqr": float(row["ci_low"] * scale),
                "ci_high_per_person_wave_residual_iqr": float(row["ci_high"] * scale),
                "person_waves": int(len(x)),
                "participants": int(x["ID"].nunique()),
                "adm2_clusters": int(x["city_cluster"].nunique()),
            }
        )
    return pd.DataFrame(output)


def build_first_onset_risk_set(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if data.duplicated(["ID", "wave"]).any():
        raise RuntimeError("Input contains duplicate participant-wave rows")
    indexed = data.set_index(["ID", "wave"], drop=False)
    rows = []
    count_rows = []
    baseline_ids = indexed.loc[indexed.index.get_level_values("wave") == 1]
    baseline_ids = baseline_ids.loc[baseline_ids[OUTCOME].eq(0), "ID"].unique()
    baseline_covariates = (
        data.loc[data["wave"].eq(1), ["ID", "age", "ragender", "raeducl"]]
        .rename(
            columns={
                "age": "baseline_age",
                "ragender": "baseline_ragender",
                "raeducl": "baseline_raeducl",
            }
        )
        .set_index("ID")
    )
    for current_wave in [2, 3, 4]:
        eligible_ids = []
        for participant in baseline_ids:
            observed_zero = True
            for previous_wave in range(1, current_wave):
                key = (participant, previous_wave)
                if key not in indexed.index or not pd.notna(indexed.loc[key, OUTCOME]) or indexed.loc[key, OUTCOME] != 0:
                    observed_zero = False
                    break
            if observed_zero:
                key = (participant, current_wave)
                if key in indexed.index and pd.notna(indexed.loc[key, OUTCOME]):
                    eligible_ids.append(participant)
        if eligible_ids:
            frame = data.loc[data["ID"].isin(eligible_ids) & data["wave"].eq(current_wave)].copy()
            frame = frame.join(baseline_covariates, on="ID", validate="many_to_one")
            frame["transition_wave"] = current_wave
            rows.append(frame)
            count_rows.append(
                {
                    "transition": f"wave {current_wave - 1} risk history to wave {current_wave}",
                    "at_risk_intervals": int(len(frame)),
                    "participants": int(frame["ID"].nunique()),
                    "first_observed_adl_onsets": int(frame[OUTCOME].sum()),
                    "onset_percent": float(100 * frame[OUTCOME].mean()),
                    "adm2_clusters": int(frame["city_cluster"].nunique()),
                }
            )
    risk = pd.concat(rows, ignore_index=True)
    return risk, pd.DataFrame(count_rows)


def fit_incident_lpm(risk: pd.DataFrame, exposure: str, product: str) -> dict[str, object]:
    required = [
        OUTCOME,
        exposure,
        "baseline_age",
        "baseline_ragender",
        "baseline_raeducl",
        "city_cluster",
        "wave",
    ]
    x = risk.dropna(subset=required).copy()
    x["baseline_age_centered_10"] = (
        x["baseline_age"].astype(float) - x["baseline_age"].astype(float).mean()
    ) / 10.0
    x["baseline_age_centered_10_sq"] = x["baseline_age_centered_10"] ** 2
    wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", drop_first=True, dtype=float)
    city = pd.get_dummies(x["city_cluster"], prefix="adm2", drop_first=True, dtype=float)
    gender = pd.get_dummies(
        x["baseline_ragender"].astype(int), prefix="gender", drop_first=True, dtype=float
    )
    education = pd.get_dummies(
        x["baseline_raeducl"].astype(int), prefix="education", drop_first=True, dtype=float
    )
    design = pd.concat(
        [
            x[[exposure, "baseline_age_centered_10", "baseline_age_centered_10_sq"]].reset_index(drop=True),
            wave.reset_index(drop=True),
            gender.reset_index(drop=True),
            education.reset_index(drop=True),
            city.reset_index(drop=True),
        ],
        axis=1,
    )
    design = sm.add_constant(design, has_constant="add")
    fitted = sm.OLS(x[OUTCOME].to_numpy(float), design.to_numpy(float)).fit(
        cov_type="cluster",
        cov_kwds={"groups": x["city_cluster"], "use_correction": True},
        use_t=True,
    )
    exposure_position = list(design.columns).index(exposure)
    ci = fitted.conf_int()[exposure_position]
    predicted = fitted.predict(design.to_numpy(float))
    return {
        "model": "First-observed ADL onset pooled LPM with ADM2 and wave fixed effects",
        "product": product,
        "exposure": exposure,
        "effect_measure": "Probability difference per 10 ug/m3",
        "estimate": float(fitted.params[exposure_position]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "p_value": float(fitted.pvalues[exposure_position]),
        "at_risk_intervals": int(len(x)),
        "participants": int(x["ID"].nunique()),
        "first_observed_adl_onsets": int(x[OUTCOME].sum()),
        "adm2_clusters": int(x["city_cluster"].nunique()),
        "fitted_outside_0_1_pct": float(100 * np.mean((predicted < 0) | (predicted > 1))),
        "covariates": "ADM2 FE; current-wave FE; baseline age linear and quadratic; sex; education",
    }


def weighted_group_demean(data: pd.DataFrame, columns: list[str], weights: pd.Series) -> pd.DataFrame:
    result = pd.DataFrame(index=data.index)
    total_weight = weights.groupby(data["ID"]).transform("sum")
    for column in columns:
        weighted_sum = (data[column] * weights).groupby(data["ID"]).transform("sum")
        result[column] = data[column] - weighted_sum / total_weight
    return result


def fit_observation_weighted_fe(
    observed: pd.DataFrame,
    exposure: str,
    product: str,
    weights: pd.Series,
    label: str,
) -> dict[str, object]:
    x = observed.copy()
    x["analysis_weight"] = weights.loc[x.index].to_numpy(float)
    sizes = x.groupby("ID").size()
    x = x.loc[x["ID"].isin(sizes.index[sizes >= 2])].copy()
    w = x["analysis_weight"]
    transformed = weighted_group_demean(x, [OUTCOME, exposure], w)
    wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", dtype=float)
    wave_dm = weighted_group_demean(pd.concat([x[["ID"]], wave], axis=1), list(wave.columns), w)
    wave_dm = wave_dm.iloc[:, :-1]
    design = pd.concat([transformed[[exposure]], wave_dm], axis=1)
    fitted = sm.WLS(transformed[OUTCOME], design, weights=w).fit(
        cov_type="cluster",
        cov_kwds={"groups": x["city_cluster"], "use_correction": True},
        use_t=True,
    )
    ci = fitted.conf_int().loc[exposure]
    return {
        "model": label,
        "product": product,
        "exposure": exposure,
        "effect_measure": "Probability difference per 10 ug/m3",
        "estimate": float(fitted.params[exposure]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_value": float(fitted.pvalues[exposure]),
        "person_waves": int(len(x)),
        "participants": int(x["ID"].nunique()),
        "adm2_clusters": int(x["city_cluster"].nunique()),
        "weight_mean": float(w.mean()),
        "weight_min": float(w.min()),
        "weight_max": float(w.max()),
    }


def observation_weighting_sensitivity(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = data.dropna(subset=["ragender", "raeducl", "province", "wave", CHAP, ACAG]).copy()
    eligible["outcome_observed"] = eligible[OUTCOME].notna().astype(int)
    wave = pd.get_dummies(eligible["wave"].astype(int), prefix="wave", drop_first=True, dtype=float)
    province = pd.get_dummies(eligible["province"], prefix="province", drop_first=True, dtype=float)
    gender = pd.get_dummies(eligible["ragender"].astype(int), prefix="gender", drop_first=True, dtype=float)
    education = pd.get_dummies(eligible["raeducl"].astype(int), prefix="education", drop_first=True, dtype=float)
    design = sm.add_constant(pd.concat([wave, province, gender, education], axis=1), has_constant="add")
    propensity_fit = sm.GLM(
        eligible["outcome_observed"].to_numpy(float),
        design.to_numpy(float),
        family=sm.families.Binomial(),
    ).fit(maxiter=200)
    propensity = np.clip(propensity_fit.predict(design.to_numpy(float)), 0.05, 0.995)
    numerator = eligible.groupby("wave")["outcome_observed"].transform("mean").to_numpy(float)
    stabilized = numerator / propensity
    eligible["stabilized_observation_weight"] = stabilized
    observed = eligible.loc[eligible["outcome_observed"].eq(1)].copy()
    lower, upper = np.quantile(observed["stabilized_observation_weight"], [0.01, 0.99])
    observed["stabilized_observation_weight"] = observed["stabilized_observation_weight"].clip(lower, upper)
    unit_weights = pd.Series(1.0, index=observed.index)
    ipw_weights = observed["stabilized_observation_weight"]
    rows = []
    for exposure, product in [(CHAP, "ChinaHighPM2.5 V4"), (ACAG, "ACAG V6.GL.03")]:
        rows.append(
            fit_observation_weighted_fe(
                observed,
                exposure,
                product,
                unit_weights,
                "Unweighted FE in observation-weighting covariate-complete sample",
            )
        )
        rows.append(
            fit_observation_weighted_fe(
                observed,
                exposure,
                product,
                ipw_weights,
                "Stabilized inverse-probability-of-observation weighted FE",
            )
        )
    diagnostics = pd.DataFrame(
        [
            {
                "eligible_records": int(len(eligible)),
                "observed_outcome_records": int(eligible["outcome_observed"].sum()),
                "outcome_observed_percent": float(100 * eligible["outcome_observed"].mean()),
                "propensity_min": float(propensity.min()),
                "propensity_p01": float(np.quantile(propensity, 0.01)),
                "propensity_median": float(np.median(propensity)),
                "propensity_p99": float(np.quantile(propensity, 0.99)),
                "propensity_max": float(propensity.max()),
                "weight_cap_p01": float(lower),
                "weight_cap_p99": float(upper),
                "observed_weight_mean_after_cap": float(observed["stabilized_observation_weight"].mean()),
                "observed_weight_min_after_cap": float(observed["stabilized_observation_weight"].min()),
                "observed_weight_max_after_cap": float(observed["stabilized_observation_weight"].max()),
                "selection_model": "wave + province + sex + education",
            }
        ]
    )
    return pd.DataFrame(rows), diagnostics


def write_summary(
    difference: pd.DataFrame,
    iqr: pd.DataFrame,
    incident: pd.DataFrame,
    transition_counts: pd.DataFrame,
    weighting: pd.DataFrame,
    weighting_qc: pd.DataFrame,
) -> None:
    d = difference.iloc[0]
    lines = [
        "# Focused strengthening analyses",
        "",
        "## Direct CHAP-ACAG coefficient comparison",
        "",
        f"- ACAG minus CHAP coefficient: {d['difference']:.6f} ({d['joint_cluster_ci_low']:.6f}, {d['joint_cluster_ci_high']:.6f}); p={d['joint_cluster_p_value']:.6f} using joint ADM2-cluster scores.",
        f"- Paired ADM2-cluster bootstrap: {d['paired_cluster_bootstrap_ci_low']:.6f} to {d['paired_cluster_bootstrap_ci_high']:.6f}; p={d['paired_cluster_bootstrap_p_value']:.6f}; {int(d['bootstrap_draws_retained'])} draws.",
        "- Interpretation: the product-specific point estimates must not be described as statistically different when this interval includes zero.",
        "",
        "## Model-supported residual-IQR effects",
        "",
    ]
    for _, row in iqr.iterrows():
        lines.append(
            f"- {row['product']}: residual IQR {row['participant_and_wave_residual_iqr_ugm3']:.3f} ug/m3; probability difference {row['estimate_per_person_wave_residual_iqr']:.6f} ({row['ci_low_per_person_wave_residual_iqr']:.6f}, {row['ci_high_per_person_wave_residual_iqr']:.6f})."
        )
    lines.extend(["", "## First-observed ADL onset", ""])
    for _, row in incident.iterrows():
        lines.append(
            f"- {row['product']}: {row['estimate']:.6f} ({row['ci_low']:.6f}, {row['ci_high']:.6f}); p={row['p_value']:.6f}; {int(row['at_risk_intervals'])} intervals and {int(row['first_observed_adl_onsets'])} onsets."
        )
    lines.extend(["", "## Observation-weighting sensitivity", ""])
    for _, row in weighting.iterrows():
        lines.append(
            f"- {row['product']} / {row['model']}: {row['estimate']:.6f} ({row['ci_low']:.6f}, {row['ci_high']:.6f}); p={row['p_value']:.6f}."
        )
    q = weighting_qc.iloc[0]
    lines.extend(
        [
            "",
            f"Weight range after 1st/99th percentile capping: {q['observed_weight_min_after_cap']:.3f}-{q['observed_weight_max_after_cap']:.3f}. This sensitivity addresses outcome observation conditional only on wave, province, sex, and education; it does not resolve mortality or unmeasured nonresponse.",
            "",
            "## Transition support",
            "",
            transition_counts.to_markdown(index=False),
        ]
    )
    (DERIVED / "FOCUSED_STRENGTHENING_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    data = pd.read_csv(INPUT, low_memory=False)
    primary = prepare_primary(data)
    if len(primary) != 68398 or primary["ID"].nunique() != 20636:
        raise RuntimeError("Primary sample changed unexpectedly")

    difference, product_rows = joint_product_difference(primary)
    iqr = residualized_iqr_effects(primary, product_rows)
    risk, transition_counts = build_first_onset_risk_set(data)
    incident = pd.DataFrame(
        [
            fit_incident_lpm(risk, CHAP, "ChinaHighPM2.5 V4"),
            fit_incident_lpm(risk, ACAG, "ACAG V6.GL.03"),
        ]
    )
    weighting, weighting_qc = observation_weighting_sensitivity(data)

    difference.to_csv(DERIVED / "chap_acag_coefficient_difference_inference.csv", index=False, encoding="utf-8-sig")
    iqr.to_csv(DERIVED / "residual_iqr_effects.csv", index=False, encoding="utf-8-sig")
    incident.to_csv(DERIVED / "incident_adl_results.csv", index=False, encoding="utf-8-sig")
    transition_counts.to_csv(DERIVED / "incident_adl_transition_counts.csv", index=False, encoding="utf-8-sig")
    weighting.to_csv(DERIVED / "observation_weighting_results.csv", index=False, encoding="utf-8-sig")
    weighting_qc.to_csv(DERIVED / "observation_weighting_diagnostics.csv", index=False, encoding="utf-8-sig")
    write_summary(difference, iqr, incident, transition_counts, weighting, weighting_qc)

    qc = {
        "primary_person_waves": int(len(primary)),
        "primary_participants": int(primary["ID"].nunique()),
        "primary_adm2_clusters": int(primary["city_cluster"].nunique()),
        "bootstrap_draws_requested": BOOTSTRAP_DRAWS,
        "bootstrap_draws_retained": int(difference.iloc[0]["bootstrap_draws_retained"]),
        "incident_risk_intervals": int(len(risk)),
        "incident_participants": int(risk["ID"].nunique()),
        "incident_events": int(risk[OUTCOME].sum()),
        "observation_weight_max_after_cap": float(weighting_qc.iloc[0]["observed_weight_max_after_cap"]),
        "status": "PASS",
    }
    (DERIVED / "focused_strengthening_qc.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(qc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
