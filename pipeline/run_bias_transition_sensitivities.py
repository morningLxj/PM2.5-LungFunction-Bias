from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy import optimize

from run_focused_sensitivities import (
    ACAG,
    CHAP,
    OUTCOME,
    fit_observation_weighted_fe,
)


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "EXTERNAL_DATA_UPGRADE_20260711" / "derived"
INPUT = DERIVED / "charls_multiproduct_era5_analysis_upgrade.csv"
DELTAS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]


def baseline_frame(data: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "ID",
        "age",
        "ragender",
        "raeducl",
        "rural",
        "rsmoken",
        "rbmi",
        OUTCOME,
        "mobility7",
        "poor_self_health",
    ]
    frame = data.loc[data["wave"].eq(1), columns].copy()
    frame = frame.drop_duplicates("ID")
    return frame.rename(columns={c: f"baseline_{c}" for c in columns if c != "ID"})


def add_selection_predictors(data: pd.DataFrame) -> pd.DataFrame:
    x = data.sort_values(["ID", "wave"]).copy()
    x["outcome_observed"] = x[OUTCOME].notna().astype(int)
    x = x.merge(baseline_frame(x), on="ID", how="left", validate="many_to_one")
    grouped = x.groupby("ID", sort=False)
    previous_wave = grouped["wave"].shift(1)
    consecutive = previous_wave.eq(x["wave"] - 1)
    for source, target in [
        (OUTCOME, "lagged_adl_any"),
        ("mobility7", "lagged_mobility7"),
        ("poor_self_health", "lagged_poor_self_health"),
    ]:
        x[target] = grouped[source].shift(1).where(consecutive)
    x["lagged_outcome_observed"] = grouped["outcome_observed"].shift(1).where(consecutive)
    x["prior_observed_count"] = grouped["outcome_observed"].cumsum() - x["outcome_observed"]
    return x


def encoded_selection_design(x: pd.DataFrame, exposure: str | None = None) -> pd.DataFrame:
    numeric = [
        "baseline_age",
        "baseline_rbmi",
        "baseline_adl_any",
        "baseline_mobility7",
        "baseline_poor_self_health",
        "lagged_adl_any",
        "lagged_mobility7",
        "lagged_poor_self_health",
        "lagged_outcome_observed",
        "prior_observed_count",
    ]
    if exposure is not None:
        numeric.append(exposure)
    continuous_parts = []
    for column in numeric:
        values = pd.to_numeric(x[column], errors="coerce")
        missing = values.isna().astype(float).rename(f"{column}_missing")
        median = float(values.median()) if values.notna().any() else 0.0
        filled = values.fillna(median).astype(float).rename(column)
        # Wave-1 health cannot predict whether that same wave-1 health outcome was
        # observed. Baseline and lagged health features therefore enter only for
        # post-baseline observation/prediction, avoiding same-wave leakage.
        if column.startswith("baseline_") or column.startswith("lagged_"):
            wave1 = x["wave"].eq(1)
            filled = filled.mask(wave1, 0.0)
            missing = missing.mask(wave1, 0.0)
        continuous_parts.extend([filled, missing])
    baseline_rural = x["baseline_rural"].astype("Int64").astype(str)
    baseline_smoking = x["baseline_rsmoken"].astype("Int64").astype(str)
    baseline_rural = baseline_rural.mask(x["wave"].eq(1), "wave1_not_used")
    baseline_smoking = baseline_smoking.mask(x["wave"].eq(1), "wave1_not_used")
    categorical = pd.DataFrame(
        {
            "wave": x["wave"].astype("Int64").astype(str),
            "province": x["province"].astype("string").fillna("Missing"),
            "sex": x["ragender"].astype("Int64").astype(str),
            "education": x["raeducl"].astype("Int64").astype(str),
            "baseline_rural": baseline_rural,
            "baseline_smoking": baseline_smoking,
        },
        index=x.index,
    )
    dummies = pd.get_dummies(categorical, prefix=categorical.columns, drop_first=True, dtype=float)
    design = pd.concat(continuous_parts + [dummies], axis=1)
    design = design.loc[:, design.nunique(dropna=False).gt(1)]
    return sm.add_constant(design, has_constant="add")


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / np.sum(weights))


def balance_diagnostics(
    design: pd.DataFrame,
    observed_mask: pd.Series,
    observed_weights: pd.Series,
    waves: pd.Series,
) -> pd.DataFrame:
    rows = []
    target = design.drop(columns="const", errors="ignore")
    # Stabilized weights retain the observed wave distribution. Compare with an
    # eligible-row target standardized to that same distribution.
    observed_counts = waves.loc[observed_mask].value_counts()
    eligible_counts = waves.value_counts()
    wave_factors = (observed_counts / eligible_counts).to_dict()
    target_weights = waves.map(wave_factors).to_numpy(float)
    obs = observed_mask.to_numpy(bool)
    weights = observed_weights.loc[observed_mask].to_numpy(float)
    for column in target.columns:
        values = target[column].to_numpy(float)
        sd = float(np.std(values, ddof=0))
        if sd < 1e-12:
            continue
        target_mean = weighted_mean(values, target_weights)
        observed_mean = float(np.mean(values[obs]))
        weighted_observed_mean = weighted_mean(values[obs], weights)
        rows.append(
            {
                "predictor": column,
                "target_mean": target_mean,
                "observed_mean": observed_mean,
                "weighted_observed_mean": weighted_observed_mean,
                "smd_unweighted_observed_vs_target": (observed_mean - target_mean) / sd,
                "smd_weighted_observed_vs_target": (weighted_observed_mean - target_mean) / sd,
            }
        )
    return pd.DataFrame(rows).sort_values(
        "smd_unweighted_observed_vs_target", key=lambda s: s.abs(), ascending=False
    )


def enriched_observation_weighting(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    eligible = add_selection_predictors(data)
    eligible = eligible.dropna(subset=["ID", "city_cluster", "wave", CHAP, ACAG]).copy()
    design = encoded_selection_design(eligible)
    model = sm.GLM(
        eligible["outcome_observed"].to_numpy(float),
        design.to_numpy(float),
        family=sm.families.Binomial(),
    ).fit(maxiter=250, disp=0)
    propensity = np.clip(model.predict(design.to_numpy(float)), 0.03, 0.995)
    numerator = eligible.groupby("wave")["outcome_observed"].transform("mean").to_numpy(float)
    eligible["enriched_stabilized_weight"] = numerator / propensity
    observed = eligible.loc[eligible["outcome_observed"].eq(1)].copy()
    lower, upper = np.quantile(observed["enriched_stabilized_weight"], [0.01, 0.99])
    observed["enriched_stabilized_weight"] = observed["enriched_stabilized_weight"].clip(lower, upper)
    rows = []
    for exposure, product in [(CHAP, "ChinaHighPM2.5 V4"), (ACAG, "ACAG V6.GL.03")]:
        rows.append(
            fit_observation_weighted_fe(
                observed,
                exposure,
                product,
                observed["enriched_stabilized_weight"],
                "Enriched stabilized inverse-probability-of-outcome-observation weighted FE",
            )
        )
    balance = balance_diagnostics(
        design,
        eligible["outcome_observed"].eq(1),
        observed["enriched_stabilized_weight"],
        eligible["wave"],
    )
    diagnostics = pd.DataFrame(
        [
            {
                "eligible_records": int(len(eligible)),
                "observed_records": int(eligible["outcome_observed"].sum()),
                "observed_percent": float(100 * eligible["outcome_observed"].mean()),
                "propensity_min": float(np.min(propensity)),
                "propensity_p01": float(np.quantile(propensity, 0.01)),
                "propensity_median": float(np.median(propensity)),
                "propensity_p99": float(np.quantile(propensity, 0.99)),
                "propensity_max": float(np.max(propensity)),
                "weight_cap_p01": float(lower),
                "weight_cap_p99": float(upper),
                "weight_mean_after_cap": float(observed["enriched_stabilized_weight"].mean()),
                "weight_min_after_cap": float(observed["enriched_stabilized_weight"].min()),
                "weight_max_after_cap": float(observed["enriched_stabilized_weight"].max()),
                "max_abs_smd_before": float(balance["smd_unweighted_observed_vs_target"].abs().max()),
                "max_abs_smd_after": float(balance["smd_weighted_observed_vs_target"].abs().max()),
                "selection_model": (
                    "wave, province, age, sex, education, rural residence, smoking, BMI, "
                    "wave-1 health and covariates, lagged ADL/mobility/self-rated health, "
                    "lagged outcome observation, and prior observed-wave count; missing indicators included"
                ),
            }
        ]
    )
    return pd.DataFrame(rows), diagnostics, balance


def build_adjacent_transitions(data: pd.DataFrame) -> pd.DataFrame:
    base = baseline_frame(data)
    current_columns = ["ID", "wave", "age", "city_cluster", OUTCOME]
    future_columns = ["ID", "wave", OUTCOME, CHAP, ACAG]
    current = data[current_columns].copy()
    current["followup_wave"] = current["wave"] + 1
    future = data[future_columns].rename(
        columns={
            "wave": "followup_wave",
            OUTCOME: "followup_adl_any",
            CHAP: f"followup_{CHAP}",
            ACAG: f"followup_{ACAG}",
        }
    )
    transitions = current.merge(
        future,
        on=["ID", "followup_wave"],
        how="inner",
        validate="one_to_one",
    )
    transitions = transitions.merge(base, on="ID", how="left", validate="many_to_one")
    transitions = transitions.loc[
        transitions["wave"].isin([1, 2, 3])
        & transitions[OUTCOME].notna()
        & transitions["followup_adl_any"].notna()
    ].copy()
    return transitions


def fit_transition_lpm(
    transitions: pd.DataFrame,
    exposure: str,
    product: str,
    risk_state: int,
    outcome_label: str,
) -> dict[str, object]:
    followup_exposure = f"followup_{exposure}"
    x = transitions.loc[transitions[OUTCOME].eq(risk_state)].dropna(
        subset=[
            "followup_adl_any",
            followup_exposure,
            "age",
            "baseline_ragender",
            "baseline_raeducl",
            "city_cluster",
            "followup_wave",
        ]
    ).copy()
    x["age_centered_10"] = (x["age"] - x["age"].mean()) / 10.0
    x["age_centered_10_sq"] = x["age_centered_10"] ** 2
    wave = pd.get_dummies(x["followup_wave"].astype(int), prefix="followup_wave", drop_first=True, dtype=float)
    city = pd.get_dummies(x["city_cluster"], prefix="adm2", drop_first=True, dtype=float)
    sex = pd.get_dummies(x["baseline_ragender"].astype(int), prefix="sex", drop_first=True, dtype=float)
    education = pd.get_dummies(
        x["baseline_raeducl"].astype(int), prefix="education", drop_first=True, dtype=float
    )
    design = pd.concat(
        [
            x[[followup_exposure, "age_centered_10", "age_centered_10_sq"]].reset_index(drop=True),
            wave.reset_index(drop=True),
            sex.reset_index(drop=True),
            education.reset_index(drop=True),
            city.reset_index(drop=True),
        ],
        axis=1,
    )
    design = sm.add_constant(design, has_constant="add")
    fit = sm.OLS(x["followup_adl_any"].to_numpy(float), design.to_numpy(float)).fit(
        cov_type="cluster",
        cov_kwds={"groups": x["city_cluster"], "use_correction": True},
        use_t=True,
    )
    position = list(design.columns).index(followup_exposure)
    ci = fit.conf_int()[position]
    return {
        "transition": outcome_label,
        "risk_state_at_origin": risk_state,
        "product": product,
        "exposure": exposure,
        "effect_measure": "Follow-up ADL probability difference per 10 ug/m3",
        "estimate": float(fit.params[position]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "p_value": float(fit.pvalues[position]),
        "transitions": int(len(x)),
        "participants": int(x["ID"].nunique()),
        "followup_adl_events": int(x["followup_adl_any"].sum()),
        "adm2_clusters": int(x["city_cluster"].nunique()),
        "model": "Pooled LPM with ADM2 and follow-up-wave FE; origin age linear/quadratic; wave-1 sex and education",
    }


def adjacent_transition_analyses(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    transitions = build_adjacent_transitions(data)
    counts = []
    for wave in [1, 2, 3]:
        frame = transitions.loc[transitions["wave"].eq(wave)]
        counts.append(
            {
                "transition": f"wave {wave} to wave {wave + 1}",
                "observed_pairs": int(len(frame)),
                "onset_risk_pairs": int(frame[OUTCOME].eq(0).sum()),
                "onsets": int(((frame[OUTCOME] == 0) & (frame["followup_adl_any"] == 1)).sum()),
                "persistence_risk_pairs": int(frame[OUTCOME].eq(1).sum()),
                "persistent_limitations": int(
                    ((frame[OUTCOME] == 1) & (frame["followup_adl_any"] == 1)).sum()
                ),
                "recoveries": int(
                    ((frame[OUTCOME] == 1) & (frame["followup_adl_any"] == 0)).sum()
                ),
            }
        )
    rows = []
    for exposure, product in [(CHAP, "ChinaHighPM2.5 V4"), (ACAG, "ACAG V6.GL.03")]:
        rows.append(fit_transition_lpm(transitions, exposure, product, 0, "Adjacent-wave ADL onset"))
        rows.append(
            fit_transition_lpm(transitions, exposure, product, 1, "Adjacent-wave ADL persistence")
        )
    return pd.DataFrame(rows), pd.DataFrame(counts)


def fit_pseudo_outcome_fe(x: pd.DataFrame, exposure: str, outcome: pd.Series) -> float:
    work = x[["ID", "wave", "city_cluster", exposure]].copy()
    work["pseudo_outcome"] = outcome.to_numpy(float)
    sizes = work.groupby("ID").size()
    work = work.loc[work["ID"].isin(sizes.index[sizes >= 2])].copy()
    demeaned = work[["pseudo_outcome", exposure]] - work.groupby("ID")[["pseudo_outcome", exposure]].transform("mean")
    wave = pd.get_dummies(work["wave"].astype(int), prefix="wave", dtype=float)
    wave_dm = wave - wave.groupby(work["ID"]).transform("mean")
    design = pd.concat([demeaned[[exposure]], wave_dm.iloc[:, :-1]], axis=1)
    fit = sm.OLS(demeaned["pseudo_outcome"].to_numpy(float), design.to_numpy(float)).fit()
    return float(fit.params[0])


def model_supported_residual_iqr_units(x: pd.DataFrame, exposure: str) -> tuple[np.ndarray, float]:
    within_exposure = x[exposure] - x.groupby("ID")[exposure].transform("mean")
    wave = pd.get_dummies(x["wave"].astype(int), prefix="wave", dtype=float)
    wave_dm = wave - wave.groupby(x["ID"]).transform("mean")
    wave_dm = wave_dm.iloc[:, :-1].to_numpy(float)
    gamma = np.linalg.lstsq(wave_dm, within_exposure.to_numpy(float), rcond=None)[0]
    residual = within_exposure.to_numpy(float) - wave_dm @ gamma
    iqr = float(np.quantile(residual, 0.75) - np.quantile(residual, 0.25))
    if iqr <= 0:
        raise RuntimeError("Nonpositive model-supported exposure IQR")
    return residual / iqr, iqr * 10.0


def mnar_pattern_mixture_tipping(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = add_selection_predictors(data)
    eligible = eligible.dropna(subset=["ID", "city_cluster", "wave", CHAP, ACAG]).copy()
    ever_observed = eligible.groupby("ID")["outcome_observed"].transform("sum").gt(0)
    eligible = eligible.loc[ever_observed].copy()
    rows = []
    diagnostics = []
    for exposure, product in [(CHAP, "ChinaHighPM2.5 V4"), (ACAG, "ACAG V6.GL.03")]:
        design = encoded_selection_design(eligible, exposure=exposure).drop(columns="const", errors="ignore")
        observed = eligible["outcome_observed"].eq(1)
        scaler = StandardScaler()
        observed_design = scaler.fit_transform(design.loc[observed].to_numpy(float))
        all_design = scaler.transform(design.to_numpy(float))
        fit = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            tol=1e-8,
        ).fit(observed_design, eligible.loc[observed, OUTCOME].to_numpy(int))
        predicted = np.clip(fit.predict_proba(all_design)[:, 1], 1e-5, 1 - 1e-5)
        logit = np.log(predicted / (1 - predicted))
        residual_iqr_units, residual_iqr_ugm3 = model_supported_residual_iqr_units(eligible, exposure)
        def estimate_at(sensitivity: float) -> float:
            shifted_probability = 1 / (
                1 + np.exp(-(logit + sensitivity * residual_iqr_units))
            )
            pseudo_outcome = eligible[OUTCOME].copy()
            pseudo_outcome.loc[~observed] = shifted_probability[~observed.to_numpy()]
            return fit_pseudo_outcome_fe(eligible, exposure, pseudo_outcome)

        for delta in DELTAS:
            estimate = estimate_at(delta)
            rows.append(
                {
                    "product": product,
                    "exposure": exposure,
                    "differential_mnar_log_odds_shift_per_residual_iqr": delta,
                    "differential_mnar_odds_ratio_per_residual_iqr": math.exp(delta),
                    "residual_iqr_ugm3": residual_iqr_ugm3,
                    "pseudo_outcome_fe_estimate_per_10ugm3": estimate,
                    "records": int(len(eligible)),
                    "participants": int(eligible["ID"].nunique()),
                    "observed_outcomes": int(observed.sum()),
                    "missing_outcomes": int((~observed).sum()),
                }
            )
        lower_estimate = estimate_at(-2.0)
        upper_estimate = estimate_at(2.0)
        tipping_gamma = np.nan
        if lower_estimate * upper_estimate < 0:
            tipping_gamma = float(optimize.brentq(estimate_at, -2.0, 2.0, xtol=1e-6))
        diagnostics.append(
            {
                "product": product,
                "prediction_model_converged": bool(np.max(fit.n_iter_) < fit.max_iter),
                "prediction_model_iterations": int(np.max(fit.n_iter_)),
                "observed_calibration_mean": float(predicted[observed.to_numpy()].mean()),
                "observed_outcome_mean": float(eligible.loc[observed, OUTCOME].mean()),
                "gamma_at_zero_coefficient": tipping_gamma,
                "odds_ratio_per_residual_iqr_at_zero_coefficient": (
                    math.exp(tipping_gamma) if np.isfinite(tipping_gamma) else np.nan
                ),
                "interpretation": (
                    "Deterministic differential pattern-mixture tipping diagnostic. Missing outcomes "
                    "equal the regularized-logistic MAR prediction plus a prespecified log-odds shift "
                    "per model-supported residual exposure IQR; point estimates do not include "
                    "imputation or sensitivity-parameter uncertainty."
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def classical_measurement_error_scenarios() -> pd.DataFrame:
    benchmarks = pd.read_csv(DERIVED / "residual_iqr_effects.csv")
    rows = []
    for _, row in benchmarks.iterrows():
        for reliability in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
            rows.append(
                {
                    "product": row["product"],
                    "assumed_classical_reliability_ratio": reliability,
                    "rescaled_estimate_per_10ugm3": row["estimate_per_10ugm3"] / reliability,
                    "rescaled_ci_low": row["ci_low_per_10ugm3"] / reliability,
                    "rescaled_ci_high": row["ci_high_per_10ugm3"] / reliability,
                    "assumption": (
                        "Classical nondifferential exposure error with a prespecified reliability ratio; "
                        "coefficient rescaling under a simple attenuation assumption; the reliability ratio "
                        "is not validation-estimated and no reliability-ratio uncertainty is included. This "
                        "does not address Berkson, correlated, spatially structured, or differential error and "
                        "is not a measurement-error correction."
                    ),
                }
            )
    return pd.DataFrame(rows)


def unmeasured_confounding_sensitivity() -> tuple[pd.DataFrame, pd.DataFrame]:
    benchmarks = pd.read_csv(DERIVED / "residual_iqr_effects.csv")
    cluster_df = 124
    rows = []
    thresholds = []
    critical = 1.979280117873742
    for _, row in benchmarks.iterrows():
        estimate = float(row["estimate_per_10ugm3"])
        se = (float(row["ci_high_per_10ugm3"]) - float(row["ci_low_per_10ugm3"])) / (
            2 * critical
        )
        t_value = estimate / se
        partial_r2 = t_value**2 / (t_value**2 + cluster_df)
        f2 = t_value**2 / cluster_df
        robustness_value = 0.5 * (math.sqrt(f2**2 + 4 * f2) - f2)
        thresholds.append(
            {
                "product": row["product"],
                "estimate": estimate,
                "cluster_se_reconstructed": se,
                "cluster_t": t_value,
                "cluster_df": cluster_df,
                "partial_r2_exposure_outcome_given_model": partial_r2,
                "equal_strength_robustness_value_to_zero": robustness_value,
                "interpretation": (
                    "Heuristic equal-strength omitted-variable calibration using the ADM2-cluster t statistic. "
                    "This is not a formal partial-R2 robustness value for a clustered binary fixed-effects "
                    "design and should not be interpreted causally."
                ),
            }
        )
        for equal_partial_r2 in [0.01, 0.05, 0.10, 0.20]:
            worst_case_bias = se * math.sqrt(cluster_df) * equal_partial_r2 / math.sqrt(
                1 - equal_partial_r2
            )
            rows.append(
                {
                    "product": row["product"],
                    "assumed_equal_partial_r2_with_residual_exposure_and_outcome": equal_partial_r2,
                    "worst_case_bias_toward_zero": worst_case_bias,
                    "bias_adjusted_estimate_toward_zero": math.copysign(
                        max(0.0, abs(estimate) - worst_case_bias), estimate
                    ),
                    "cluster_df": cluster_df,
                    "assumption": (
                        "A single omitted time-varying factor has equal partial R2 with the residualized "
                        "exposure and outcome and is aligned in the direction that reduces the estimate."
                    ),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(thresholds)


def write_summary(
    weighting: pd.DataFrame,
    weighting_qc: pd.DataFrame,
    transitions: pd.DataFrame,
    transition_counts: pd.DataFrame,
    tipping: pd.DataFrame,
    tipping_qc: pd.DataFrame,
    measurement_error: pd.DataFrame,
    confounding_thresholds: pd.DataFrame,
) -> None:
    q = weighting_qc.iloc[0]
    lines = [
        "# Final selection, transition, and quantitative-bias strengthening",
        "",
        "## Enriched outcome-observation weighting",
        "",
        f"- Capped weights: {q['weight_min_after_cap']:.3f} to {q['weight_max_after_cap']:.3f}; mean {q['weight_mean_after_cap']:.3f}.",
        f"- Maximum absolute predictor SMD relative to the eligible-row target: {q['max_abs_smd_before']:.3f} before and {q['max_abs_smd_after']:.3f} after weighting.",
    ]
    for _, row in weighting.iterrows():
        lines.append(
            f"- {row['product']}: {row['estimate']:.6f} ({row['ci_low']:.6f}, {row['ci_high']:.6f}); p={row['p_value']:.6f}."
        )
    lines.extend(["", "## Adjacent-wave ADL transitions", ""])
    for _, row in transitions.iterrows():
        lines.append(
            f"- {row['transition']} / {row['product']}: {row['estimate']:.6f} ({row['ci_low']:.6f}, {row['ci_high']:.6f}); p={row['p_value']:.6f}; {int(row['transitions'])} transitions."
        )
    lines.extend(["", transition_counts.to_markdown(index=False), "", "## MNAR tipping analysis", ""])
    for product, frame in tipping.groupby("product", sort=False):
        formatted = "; ".join(
            f"gamma={row.differential_mnar_log_odds_shift_per_residual_iqr:+.1f}: {row.pseudo_outcome_fe_estimate_per_10ugm3:.4f}"
            for row in frame.itertuples()
        )
        lines.append(f"- {product}: {formatted}.")
    for _, row in tipping_qc.iterrows():
        lines.append(
            f"- {row['product']}: the MAR-based pseudo-outcome coefficient crosses zero at "
            f"gamma={row['gamma_at_zero_coefficient']:.3f}, equivalent to an assumed missing-outcome "
            f"odds ratio of {row['odds_ratio_per_residual_iqr_at_zero_coefficient']:.3f} per residual IQR."
        )
    lines.extend(
        [
            "",
            "The MNAR values are deterministic point-estimate diagnostics, not multiply imputed estimates. Gamma is the assumed differential log-odds shift in a missing outcome per model-supported residual exposure IQR. The scenarios do not identify the true missing-outcome mechanism.",
            "",
            "## Classical exposure-error scenarios",
            "",
        ]
    )
    for product, frame in measurement_error.groupby("product", sort=False):
        low = frame.loc[frame["assumed_classical_reliability_ratio"].eq(0.5)].iloc[0]
        lines.append(
            f"- {product}: at a fixed reliability-ratio scenario of 0.50, the coefficient rescaled under a simple attenuation assumption is {low['rescaled_estimate_per_10ugm3']:.4f} ({low['rescaled_ci_low']:.4f}, {low['rescaled_ci_high']:.4f}). This is not a measurement-error correction and does not resolve nonclassical error."
        )
    lines.extend(["", "## Unmeasured time-varying confounding calibration", ""])
    for _, row in confounding_thresholds.iterrows():
        lines.append(
            f"- {row['product']}: heuristic equal-strength cluster-t calibration to reduce the coefficient to zero "
            f"was {row['equal_strength_robustness_value_to_zero']:.3f}; an omitted factor would need "
            f"approximately this partial R2 with both residual exposure and outcome under the stated "
            f"linear worst-case calibration."
        )
    (DERIVED / "FINAL_SELECTION_TRANSITION_BIAS_SUMMARY.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    data = pd.read_csv(INPUT, low_memory=False)
    if data.duplicated(["ID", "wave"]).any():
        raise RuntimeError("Participant-wave keys are not unique")
    weighting, weighting_qc, balance = enriched_observation_weighting(data)
    transitions, transition_counts = adjacent_transition_analyses(data)
    tipping, tipping_qc = mnar_pattern_mixture_tipping(data)
    measurement_error = classical_measurement_error_scenarios()
    confounding, confounding_thresholds = unmeasured_confounding_sensitivity()

    weighting.to_csv(DERIVED / "enriched_observation_weighting_results.csv", index=False, encoding="utf-8-sig")
    weighting_qc.to_csv(DERIVED / "enriched_observation_weighting_diagnostics.csv", index=False, encoding="utf-8-sig")
    balance.to_csv(DERIVED / "enriched_observation_weighting_balance.csv", index=False, encoding="utf-8-sig")
    transitions.to_csv(DERIVED / "adjacent_adl_transition_models.csv", index=False, encoding="utf-8-sig")
    transition_counts.to_csv(DERIVED / "adjacent_adl_transition_counts.csv", index=False, encoding="utf-8-sig")
    tipping.to_csv(DERIVED / "mnar_pattern_mixture_tipping_results.csv", index=False, encoding="utf-8-sig")
    tipping_qc.to_csv(DERIVED / "mnar_pattern_mixture_tipping_diagnostics.csv", index=False, encoding="utf-8-sig")
    measurement_error.to_csv(DERIVED / "classical_measurement_error_scenarios.csv", index=False, encoding="utf-8-sig")
    confounding.to_csv(DERIVED / "unmeasured_confounding_scenarios.csv", index=False, encoding="utf-8-sig")
    confounding_thresholds.to_csv(
        DERIVED / "unmeasured_confounding_robustness_values.csv", index=False, encoding="utf-8-sig"
    )
    write_summary(
        weighting,
        weighting_qc,
        transitions,
        transition_counts,
        tipping,
        tipping_qc,
        measurement_error,
        confounding_thresholds,
    )

    qc = {
        "enriched_weighting_rows": int(weighting.iloc[0]["person_waves"]),
        "enriched_weight_min": float(weighting_qc.iloc[0]["weight_min_after_cap"]),
        "enriched_weight_max": float(weighting_qc.iloc[0]["weight_max_after_cap"]),
        "max_abs_smd_before": float(weighting_qc.iloc[0]["max_abs_smd_before"]),
        "max_abs_smd_after": float(weighting_qc.iloc[0]["max_abs_smd_after"]),
        "transition_models": int(len(transitions)),
        "mnar_scenarios": int(len(tipping)),
        "measurement_error_scenarios": int(len(measurement_error)),
        "unmeasured_confounding_scenarios": int(len(confounding)),
        "status": "PASS",
    }
    (DERIVED / "final_selection_transition_bias_qc.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(qc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
