# Reproducibility workflow

## Public-output verification

This layer requires no restricted data:

```bash
python -m pip install -r requirements.txt
python pipeline/generate_figures.py
python tools/check_repository_integrity.py
```

The figure script reads aggregate files under `outputs/` and writes a new package under `reproduced_figures/`.

## Authorized full analysis

After arranging authorized inputs as described in `DATA_LAYOUT.md`, run from the repository root:

```bash
python pipeline/build_city_multipollutant.py
python pipeline/add_population_weighted_exposure.py
python pipeline/build_acag_era5.py
python pipeline/run_primary_models.py
python pipeline/run_focused_sensitivities.py
python pipeline/run_bias_transition_sensitivities.py
python pipeline/generate_figures.py
```

### Script roles

1. `build_city_multipollutant.py` reconstructs ADM2 annual and pre-survey ChinaHighPM2.5, O3, and NO2 summaries and builds the initial linked analysis file.
2. `add_population_weighted_exposure.py` adds fixed-2010 population-weighted ADM2 PM2.5 summaries.
3. `build_acag_era5.py` reconstructs ACAG PM2.5 and ERA5-Land summaries, runs external-product and meteorological-support models, and writes agreement and design diagnostics.
4. `run_primary_models.py` fits the participant- and wave-fixed-effects benchmark, alternative spatial summaries, nonlinear outcome models, regional temporal controls, balanced-panel analyses, and model diagnostics.
5. `run_focused_sensitivities.py` estimates the formal product difference, residual-IQR effects, first-observed onset, initial observation weighting, and paired cluster bootstrap.
6. `run_bias_transition_sensitivities.py` fits enriched observation weighting, adjacent-wave transition models, pattern-mixture tipping-point analyses, measurement-error scenarios, and omitted-confounder calibrations.
7. `generate_figures.py` creates the main and supplementary figure package from aggregate outputs.

### Determinism

The paired-cluster bootstrap uses 2,000 draws with seed `20260712`. Other reported models are deterministic given identical input files and compatible numerical libraries.

### Expected benchmark values

- Primary analytic sample: 68,398 person-waves and 20,636 participants.
- ChinaHighPM2.5 benchmark: 0.0106 per 10 micrograms/m3.
- ACAG benchmark: 0.0224 per 10 micrograms/m3.
- Direct ACAG-minus-ChinaHighPM2.5 difference: 0.0118.
- Residual IQRs: 2.68 micrograms/m3 for ChinaHighPM2.5 and 2.46 micrograms/m3 for ACAG.

