# City-level PM2.5 exposure products, model specification, and ADL limitation in CHARLS

This repository contains the public, non-identifiable analysis code, aggregate numerical outputs, figure source data, and final figures for:

> **Interpreting city-level PM2.5 coefficients across exposure products and model specifications: a four-wave CHARLS analysis**

The study uses the 2011, 2013, 2015, and 2018 waves of the China Health and Retirement Longitudinal Study (CHARLS). Its central question is whether the analytic exposure contrast and model specification change the magnitude and interpretation of within-person coefficients for activities-of-daily-living (ADL) limitation.

## Analysis scope

- Primary exposure product: ChinaHighPM2.5 version 4.
- External-product sensitivity: ACAG SatPM2.5 V6.GL.03.
- Copollutants: ChinaHighO3 and satellite-derived NO2.
- Meteorology: ERA5-Land, reconstructed at matched ADM2 spatial and temporal support.
- Primary model: participant-fixed-effects linear probability model with wave indicators and ADM2-clustered standard errors.
- Primary analytic support: 68,398 person-waves, 20,636 participants, and 125 matched ADM2 units.
- Primary ChinaHighPM2.5 coefficient: 0.0106 per 10 micrograms/m3 (95% CI -0.0088 to 0.0300).
- ACAG benchmark coefficient: 0.0224 (95% CI 0.0035 to 0.0412); the directly estimated ACAG-minus-ChinaHighPM2.5 difference was 0.0118 (95% CI -0.0054 to 0.0289).

These are product- and model-specific longitudinal coefficients. They are not address-level exposure effects and are not presented as causal estimates.

## Repository structure

```text
pipeline/                  Analysis and figure-generation scripts
outputs/analysis/          Aggregate primary-model outputs
outputs/derived/           Aggregate product, meteorology, selection, and bias outputs
source_data/main/          Source data for Figures 1-2
source_data/supplementary/ Source data for Supplementary Figures S1-S5
figures/main/              Final main figures in PNG and PDF
figures/supplementary/     Final supplementary figures in PNG and PDF
docs/                      Data-access, execution, and output-mapping documentation
tools/                     Public-repository integrity and privacy checks
```

No restricted CHARLS participant-level data, household identifiers, community identifiers, participant addresses, or original geographic linkage files are included.

## Reproduce public figures

The published aggregate outputs are sufficient to rerun the figure-generation layer without CHARLS microdata:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python pipeline/generate_figures.py
python tools/check_repository_integrity.py
```

Generated files are written to `reproduced_figures/`. Small graphical differences can occur across operating systems because of font availability.

## Reproduce statistical analyses

Full model replication requires authorized access to CHARLS participant-level files and the environmental source products. Those files must be placed in the ignored local-data directories described in [docs/DATA_LAYOUT.md](docs/DATA_LAYOUT.md). The execution order and expected outputs are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Data access

CHARLS microdata are available from the CHARLS data portal subject to registration and applicable data-use terms. The repository does not redistribute them. Environmental products remain available from their original providers. See [docs/DATA_ACCESS.md](docs/DATA_ACCESS.md).

## Output-to-manuscript map

The relationship between scripts, result files, main tables, and supplementary items is documented in [docs/OUTPUT_MAP.md](docs/OUTPUT_MAP.md).

## Software

The final workflow used Python 3.14. Package requirements are listed in `requirements.txt`. The code uses fixed random seeds where resampling is performed.

## License

Code is released under the MIT License. Data and third-party environmental products retain their original licenses and terms of use.

