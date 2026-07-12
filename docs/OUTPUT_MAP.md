# Manuscript output map

| Manuscript item | Primary public source | Generating script |
|---|---|---|
| Table 1 | `outputs/analysis/primary_sample_characteristics.csv`, `exposure_variation.csv`, `identifying_exposure_variation.csv` | `run_primary_models.py` |
| Table 2 | `outputs/analysis/restructured_model_results.csv`, `outputs/derived/external_product_era5_model_results.csv`, `residual_iqr_effects.csv`, `enriched_observation_weighting_results.csv` | primary, ACAG/ERA5, and focused-sensitivity scripts |
| Figure 1 | `source_data/main/Figure_1_Exposure_Reconstruction_and_Design_Source_Data.csv` | figure-generation layer |
| Figure 2 | `source_data/main/Figure_2_PM25_Coefficient_Forest_Source_Data.csv` | `generate_figures.py` and final layout script |
| Supplementary Table S1 | `outputs/derived/acag_chap_product_agreement.csv` | `build_acag_era5.py` |
| Supplementary Table S2 | aggregate ERA5 support results represented in `source_data/supplementary/Supplementary_Figure_S3_ERA5_Spatial_Support_Source_Data.csv` | `build_acag_era5.py` |
| Supplementary Table S3 | `outputs/derived/external_module_residualized_vif.csv` | `build_acag_era5.py` |
| Supplementary Table S4 | `external_product_era5_model_results.csv` and `restructured_model_results.csv` | ACAG/ERA5 and primary scripts |
| Supplementary Table S5 | product difference, onset, weighting, and transition files in `outputs/derived/` | focused and bias-transition scripts |
| Supplementary Table S6 | `outputs/analysis/restructured_model_results.csv` | `run_primary_models.py` |
| Supplementary Table S7 | `adl_missingness_by_wave.csv`, `enriched_observation_weighting_diagnostics.csv`, and `enriched_observation_weighting_balance.csv` | bias-transition script |
| Supplementary Table S8 | MNAR, measurement-error, and omitted-confounder files in `outputs/derived/` | bias-transition script |
| Supplementary Figures S1-S5 | corresponding CSV files in `source_data/supplementary/` | `generate_figures.py` and final layout script |

The Word manuscript and restricted participant-level inputs are intentionally not distributed in this code repository.

