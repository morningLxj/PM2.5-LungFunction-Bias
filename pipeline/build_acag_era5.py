from __future__ import annotations

import calendar
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from shapely import contains_xy

import build_city_multipollutant as base
import run_primary_models as models


ROOT = Path(__file__).resolve().parents[1]
UPGRADE = ROOT / "EXTERNAL_DATA_UPGRADE_20260711"
DERIVED = UPGRADE / "derived"
ACAG_DIR = UPGRADE / "ACAG_V6GL03_0P01_ASIA"
ERA5_DIR = UPGRADE / "ERA5_LAND_ADM2_MONTHLY"
WORLDPOP = UPGRADE / "WORLDPOP_1KM" / "chn_ppp_2010_1km_Aggregated_UNadj.tif"
GADM_JSON = UPGRADE / "GADM" / "gadm41_CHN_2" / "gadm41_CHN_2.json"
LINKAGE = base.LINKAGE
ORIGINAL_ANALYSIS = DERIVED / "charls_multipollutant_analysis_upgrade.csv"
ORIGINAL_CITY_YEAR = DERIVED / "charls_city_year_pm25_o3_no2_2008_2017.csv"
ORIGINAL_WINDOWS = DERIVED / "charls_city_surveywave_multipollutant_windows.csv"
NASA_MONTHLY = (
    ROOT
    / "CLEAN_FINAL"
    / "functional_aging_rescue_20260609"
    / "external_data_downloads_20260609"
    / "meteorology_working"
    / "nasa_power_monthly_points.csv"
)

YEARS = list(range(2008, 2018))
SURVEY_YEARS = [2011, 2013, 2015, 2018]
PM_CHAP = "pm25_adm2_mean_presurvey_ma3_10"
PM_ACAG = "pm25_acag_v6gl03_adm2_mean_presurvey_ma3_10"
O3 = "o3_adm2_mean_presurvey_ma3_10"
NO2 = "no2_adm2_mean_presurvey_ma3_10"
NASA_MET = [
    "temperature_2m_c_presurvey_ma3",
    "relative_humidity_2m_pct_presurvey_ma3",
    "precipitation_corrected_mm_presurvey_ma3",
]
NASA_CORRECTED_MET = [
    "nasa_corrected_temperature_2m_c_presurvey_ma3",
    "nasa_corrected_relative_humidity_pct_presurvey_ma3",
    "nasa_corrected_precipitation_mm_year_presurvey_ma3",
]
ERA5_AREA_MET = [
    "era5land_area_temperature_2m_c_presurvey_ma3",
    "era5land_area_relative_humidity_pct_presurvey_ma3",
    "era5land_area_precipitation_mm_year_presurvey_ma3",
]
ERA5_POP_MET = [
    "era5land_population_temperature_2m_c_presurvey_ma3",
    "era5land_population_relative_humidity_pct_presurvey_ma3",
    "era5land_population_precipitation_mm_year_presurvey_ma3",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    return str(np.asarray(value).ravel()[0])


def coordinate_slice(values: np.ndarray, lower: float, upper: float) -> slice:
    selected = np.flatnonzero((values >= lower) & (values <= upper))
    if not len(selected):
        raise RuntimeError(f"No coordinates between {lower} and {upper}")
    return slice(int(selected.min()), int(selected.max()) + 1)


def build_polygon_cell_masks(
    lat: np.ndarray,
    lon: np.ndarray,
    geometries: dict[str, object],
    gids: list[str],
    latitude_area_weighted: bool = True,
) -> tuple[dict[str, tuple[slice, slice, np.ndarray, np.ndarray]], pd.DataFrame]:
    masks = {}
    rows = []
    for gid in gids:
        geometry = geometries[gid]
        minx, miny, maxx, maxy = geometry.bounds
        yslice = coordinate_slice(lat, miny, maxy)
        xslice = coordinate_slice(lon, minx, maxx)
        sub_lat = lat[yslice]
        sub_lon = lon[xslice]
        yy, xx = np.meshgrid(sub_lat, sub_lon, indexing="ij")
        inside = contains_xy(geometry, xx, yy)
        if not inside.any():
            raise RuntimeError(f"No grid-cell centre inside {gid}")
        if latitude_area_weighted:
            # Regular longitude-latitude grid cells have area proportional to cos(latitude).
            area_weights = np.where(inside, np.cos(np.deg2rad(yy)), 0.0)
        else:
            area_weights = inside.astype(float)
        area_weights = area_weights / area_weights.sum()
        masks[gid] = (yslice, xslice, inside, area_weights)
        rows.append(
            {
                "gadm_gid": gid,
                "grid_cells_inside": int(inside.sum()),
                "grid_weight_sum": float(area_weights.sum()),
            }
        )
    return masks, pd.DataFrame(rows)


def extract_acag(
    geometries: dict[str, object], gids: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    file_qc = []
    reference_lat = reference_lon = None
    masks = None
    mask_qc = None
    for year in YEARS:
        path = ACAG_DIR / f"V6GL03.CNNPM25.AS.{year}01-{year}12.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as handle:
            if set(handle.keys()) != {"PM25", "lat", "lon"}:
                raise RuntimeError(f"Unexpected ACAG variables in {path.name}: {list(handle.keys())}")
            lat = np.asarray(handle["lat"], dtype=float)
            lon = np.asarray(handle["lon"], dtype=float)
            if decode_attr(handle.attrs["TIMECOVERAGE"]) != str(year):
                raise RuntimeError(f"ACAG time coverage mismatch in {path.name}")
            if decode_attr(handle["PM25"].attrs["units"]) != "ug/m3":
                raise RuntimeError(f"ACAG unit mismatch in {path.name}")
            if reference_lat is None:
                reference_lat, reference_lon = lat.copy(), lon.copy()
                masks, mask_qc = build_polygon_cell_masks(
                    lat, lon, geometries, gids, latitude_area_weighted=False
                )
            elif not (np.array_equal(lat, reference_lat) and np.array_equal(lon, reference_lon)):
                raise RuntimeError(f"ACAG grid changed in {year}")
            dataset = handle["PM25"]
            year_values = []
            for gid in gids:
                yslice, xslice, inside, weights = masks[gid]
                values = np.asarray(dataset[yslice, xslice], dtype=float)
                valid = inside & np.isfinite(values)
                coverage = float(weights[valid].sum())
                if coverage < 0.999:
                    raise RuntimeError(f"ACAG coverage below 99.9% for {gid}/{year}: {coverage}")
                mean = float(np.sum(values[valid] * weights[valid]) / coverage)
                records.append(
                    {
                        "gadm_gid": gid,
                        "year": year,
                        "pm25_acag_v6gl03_adm2_mean": mean,
                        "valid_area_weight_coverage": coverage,
                        "grid_cells_inside": int(valid.sum()),
                    }
                )
                year_values.append(mean)
            file_qc.append(
                {
                    "year": year,
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "lat_cells": len(lat),
                    "lon_cells": len(lon),
                    "adm2_mean_min": float(np.min(year_values)),
                    "adm2_mean_median": float(np.median(year_values)),
                    "adm2_mean_max": float(np.max(year_values)),
                }
            )
        print(f"ACAG ADM2 extraction: {year}", flush=True)
    annual = pd.DataFrame(records)
    if len(annual) != 1250 or annual.duplicated(["gadm_gid", "year"]).any():
        raise RuntimeError("ACAG ADM2-year output must contain 1,250 unique rows")
    qc = pd.DataFrame(file_qc).assign(
        minimum_adm2_grid_cells=int(mask_qc["grid_cells_inside"].min()),
        median_adm2_grid_cells=float(mask_qc["grid_cells_inside"].median()),
        maximum_adm2_grid_cells=int(mask_qc["grid_cells_inside"].max()),
    )
    return annual, qc


def build_acag_windows(annual: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gid, group in annual.groupby("gadm_gid"):
        values = group.set_index("year")["pm25_acag_v6gl03_adm2_mean"]
        for survey_year in SURVEY_YEARS:
            exposure_years = [survey_year - 3, survey_year - 2, survey_year - 1]
            if not set(exposure_years).issubset(values.index):
                raise RuntimeError(f"Incomplete ACAG window for {gid}/{survey_year}")
            rows.append(
                {
                    "gadm_gid": gid,
                    "survey_year": survey_year,
                    "window_years": ",".join(map(str, exposure_years)),
                    "pm25_acag_v6gl03_adm2_mean_presurvey_ma3": float(values.loc[exposure_years].mean()),
                }
            )
    windows = pd.DataFrame(rows)
    if len(windows) != 500 or windows.duplicated(["gadm_gid", "survey_year"]).any():
        raise RuntimeError("ACAG window output must contain 500 unique rows")
    return windows


def load_worldpop() -> tuple[np.ndarray, float, float, float, float]:
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(WORLDPOP) as image:
        tags = dict(image.tag_v2)
        population = np.asarray(image, dtype=np.float32).copy()
    tiepoint = tags[33922]
    pixel_scale = tags[33550]
    x_origin = float(tiepoint[3])
    y_origin = float(tiepoint[4])
    dx = float(pixel_scale[0])
    dy = float(pixel_scale[1])
    nodata = float(tags.get(42113, -99999.0))
    population[~np.isfinite(population) | (population == nodata) | (population < 0)] = 0.0
    return population, x_origin, y_origin, dx, dy


def build_population_points(
    population: np.ndarray,
    x_origin: float,
    y_origin: float,
    dx: float,
    dy: float,
    geometries: dict[str, object],
    gids: list[str],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], pd.DataFrame]:
    height, width = population.shape
    output = {}
    rows = []
    for gid in gids:
        geometry = geometries[gid]
        minx, miny, maxx, maxy = geometry.bounds
        c0 = max(0, int(np.floor((minx - x_origin) / dx)))
        c1 = min(width, int(np.ceil((maxx - x_origin) / dx)))
        r0 = max(0, int(np.floor((y_origin - maxy) / dy)))
        r1 = min(height, int(np.ceil((y_origin - miny) / dy)))
        x = x_origin + (np.arange(c0, c1, dtype=float) + 0.5) * dx
        y = y_origin - (np.arange(r0, r1, dtype=float) + 0.5) * dy
        yy, xx = np.meshgrid(y, x, indexing="ij")
        inside = contains_xy(geometry, xx, yy)
        subpopulation = population[r0:r1, c0:c1]
        eligible = inside & np.isfinite(subpopulation) & (subpopulation > 0)
        local_rows, local_cols = np.where(eligible)
        point_y = y[local_rows]
        point_x = x[local_cols]
        weights = subpopulation[eligible].astype(float)
        if not len(weights) or weights.sum() <= 0:
            raise RuntimeError(f"No WorldPop population points for {gid}")
        output[gid] = (point_y, point_x, weights)
        rows.append(
            {
                "gadm_gid": gid,
                "population_cells": int(len(weights)),
                "worldpop_2010_population_sum": float(weights.sum()),
            }
        )
    return output, pd.DataFrame(rows)


def aggregate_bilinear_weights(
    lat: np.ndarray,
    lon: np.ndarray,
    point_y: np.ndarray,
    point_x: np.ndarray,
    point_weights: np.ndarray,
    valid_grid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    if lat[0] > lat[-1]:
        lat_ascending = lat[::-1]
        reverse_lat = True
    else:
        lat_ascending = lat
        reverse_lat = False
    if lon[0] > lon[-1]:
        lon_ascending = lon[::-1]
        reverse_lon = True
    else:
        lon_ascending = lon
        reverse_lon = False
    iy1 = np.clip(np.searchsorted(lat_ascending, point_y, side="right"), 1, len(lat) - 1)
    ix1 = np.clip(np.searchsorted(lon_ascending, point_x, side="right"), 1, len(lon) - 1)
    iy0, ix0 = iy1 - 1, ix1 - 1
    y0, y1 = lat_ascending[iy0], lat_ascending[iy1]
    x0, x1 = lon_ascending[ix0], lon_ascending[ix1]
    wy = np.divide(point_y - y0, y1 - y0, out=np.zeros_like(point_y), where=y1 != y0)
    wx = np.divide(point_x - x0, x1 - x0, out=np.zeros_like(point_x), where=x1 != x0)
    if reverse_lat:
        iy0, iy1 = len(lat) - 1 - iy0, len(lat) - 1 - iy1
    if reverse_lon:
        ix0, ix1 = len(lon) - 1 - ix0, len(lon) - 1 - ix1
    index_matrix = np.vstack(
        [
            iy0 * len(lon) + ix0,
            iy0 * len(lon) + ix1,
            iy1 * len(lon) + ix0,
            iy1 * len(lon) + ix1,
        ]
    ).astype(np.int64)
    coefficient_matrix = np.vstack(
        [
            (1 - wy) * (1 - wx),
            (1 - wy) * wx,
            wy * (1 - wx),
            wy * wx,
        ]
    )
    available = valid_grid_mask.reshape(-1)[index_matrix]
    coefficient_matrix = np.where(available, coefficient_matrix, 0.0)
    denominator = coefficient_matrix.sum(axis=0)
    valid_points = denominator > 0
    coefficient_matrix[:, valid_points] /= denominator[valid_points]
    coefficient_matrix[:, ~valid_points] = 0.0
    source_coverage = float(point_weights[valid_points].sum() / point_weights.sum())
    indices = index_matrix.reshape(-1)
    weights = (coefficient_matrix * point_weights[None, :]).reshape(-1)
    combined = np.bincount(indices, weights=weights, minlength=len(lat) * len(lon))
    nonzero = np.flatnonzero(combined > 0)
    normalized = combined[nonzero] / combined[nonzero].sum()
    return nonzero.astype(np.int64), normalized.astype(float), source_coverage


def build_flat_spatial_weights(
    lat: np.ndarray,
    lon: np.ndarray,
    geometries: dict[str, object],
    gids: list[str],
    population_points: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    valid_grid_mask: np.ndarray,
) -> tuple[dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], pd.DataFrame]:
    area_masks, area_qc = build_polygon_cell_masks(
        lat, lon, geometries, gids, latitude_area_weighted=True
    )
    supports: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"area": {}, "population": {}}
    qc_rows = []
    for gid in gids:
        yslice, xslice, inside, area_weights = area_masks[gid]
        row_indices = np.arange(yslice.start, yslice.stop)[:, None]
        col_indices = np.arange(xslice.start, xslice.stop)[None, :]
        flat = np.broadcast_to(row_indices * len(lon) + col_indices, inside.shape)
        area_indices = flat[inside].astype(np.int64)
        area_raw_weights = area_weights[inside].astype(float)
        area_available = valid_grid_mask.reshape(-1)[area_indices]
        area_source_coverage = float(area_raw_weights[area_available].sum())
        area_indices = area_indices[area_available]
        area_valid_weights = area_raw_weights[area_available]
        area_valid_weights = area_valid_weights / area_valid_weights.sum()
        supports["area"][gid] = (area_indices, area_valid_weights)
        point_y, point_x, point_weights = population_points[gid]
        pop_indices, pop_weights, population_source_coverage = aggregate_bilinear_weights(
            lat, lon, point_y, point_x, point_weights, valid_grid_mask
        )
        supports["population"][gid] = (pop_indices, pop_weights)
        qc_rows.append(
            {
                "gadm_gid": gid,
                "area_grid_cells": int(inside.sum()),
                "population_source_cells": int(len(point_weights)),
                "population_effective_era5_cells": int(len(supports["population"][gid][0])),
                "worldpop_2010_population_sum": float(point_weights.sum()),
                "area_valid_land_weight_coverage": area_source_coverage,
                "population_valid_source_weight_coverage": population_source_coverage,
            }
        )
    return supports, pd.DataFrame(qc_rows).merge(area_qc, on="gadm_gid", validate="one_to_one")


def weighted_flat_mean(
    field: np.ndarray, indices: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    values = field.reshape(-1)[indices]
    valid = np.isfinite(values)
    coverage = float(weights[valid].sum())
    if coverage <= 0:
        return math.nan, 0.0
    return float(np.sum(values[valid] * weights[valid]) / coverage), coverage


def relative_humidity(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    numerator = np.exp((17.625 * dewpoint_c) / (243.04 + dewpoint_c))
    denominator = np.exp((17.625 * temp_c) / (243.04 + temp_c))
    return np.clip(100.0 * numerator / denominator, 0.0, 100.0)


def extract_era5(
    geometries: dict[str, object], gids: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    population, x_origin, y_origin, dx, dy = load_worldpop()
    population_points, population_qc = build_population_points(
        population, x_origin, y_origin, dx, dy, geometries, gids
    )
    monthly_rows = []
    file_qc_rows = []
    reference_lat = reference_lon = None
    supports = None
    support_qc = None
    for year in YEARS:
        path = ERA5_DIR / f"era5_land_monthly_china_{year}.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as handle:
            required = {"valid_time", "latitude", "longitude", "t2m", "d2m", "tp"}
            if not required.issubset(handle.keys()):
                raise RuntimeError(f"Missing ERA5 variables in {path.name}: {required - set(handle.keys())}")
            if "stream\": [\"moda\"]" not in decode_attr(handle.attrs.get("history", "")):
                raise RuntimeError(f"ERA5 file is not monthly averaged daily means: {path.name}")
            lat = np.asarray(handle["latitude"], dtype=float)
            lon = np.asarray(handle["longitude"], dtype=float)
            times = pd.to_datetime(np.asarray(handle["valid_time"], dtype=np.int64), unit="s", utc=True)
            if len(times) != 12 or set(times.month) != set(range(1, 13)) or set(times.year) != {year}:
                raise RuntimeError(f"ERA5 month coverage mismatch for {year}")
            if decode_attr(handle["t2m"].attrs["units"]) != "K":
                raise RuntimeError("ERA5 t2m units must be K")
            if decode_attr(handle["d2m"].attrs["units"]) != "K":
                raise RuntimeError("ERA5 d2m units must be K")
            if decode_attr(handle["tp"].attrs["units"]) != "m":
                raise RuntimeError("ERA5 tp source units must be m/day for stream=moda")
            raw_t2m = np.asarray(handle["t2m"], dtype=float)
            raw_d2m = np.asarray(handle["d2m"], dtype=float)
            tp = np.asarray(handle["tp"], dtype=float)
            if reference_lat is None:
                reference_lat, reference_lon = lat.copy(), lon.copy()
                valid_grid_mask = (
                    np.isfinite(raw_t2m[0])
                    & np.isfinite(raw_d2m[0])
                    & np.isfinite(tp[0])
                )
                supports, support_qc = build_flat_spatial_weights(
                    lat, lon, geometries, gids, population_points, valid_grid_mask
                )
            elif not (np.array_equal(lat, reference_lat) and np.array_equal(lon, reference_lon)):
                raise RuntimeError(f"ERA5 grid changed in {year}")
            t2m = raw_t2m - 273.15
            d2m = raw_d2m - 273.15
            rh = relative_humidity(t2m, d2m)
            for time_index, timestamp in enumerate(times):
                days = calendar.monthrange(year, int(timestamp.month))[1]
                precip_month_mm = tp[time_index] * 1000.0 * days
                for gid in gids:
                    row = {
                        "gadm_gid": gid,
                        "year": year,
                        "month": int(timestamp.month),
                        "days_in_month": days,
                    }
                    for support in ["area", "population"]:
                        indices, weights = supports[support][gid]
                        temp_mean, temp_coverage = weighted_flat_mean(t2m[time_index], indices, weights)
                        rh_mean, rh_coverage = weighted_flat_mean(rh[time_index], indices, weights)
                        precip_mean, precip_coverage = weighted_flat_mean(
                            precip_month_mm, indices, weights
                        )
                        row[f"era5land_{support}_temperature_2m_c"] = temp_mean
                        row[f"era5land_{support}_relative_humidity_pct"] = rh_mean
                        row[f"era5land_{support}_precipitation_month_mm"] = precip_mean
                        row[f"era5land_{support}_minimum_valid_weight_coverage"] = min(
                            temp_coverage, rh_coverage, precip_coverage
                        )
                    monthly_rows.append(row)
            file_qc_rows.append(
                {
                    "year": year,
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "months": len(times),
                    "lat_cells": len(lat),
                    "lon_cells": len(lon),
                    "stream": "moda",
                    "source_t2m_units": "K",
                    "source_d2m_units": "K",
                    "source_tp_effective_units": "m/day",
                }
            )
        print(f"ERA5-Land ADM2 extraction: {year}", flush=True)
    monthly = pd.DataFrame(monthly_rows)
    if len(monthly) != 15_000 or monthly.duplicated(["gadm_gid", "year", "month"]).any():
        raise RuntimeError("ERA5 monthly output must contain 15,000 unique rows")
    qc = pd.DataFrame(file_qc_rows)
    support_qc = support_qc.merge(population_qc, on="gadm_gid", validate="one_to_one")
    return monthly, qc, support_qc


def build_era5_annual_and_windows(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    annual_rows = []
    for (gid, year), group in monthly.groupby(["gadm_gid", "year"]):
        if len(group) != 12 or group["month"].nunique() != 12:
            raise RuntimeError(f"Incomplete ERA5 year for {gid}/{year}")
        days = group["days_in_month"].to_numpy(dtype=float)
        row = {"gadm_gid": gid, "year": int(year)}
        for support in ["area", "population"]:
            row[f"era5land_{support}_temperature_2m_c_annual"] = float(
                np.average(group[f"era5land_{support}_temperature_2m_c"], weights=days)
            )
            row[f"era5land_{support}_relative_humidity_pct_annual"] = float(
                np.average(group[f"era5land_{support}_relative_humidity_pct"], weights=days)
            )
            row[f"era5land_{support}_precipitation_mm_year"] = float(
                group[f"era5land_{support}_precipitation_month_mm"].sum()
            )
            row[f"era5land_{support}_minimum_valid_weight_coverage"] = float(
                group[f"era5land_{support}_minimum_valid_weight_coverage"].min()
            )
        annual_rows.append(row)
    annual = pd.DataFrame(annual_rows)
    if len(annual) != 1250 or annual.duplicated(["gadm_gid", "year"]).any():
        raise RuntimeError("ERA5 annual output must contain 1,250 unique rows")
    window_rows = []
    value_columns = [
        f"era5land_{support}_{variable}"
        for support in ["area", "population"]
        for variable in [
            "temperature_2m_c_annual",
            "relative_humidity_pct_annual",
            "precipitation_mm_year",
        ]
    ]
    for gid, group in annual.groupby("gadm_gid"):
        by_year = group.set_index("year")
        for survey_year in SURVEY_YEARS:
            exposure_years = [survey_year - 3, survey_year - 2, survey_year - 1]
            if not set(exposure_years).issubset(by_year.index):
                raise RuntimeError(f"Incomplete ERA5 window for {gid}/{survey_year}")
            row = {
                "gadm_gid": gid,
                "survey_year": survey_year,
                "window_years": ",".join(map(str, exposure_years)),
            }
            for column in value_columns:
                output_name = column.replace("_annual", "") + "_presurvey_ma3"
                if column.endswith("precipitation_mm_year"):
                    output_name = column + "_presurvey_ma3"
                row[output_name] = float(by_year.loc[exposure_years, column].mean())
            window_rows.append(row)
    windows = pd.DataFrame(window_rows)
    if len(windows) != 500 or windows.duplicated(["gadm_gid", "survey_year"]).any():
        raise RuntimeError("ERA5 window output must contain 500 unique rows")
    return annual, windows


def build_corrected_nasa_windows(cities: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = pd.read_csv(NASA_MONTHLY)
    monthly = monthly.loc[monthly["month"].between(1, 12)].copy()
    linkage = cities[["geo_id", "gadm_gid"]].drop_duplicates("geo_id")
    monthly = monthly.merge(linkage, on="geo_id", how="inner", validate="many_to_one")
    if monthly["geo_id"].nunique() != 126 or monthly["gadm_gid"].nunique() != 125:
        raise RuntimeError("Corrected NASA POWER layer did not retain 126 labels/125 ADM2 units")
    monthly["days_in_month"] = [
        calendar.monthrange(int(year), int(month))[1]
        for year, month in zip(monthly["year"], monthly["month"])
    ]
    monthly["precipitation_month_mm"] = (
        pd.to_numeric(monthly["precipitation_corrected_mm"], errors="coerce")
        * monthly["days_in_month"]
    )
    # The two Harbin source labels use the same locked GADM centroid. Verify
    # equivalence before collapsing 126 labels to 125 spatial units.
    duplicate_gids = linkage.groupby("gadm_gid").size()
    for gid in duplicate_gids.index[duplicate_gids > 1]:
        subset = monthly.loc[monthly["gadm_gid"].eq(gid)]
        spread = subset.groupby(["year", "month"])[
            ["temperature_2m_c", "relative_humidity_2m_pct", "precipitation_month_mm"]
        ].agg(lambda values: float(np.nanmax(values) - np.nanmin(values)))
        if spread.to_numpy(dtype=float).max() > 1e-9:
            raise RuntimeError(f"Duplicate source labels disagree for NASA POWER in {gid}")
    collapsed = (
        monthly.groupby(["gadm_gid", "year", "month"], as_index=False)
        .agg(
            temperature_2m_c=("temperature_2m_c", "mean"),
            relative_humidity_pct=("relative_humidity_2m_pct", "mean"),
            precipitation_month_mm=("precipitation_month_mm", "mean"),
            days_in_month=("days_in_month", "first"),
        )
    )
    annual_rows = []
    for (gid, year), group in collapsed.groupby(["gadm_gid", "year"]):
        if len(group) != 12:
            raise RuntimeError(f"Incomplete corrected NASA POWER year for {gid}/{year}")
        days = group["days_in_month"].to_numpy(dtype=float)
        annual_rows.append(
            {
                "gadm_gid": gid,
                "year": int(year),
                "nasa_corrected_temperature_2m_c_annual": float(
                    np.average(group["temperature_2m_c"], weights=days)
                ),
                "nasa_corrected_relative_humidity_pct_annual": float(
                    np.average(group["relative_humidity_pct"], weights=days)
                ),
                "nasa_corrected_precipitation_mm_year": float(
                    group["precipitation_month_mm"].sum()
                ),
            }
        )
    annual = pd.DataFrame(annual_rows)
    rows = []
    for gid, group in annual.groupby("gadm_gid"):
        by_year = group.set_index("year")
        for survey_year in SURVEY_YEARS:
            exposure_years = [survey_year - 3, survey_year - 2, survey_year - 1]
            row = {
                "gadm_gid": gid,
                "survey_year": survey_year,
                "window_years": ",".join(map(str, exposure_years)),
            }
            for source in [
                "nasa_corrected_temperature_2m_c_annual",
                "nasa_corrected_relative_humidity_pct_annual",
                "nasa_corrected_precipitation_mm_year",
            ]:
                target = source.replace("_annual", "") + "_presurvey_ma3"
                if source.endswith("precipitation_mm_year"):
                    target = source + "_presurvey_ma3"
                row[target] = float(by_year.loc[exposure_years, source].mean())
            rows.append(row)
    windows = pd.DataFrame(rows)
    if len(windows) != 500 or windows.duplicated(["gadm_gid", "survey_year"]).any():
        raise RuntimeError("Corrected NASA POWER windows must contain 500 unique rows")
    return annual, windows


def product_agreement(acag_annual: pd.DataFrame, acag_windows: pd.DataFrame) -> pd.DataFrame:
    chap_annual = (
        pd.read_csv(ORIGINAL_CITY_YEAR)[["gadm_gid", "year", "pm25_adm2_mean"]]
        .drop_duplicates(["gadm_gid", "year"])
    )
    annual = chap_annual.merge(acag_annual, on=["gadm_gid", "year"], validate="one_to_one")
    chap_windows = (
        pd.read_csv(ORIGINAL_WINDOWS)[
            ["gadm_gid", "survey_year", "pm25_adm2_mean_presurvey_ma3"]
        ].drop_duplicates(["gadm_gid", "survey_year"])
    )
    windows = chap_windows.merge(
        acag_windows[["gadm_gid", "survey_year", "pm25_acag_v6gl03_adm2_mean_presurvey_ma3"]],
        on=["gadm_gid", "survey_year"],
        validate="one_to_one",
    )

    def metrics(frame: pd.DataFrame, chap: str, acag: str, level: str) -> dict[str, object]:
        difference = frame[acag] - frame[chap]
        return {
            "comparison_level": level,
            "n": len(frame),
            "pearson_r": float(frame[[chap, acag]].corr().iloc[0, 1]),
            "mean_acag_minus_chap": float(difference.mean()),
            "sd_acag_minus_chap": float(difference.std(ddof=1)),
            "mae": float(difference.abs().mean()),
            "rmse": float(np.sqrt(np.mean(difference**2))),
            "chap_sd": float(frame[chap].std(ddof=1)),
            "acag_sd": float(frame[acag].std(ddof=1)),
            "chap_iqr": float(frame[chap].quantile(0.75) - frame[chap].quantile(0.25)),
            "acag_iqr": float(frame[acag].quantile(0.75) - frame[acag].quantile(0.25)),
        }

    rows = [
        metrics(annual, "pm25_adm2_mean", "pm25_acag_v6gl03_adm2_mean", "ADM2-year raw"),
        metrics(
            windows,
            "pm25_adm2_mean_presurvey_ma3",
            "pm25_acag_v6gl03_adm2_mean_presurvey_ma3",
            "ADM2-survey-window raw",
        ),
    ]
    demeaned = windows.copy()
    for column in ["pm25_adm2_mean_presurvey_ma3", "pm25_acag_v6gl03_adm2_mean_presurvey_ma3"]:
        demeaned[column] = demeaned[column] - demeaned.groupby("gadm_gid")[column].transform("mean")
    rows.append(
        metrics(
            demeaned,
            "pm25_adm2_mean_presurvey_ma3",
            "pm25_acag_v6gl03_adm2_mean_presurvey_ma3",
            "Within-ADM2 demeaned survey-window",
        )
    )
    two_way = windows.copy()
    for column in ["pm25_adm2_mean_presurvey_ma3", "pm25_acag_v6gl03_adm2_mean_presurvey_ma3"]:
        two_way[column] = (
            two_way[column]
            - two_way.groupby("gadm_gid")[column].transform("mean")
            - two_way.groupby("survey_year")[column].transform("mean")
            + two_way[column].mean()
        )
    rows.append(
        metrics(
            two_way,
            "pm25_adm2_mean_presurvey_ma3",
            "pm25_acag_v6gl03_adm2_mean_presurvey_ma3",
            "ADM2-and-wave residualized survey-window",
        )
    )
    return pd.DataFrame(rows)


def meteorology_agreement(data: pd.DataFrame) -> pd.DataFrame:
    city_wave = data.drop_duplicates(["gadm_gid", "year"]).copy()
    pairs = [
        (NASA_CORRECTED_MET[0], ERA5_POP_MET[0], "Temperature: ERA5 population vs corrected NASA centroid"),
        (NASA_CORRECTED_MET[1], ERA5_POP_MET[1], "Relative humidity: ERA5 population vs corrected NASA centroid"),
        (NASA_CORRECTED_MET[2], ERA5_POP_MET[2], "Precipitation: ERA5 population vs corrected NASA centroid"),
        (ERA5_AREA_MET[0], ERA5_POP_MET[0], "Temperature: ERA5 population vs area"),
        (ERA5_AREA_MET[1], ERA5_POP_MET[1], "Relative humidity: ERA5 population vs area"),
        (ERA5_AREA_MET[2], ERA5_POP_MET[2], "Precipitation: ERA5 population vs area"),
    ]
    rows = []
    for left, right, label in pairs:
        complete = city_wave[["gadm_gid", "year", left, right]].dropna().copy()
        difference = complete[right] - complete[left]
        raw_r = complete[[left, right]].corr().iloc[0, 1]
        for column in [left, right]:
            complete[column] = (
                complete[column]
                - complete.groupby("gadm_gid")[column].transform("mean")
                - complete.groupby("year")[column].transform("mean")
                + complete[column].mean()
            )
        rows.append(
            {
                "comparison": label,
                "n": len(complete),
                "raw_pearson_r": float(raw_r),
                "adm2_and_wave_residual_pearson_r": float(complete[[left, right]].corr().iloc[0, 1]),
                "mean_right_minus_left": float(difference.mean()),
                "sd_right_minus_left": float(difference.std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def residual_vif(data: pd.DataFrame, columns: list[str], product_label: str) -> pd.DataFrame:
    x = models.prepare_repeated(data, "adl_any", columns)
    transformed = models.within(x, columns)
    wave = pd.get_dummies(x["wave"].astype(int), drop_first=True, dtype=float)
    wave = wave - wave.groupby(x["ID"]).transform("mean")
    residuals = []
    for column in columns:
        fitted = np.linalg.lstsq(wave.to_numpy(), transformed[column].to_numpy(), rcond=None)[0]
        residuals.append(transformed[column].to_numpy() - wave.to_numpy() @ fitted)
    matrix = np.column_stack(residuals)
    matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0, ddof=1)
    correlation = np.corrcoef(matrix, rowvar=False)
    inverse = np.linalg.pinv(correlation)
    condition_number = float(np.linalg.cond(matrix))
    return pd.DataFrame(
        {
            "pm25_product": product_label,
            "term": columns,
            "vif_participant_and_wave_residualized": np.diag(inverse),
            "standardized_design_condition_number": condition_number,
            "person_waves": len(x),
            "participants": x["ID"].nunique(),
        }
    )


def integrate_and_analyze(
    acag_windows: pd.DataFrame,
    era5_windows: pd.DataFrame,
    nasa_corrected_windows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(ORIGINAL_ANALYSIS, low_memory=False)
    original_rows = len(data)
    original_id_wave = data[["ID", "wave"]].astype(str).agg("|".join, axis=1)
    data = data.merge(
        acag_windows.drop(columns=["window_years"]),
        left_on=["gadm_gid", "year"],
        right_on=["gadm_gid", "survey_year"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_acag"),
    ).drop(columns=["survey_year_acag"], errors="ignore")
    data = data.merge(
        era5_windows.drop(columns=["window_years"]),
        left_on=["gadm_gid", "year"],
        right_on=["gadm_gid", "survey_year"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_era5"),
    ).drop(columns=["survey_year_era5"], errors="ignore")
    data = data.merge(
        nasa_corrected_windows.drop(columns=["window_years"]),
        left_on=["gadm_gid", "year"],
        right_on=["gadm_gid", "survey_year"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_nasa_corrected"),
    ).drop(columns=["survey_year_nasa_corrected"], errors="ignore")
    if len(data) != original_rows:
        raise RuntimeError("External-module merge changed participant-wave row count")
    if not original_id_wave.equals(data[["ID", "wave"]].astype(str).agg("|".join, axis=1)):
        raise RuntimeError("External-module merge changed participant-wave order or keys")
    required = [
        "pm25_acag_v6gl03_adm2_mean_presurvey_ma3",
        *ERA5_AREA_MET,
        *ERA5_POP_MET,
        *NASA_CORRECTED_MET,
    ]
    if data.loc[data["year"].isin(SURVEY_YEARS), required].isna().any().any():
        raise RuntimeError("Missing ACAG or ERA5 value after participant-wave merge")
    for source in [
        "pm25_adm2_mean_presurvey_ma3",
        "o3_adm2_mean_presurvey_ma3",
        "no2_adm2_mean_presurvey_ma3",
    ]:
        data[f"{source}_10"] = pd.to_numeric(data[source], errors="coerce") / 10.0
    data[PM_ACAG] = data["pm25_acag_v6gl03_adm2_mean_presurvey_ma3"] / 10.0
    output_data = DERIVED / "charls_multiproduct_era5_analysis_upgrade.csv"
    data.to_csv(output_data, index=False, encoding="utf-8-sig")

    result_rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []

    def fit(
        label: str,
        exposure: str,
        summary: str,
        temporal: str = "wave",
        covariates: list[str] | None = None,
        balanced: bool = False,
        cluster_col: str = "city_cluster",
        cluster_level: str = "ADM2",
        exposures: list[str] | None = None,
    ) -> None:
        terms = exposures if exposures is not None else [exposure]
        rows, diag = models.fit_linear_fe(
            data,
            "adl_any",
            terms,
            temporal,
            label,
            summary,
            additional_covariates=covariates,
            balanced=balanced,
            cluster_col=cluster_col,
            cluster_level=cluster_level,
        )
        result_rows.extend(rows)
        diagnostics.append(diag)

    fit("External ACAG product LPM", PM_ACAG, "ACAG V6.GL.03 ADM2 area mean")
    for temporal, label in [
        ("wave+province-wave", "External ACAG province-by-wave FE sensitivity"),
        ("wave+province-trend", "External ACAG province-specific linear-trend sensitivity"),
        ("wave+city-trend", "External ACAG ADM2-specific linear-trend sensitivity"),
    ]:
        fit(label, PM_ACAG, "ACAG V6.GL.03 ADM2 area mean", temporal=temporal)
    fit(
        "External ACAG province-cluster sensitivity",
        PM_ACAG,
        "ACAG V6.GL.03 ADM2 area mean",
        cluster_col="province",
        cluster_level="Province",
    )
    fit(
        "External ACAG balanced four-wave LPM",
        PM_ACAG,
        "ACAG V6.GL.03 ADM2 area mean",
        balanced=True,
    )
    result_rows.append(
        models.fit_conditional_logit(
            data,
            "adl_any",
            PM_ACAG,
            spatial_summary="ACAG V6.GL.03 ADM2 area mean",
            model_label="External ACAG conditional logistic FE",
        )
    )

    fit("CHAP plus corrected NASA POWER meteorology LPM", PM_CHAP, "CHAP V4 ADM2 area mean", covariates=NASA_CORRECTED_MET)
    fit("CHAP plus ERA5-Land area meteorology LPM", PM_CHAP, "CHAP V4 ADM2 area mean", covariates=ERA5_AREA_MET)
    fit("CHAP plus ERA5-Land population meteorology LPM", PM_CHAP, "CHAP V4 ADM2 area mean", covariates=ERA5_POP_MET)
    fit("ACAG plus ERA5-Land population meteorology LPM", PM_ACAG, "ACAG V6.GL.03 ADM2 area mean", covariates=ERA5_POP_MET)
    fit("ACAG plus corrected NASA POWER meteorology LPM", PM_ACAG, "ACAG V6.GL.03 ADM2 area mean", covariates=NASA_CORRECTED_MET)
    fit(
        "CHAP multipollutant plus corrected NASA POWER meteorology LPM",
        PM_CHAP,
        "CHAP V4 ADM2 area mean",
        covariates=NASA_CORRECTED_MET,
        exposures=[PM_CHAP, O3, NO2],
    )
    fit(
        "CHAP multipollutant plus ERA5-Land population meteorology LPM",
        PM_CHAP,
        "CHAP V4 ADM2 area mean",
        covariates=ERA5_POP_MET,
        exposures=[PM_CHAP, O3, NO2],
    )
    fit(
        "ACAG multipollutant plus ERA5-Land population meteorology LPM",
        PM_ACAG,
        "ACAG V6.GL.03 ADM2 area mean",
        covariates=ERA5_POP_MET,
        exposures=[PM_ACAG, O3, NO2],
    )
    fit(
        "ACAG multipollutant plus corrected NASA POWER meteorology LPM",
        PM_ACAG,
        "ACAG V6.GL.03 ADM2 area mean",
        covariates=NASA_CORRECTED_MET,
        exposures=[PM_ACAG, O3, NO2],
    )

    results = pd.DataFrame(result_rows)
    diagnostics_df = pd.DataFrame(diagnostics)
    primary_acag = results.loc[
        (results["model"] == "External ACAG product LPM") & (results["term"] == PM_ACAG)
    ].iloc[0]
    if (
        int(primary_acag["person_waves"]) != 68_398
        or int(primary_acag["participants"]) != 20_636
        or int(primary_acag["adm2_clusters"]) != 125
    ):
        raise RuntimeError("ACAG external product did not retain the primary CHAP analysis sample")
    vif = pd.concat(
        [
            residual_vif(data, [PM_CHAP, O3, NO2, *ERA5_POP_MET], "ChinaHighPM2.5 V4"),
            residual_vif(data, [PM_ACAG, O3, NO2, *ERA5_POP_MET], "ACAG V6.GL.03"),
        ],
        ignore_index=True,
    )
    return data, results, diagnostics_df, vif


def write_provenance(
    acag_qc: pd.DataFrame,
    era5_file_qc: pd.DataFrame,
    era5_support_qc: pd.DataFrame,
    acag_agreement: pd.DataFrame,
    met_agreement: pd.DataFrame,
    results: pd.DataFrame,
) -> None:
    era5_request = json.loads((ERA5_DIR / "request_metadata.json").read_text(encoding="utf-8"))
    acag_primary = results.loc[
        (results["model"] == "External ACAG product LPM") & (results["term"] == PM_ACAG)
    ].iloc[0]
    era5_chap = results.loc[
        (results["model"] == "CHAP plus ERA5-Land population meteorology LPM")
        & (results["term"] == PM_CHAP)
    ].iloc[0]
    lines = [
        "# ACAG PM2.5 external-product and ERA5-Land ADM2 meteorology modules",
        "",
        "## ACAG external PM2.5 product",
        "",
        "- Product: ACAG SatPM2.5 V6.GL.03 CNN annual PM2.5, Asia, 0.01 degree.",
        "- Years: 2008-2017; units: ug/m3; nominal resolution approximately 1 km.",
        "- Official access: AWS Registry of Open Data, s3://satpmdata/V6GL03/FineResolution/AS/Annual/.",
        "- License: CC BY 4.0.",
        "- Aggregation: arithmetic mean of ACAG grid-cell centres inside each locked GADM 4.1 ADM2 polygon, matching the ChinaHighPM2.5 ADM2 summary definition.",
        "- Exposure window: mean of the three complete calendar years before each CHARLS survey.",
        f"- Files verified: {len(acag_qc)}; minimum ADM2 cells: {int(acag_qc['minimum_adm2_grid_cells'].min())}.",
        f"- External-product LPM: {acag_primary['estimate']:.6f} ({acag_primary['ci_low']:.6f}, {acag_primary['ci_high']:.6f}); p={acag_primary['p_value']:.6f}.",
        "",
        "## ERA5-Land ADM2 meteorology",
        "",
        "- Product: ERA5-Land monthly averaged reanalysis (stream=moda), 0.1 degree.",
        "- Years: 2008-2017; variables: 2m temperature, 2m dewpoint temperature, and total precipitation.",
        "- Official dataset DOI: https://doi.org/10.24381/cds.68d2bb30.",
        f"- CDS request: product_type={era5_request['product_type']}; area={era5_request['area_north_west_south_east']}; data_format={era5_request['data_format']}; download_format={era5_request['download_format']}.",
        "- Temperature and dewpoint were converted from K to C before relative humidity was calculated for each grid-month.",
        "- Total precipitation was converted from m/day to monthly mm as tp x 1000 x days_in_month.",
        "- ADM2 summaries were calculated as latitude-area-weighted means and as fixed-2010 WorldPop population-weighted bilinear summaries.",
        f"- WorldPop 2010 source SHA256: {sha256(WORLDPOP)}.",
        "- Annual temperature and humidity used month-length weighting; annual precipitation was the sum of monthly totals.",
        "- The pre-survey MA3 was the mean of the three complete annual summaries before each survey.",
        f"- Files verified: {len(era5_file_qc)}; minimum area grid cells: {int(era5_support_qc['area_grid_cells'].min())}; minimum population source cells: {int(era5_support_qc['population_source_cells'].min())}.",
        f"- Minimum ERA5 valid-land area weight: {era5_support_qc['area_valid_land_weight_coverage'].min():.6f}; minimum WorldPop weight with at least one valid ERA5-Land neighbour: {era5_support_qc['population_valid_source_weight_coverage'].min():.6f}.",
        f"- CHAP plus population-weighted ERA5-Land meteorology LPM: {era5_chap['estimate']:.6f} ({era5_chap['ci_low']:.6f}, {era5_chap['ci_high']:.6f}); p={era5_chap['p_value']:.6f}.",
        "- A corrected NASA POWER centroid diagnostic excluded the API annual-summary row and converted monthly mean daily precipitation rates to monthly totals; legacy unconverted precipitation results are invalid and are not used in the manuscript.",
        "",
        "## Interpretation boundary",
        "",
        "ACAG is a methodologically distinct external product, not a fully independent validation: both ACAG and ChinaHighPM2.5 use combinations of satellite, model, and monitor information. ERA5-Land variables are ADM2 ambient summaries rather than personal meteorological exposures. Neither module changes the primary CHAP exposure by selecting the product that yields the strongest association.",
        "",
        "## Key agreement summaries",
        "",
        acag_agreement.to_markdown(index=False),
        "",
        met_agreement.to_markdown(index=False),
    ]
    (DERIVED / "ACAG_ERA5_MODULES_PROVENANCE_AND_QC.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    cities = base.load_city_linkage()
    geometries = base.load_geometries(cities)
    gids = sorted(cities["gadm_gid"].unique())
    if len(gids) != 125:
        raise RuntimeError(f"Expected 125 locked ADM2 units, found {len(gids)}")

    acag_annual, acag_qc = extract_acag(geometries, gids)
    acag_windows = build_acag_windows(acag_annual)
    monthly, era5_file_qc, era5_support_qc = extract_era5(geometries, gids)
    era5_annual, era5_windows = build_era5_annual_and_windows(monthly)
    nasa_corrected_annual, nasa_corrected_windows = build_corrected_nasa_windows(cities)

    acag_annual.to_csv(DERIVED / "acag_v6gl03_adm2_year_pm25_2008_2017.csv", index=False, encoding="utf-8-sig")
    acag_windows.to_csv(DERIVED / "acag_v6gl03_adm2_surveywave_pm25_windows.csv", index=False, encoding="utf-8-sig")
    acag_qc.to_csv(DERIVED / "acag_v6gl03_file_and_grid_qc.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(DERIVED / "era5_land_adm2_monthly_2008_2017.csv", index=False, encoding="utf-8-sig")
    era5_annual.to_csv(DERIVED / "era5_land_adm2_year_2008_2017.csv", index=False, encoding="utf-8-sig")
    era5_windows.to_csv(DERIVED / "era5_land_adm2_surveywave_windows.csv", index=False, encoding="utf-8-sig")
    era5_file_qc.to_csv(DERIVED / "era5_land_file_qc.csv", index=False, encoding="utf-8-sig")
    era5_support_qc.to_csv(DERIVED / "era5_land_spatial_support_qc.csv", index=False, encoding="utf-8-sig")
    nasa_corrected_annual.to_csv(DERIVED / "nasa_power_corrected_adm2_year.csv", index=False, encoding="utf-8-sig")
    nasa_corrected_windows.to_csv(DERIVED / "nasa_power_corrected_adm2_surveywave_windows.csv", index=False, encoding="utf-8-sig")

    data, results, diagnostics, vif = integrate_and_analyze(
        acag_windows, era5_windows, nasa_corrected_windows
    )
    agreement = product_agreement(acag_annual, acag_windows)
    met_agreement = meteorology_agreement(data)
    results.to_csv(DERIVED / "external_product_era5_model_results.csv", index=False, encoding="utf-8-sig")
    diagnostics.to_csv(DERIVED / "external_product_era5_model_diagnostics.csv", index=False, encoding="utf-8-sig")
    vif.to_csv(DERIVED / "external_module_residualized_vif.csv", index=False, encoding="utf-8-sig")
    agreement.to_csv(DERIVED / "acag_chap_product_agreement.csv", index=False, encoding="utf-8-sig")
    met_agreement.to_csv(DERIVED / "era5_nasa_meteorology_agreement.csv", index=False, encoding="utf-8-sig")

    summary = {
        "date": "2026-07-12",
        "locked_gadm_adm2": len(gids),
        "gadm_geometry_sha256": sha256(GADM_JSON),
        "linkage_sha256": sha256(LINKAGE),
        "acag_adm2_year_rows": len(acag_annual),
        "acag_window_rows": len(acag_windows),
        "era5_adm2_month_rows": len(monthly),
        "era5_adm2_year_rows": len(era5_annual),
        "era5_window_rows": len(era5_windows),
        "analysis_rows": len(data),
        "analysis_participants": int(data["ID"].nunique()),
        "model_result_rows": len(results),
        "minimum_acag_area_coverage": float(acag_annual["valid_area_weight_coverage"].min()),
        "minimum_era5_area_coverage": float(monthly["era5land_area_minimum_valid_weight_coverage"].min()),
        "minimum_era5_population_coverage": float(monthly["era5land_population_minimum_valid_weight_coverage"].min()),
        "minimum_era5_area_valid_land_source_weight": float(
            era5_support_qc["area_valid_land_weight_coverage"].min()
        ),
        "minimum_era5_population_valid_source_weight": float(
            era5_support_qc["population_valid_source_weight_coverage"].min()
        ),
    }
    (DERIVED / "external_modules_qc_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_provenance(acag_qc, era5_file_qc, era5_support_qc, agreement, met_agreement, results)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
