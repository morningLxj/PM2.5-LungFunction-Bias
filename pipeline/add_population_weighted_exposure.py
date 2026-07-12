from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from shapely import contains_xy
from shapely.geometry import shape


ROOT = Path(__file__).resolve().parents[1]
UPGRADE = ROOT / "EXTERNAL_DATA_UPGRADE_20260711"
DERIVED = UPGRADE / "derived"
POPULATION = UPGRADE / "WORLDPOP_1KM" / "chn_ppp_2010_1km_Aggregated_UNadj.tif"
PM_DIR = UPGRADE / "CHAP_PM25_Y1K"
GADM_JSON = UPGRADE / "GADM" / "gadm41_CHN_2" / "gadm41_CHN_2.json"
LINKAGE = (
    ROOT
    / "CLEAN_FINAL"
    / "functional_aging_rescue_20260609"
    / "external_data_downloads_20260609"
    / "meteorology_working"
    / "charls_community_city_centroids_GADM_linkage.csv"
)
CITY_YEAR = DERIVED / "charls_city_year_pm25_o3_no2_2008_2017.csv"
WINDOWS = DERIVED / "charls_city_surveywave_multipollutant_windows.csv"
ANALYSIS_READY = DERIVED / "charls_multipollutant_analysis_upgrade.csv"
YEARS = list(range(2008, 2018))
SURVEY_YEARS = [2011, 2013, 2015, 2018]

EXPECTED_POPULATION_SHA256 = "5AD22C64D4421E17F825A80F0FD61573F170A3B796E9D624485F43B615618DE8"
EXPECTED_PM_MD5 = {
    2008: "6f874ede13910e1875875537a084e571",
    2009: "dcb2b47146b6fa8e2da9f5c47d547907",
    2010: "b52874277d6e376ab4d89a5f9a106471",
    2011: "5a944e71a03127ef6dcca4eddfe8de47",
    2012: "fee023f9ef76dbb7c4e1c3dc804abeac",
    2013: "076811cf62dc70aee8b5b3b57ffce2e6",
    2014: "e8b2a8567b3e7112b108cda6fcdfd7f4",
    2015: "ba03a02bb4e4082aa993ff8387e28eaa",
    2016: "5b93a3cba04c910f32420b5069eff06b",
    2017: "cf570537f85d45ef3501305354ef997e",
}


def checksum(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_city_linkage() -> pd.DataFrame:
    link = pd.read_csv(LINKAGE)
    keep = ["province", "city", "geo_id", "latitude", "longitude", "gadm_gid", "match_quality"]
    cities = link[keep].drop_duplicates("geo_id").copy()
    neijiang = cities["geo_id"].eq("四川省|内江市")
    if neijiang.any():
        payload = json.loads(GADM_JSON.read_text(encoding="utf-8"))
        feature = next(item for item in payload["features"] if item["properties"]["GID_2"] == "CHN.26.15_1")
        centroid = shape(feature["geometry"]).centroid
        cities.loc[neijiang, "gadm_gid"] = "CHN.26.15_1"
        cities.loc[neijiang, "longitude"] = centroid.x
        cities.loc[neijiang, "latitude"] = centroid.y
        cities.loc[neijiang, "match_quality"] = "manual GADM duplicate adjudication"
    if len(cities) != 126 or cities[["latitude", "longitude", "gadm_gid"]].isna().any().any():
        raise RuntimeError("Expected 126 fully linked CHARLS cities")
    return cities.sort_values("geo_id").reset_index(drop=True)


def load_geometries(cities: pd.DataFrame) -> dict[str, object]:
    payload = json.loads(GADM_JSON.read_text(encoding="utf-8"))
    geometries = {
        feature["properties"]["GID_2"]: shape(feature["geometry"])
        for feature in payload["features"]
    }
    missing = sorted(set(cities["gadm_gid"]) - set(geometries))
    if missing:
        raise RuntimeError(f"Missing GADM geometries: {missing}")
    return geometries


def load_population() -> tuple[np.ndarray, float, float, float, float, float, dict[int, object]]:
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(POPULATION) as image:
        tags = dict(image.tag_v2)
        population = np.asarray(image, dtype=np.float32).copy()
    tiepoint = tags[33922]
    pixel_scale = tags[33550]
    x_origin = float(tiepoint[3])
    y_origin = float(tiepoint[4])
    x_resolution = float(pixel_scale[0])
    y_resolution = float(pixel_scale[1])
    nodata = float(tags.get(42113, -99999.0))
    population[~np.isfinite(population) | (population == nodata) | (population < 0)] = 0.0
    return population, x_origin, y_origin, x_resolution, y_resolution, nodata, tags


def build_population_masks(
    population: np.ndarray,
    x_origin: float,
    y_origin: float,
    x_resolution: float,
    y_resolution: float,
    geometries: dict[str, object],
    required_gids: list[str],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], pd.DataFrame]:
    masks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    rows = []
    height, width = population.shape
    for gid in required_gids:
        geom = geometries[gid]
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(np.floor((minx - x_origin) / x_resolution)))
        c1 = min(width, int(np.ceil((maxx - x_origin) / x_resolution)))
        r0 = max(0, int(np.floor((y_origin - maxy) / y_resolution)))
        r1 = min(height, int(np.ceil((y_origin - miny) / y_resolution)))
        col_centres = x_origin + (np.arange(c0, c1, dtype=float) + 0.5) * x_resolution
        row_centres = y_origin - (np.arange(r0, r1, dtype=float) + 0.5) * y_resolution
        yy, xx = np.meshgrid(row_centres, col_centres, indexing="ij")
        inside = contains_xy(geom, xx, yy)
        subpopulation = population[r0:r1, c0:c1]
        eligible = inside & np.isfinite(subpopulation) & (subpopulation > 0)
        local_rows, local_cols = np.where(eligible)
        global_rows = (local_rows + r0).astype(np.int32)
        global_cols = (local_cols + c0).astype(np.int32)
        weights = subpopulation[eligible].astype(np.float64)
        if not len(weights) or not np.isfinite(weights.sum()) or weights.sum() <= 0:
            raise RuntimeError(f"No positive WorldPop weight for {gid}")
        masks[gid] = (global_rows, global_cols, weights)
        rows.append(
            {
                "gadm_gid": gid,
                "population_cells": int(len(weights)),
                "worldpop_2010_population_sum": float(weights.sum()),
                "polygon_bbox_population_cells": int(inside.sum()),
            }
        )
    return masks, pd.DataFrame(rows)


def scaled_grid(handle: h5py.File) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    lat = np.asarray(handle["lat"]).reshape(-1).astype(float)
    lon = np.asarray(handle["lon"]).reshape(-1).astype(float)
    dataset = handle["PM2.5"]
    raw = np.asarray(dataset)
    fill = float(np.asarray(dataset.attrs.get("_FillValue", [65535])).ravel()[0])
    scale = float(np.asarray(dataset.attrs.get("scale_factor", [1.0])).ravel()[0])
    offset = float(np.asarray(dataset.attrs.get("add_offset", [0.0])).ravel()[0])
    return lat, lon, raw, fill, scale, offset


def bilinear_pollution(
    lat: np.ndarray,
    lon: np.ndarray,
    raw: np.ndarray,
    fill: float,
    scale: float,
    offset: float,
    y: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    if lat[0] > lat[-1]:
        lat_ascending = lat[::-1]
        grid = raw[::-1, :]
    else:
        lat_ascending = lat
        grid = raw
    if lon[0] > lon[-1]:
        lon_ascending = lon[::-1]
        grid = grid[:, ::-1]
    else:
        lon_ascending = lon

    iy1 = np.clip(np.searchsorted(lat_ascending, y, side="right"), 1, len(lat_ascending) - 1)
    ix1 = np.clip(np.searchsorted(lon_ascending, x, side="right"), 1, len(lon_ascending) - 1)
    iy0 = iy1 - 1
    ix0 = ix1 - 1
    y0 = lat_ascending[iy0]
    y1 = lat_ascending[iy1]
    x0 = lon_ascending[ix0]
    x1 = lon_ascending[ix1]
    wy = np.divide(y - y0, y1 - y0, out=np.zeros_like(y), where=(y1 != y0))
    wx = np.divide(x - x0, x1 - x0, out=np.zeros_like(x), where=(x1 != x0))

    neighbours = np.vstack(
        [
            grid[iy0, ix0].astype(float),
            grid[iy0, ix1].astype(float),
            grid[iy1, ix0].astype(float),
            grid[iy1, ix1].astype(float),
        ]
    )
    interpolation_weights = np.vstack(
        [
            (1 - wx) * (1 - wy),
            wx * (1 - wy),
            (1 - wx) * wy,
            wx * wy,
        ]
    )
    available = neighbours != fill
    interpolation_weights = np.where(available, interpolation_weights, 0.0)
    denominator = interpolation_weights.sum(axis=0)
    numerator = np.where(available, neighbours, 0.0) * interpolation_weights
    values = np.divide(
        numerator.sum(axis=0),
        denominator,
        out=np.full_like(denominator, np.nan, dtype=float),
        where=denominator > 0,
    )
    values = values * scale + offset
    return values


def calculate_weighted_exposures() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if checksum(POPULATION, "sha256") != EXPECTED_POPULATION_SHA256:
        raise RuntimeError("WorldPop SHA256 mismatch")
    population, x_origin, y_origin, dx, dy, nodata, tags = load_population()
    cities = load_city_linkage()
    geometries = load_geometries(cities)
    gids = sorted(cities["gadm_gid"].unique())
    masks, static_qc = build_population_masks(population, x_origin, y_origin, dx, dy, geometries, gids)

    rows = []
    year_qc = []
    for year in YEARS:
        path = PM_DIR / f"CHAP_PM2.5_Y1K_{year}_V4.nc"
        if checksum(path, "md5").lower() != EXPECTED_PM_MD5[year]:
            raise RuntimeError(f"PM2.5 checksum mismatch for {year}")
        with h5py.File(path, "r") as handle:
            lat, lon, raw, fill, scale, offset = scaled_grid(handle)
        for gid in gids:
            raster_rows, raster_cols, weights = masks[gid]
            x = x_origin + (raster_cols.astype(float) + 0.5) * dx
            y = y_origin - (raster_rows.astype(float) + 0.5) * dy
            pollution = bilinear_pollution(lat, lon, raw, fill, scale, offset, y, x)
            valid = np.isfinite(pollution)
            valid_weight = float(weights[valid].sum())
            total_weight = float(weights.sum())
            coverage = valid_weight / total_weight
            if coverage < 0.95:
                raise RuntimeError(f"Population-weighted pollution coverage below 95% for {gid}/{year}: {coverage:.3f}")
            weighted_mean = float(np.average(pollution[valid], weights=weights[valid]))
            rows.append(
                {
                    "gadm_gid": gid,
                    "year": year,
                    "pm25_population_weighted": weighted_mean,
                }
            )
            year_qc.append(
                {
                    "gadm_gid": gid,
                    "year": year,
                    "population_cells": int(len(weights)),
                    "worldpop_2010_population_sum": total_weight,
                    "valid_pollution_population_coverage": coverage,
                    "pm25_population_weighted": weighted_mean,
                }
            )
        print(f"population weighted PM2.5: {year}")

    metadata = {
        "population_file": POPULATION.name,
        "file_size_bytes": POPULATION.stat().st_size,
        "md5": checksum(POPULATION, "md5"),
        "sha256": checksum(POPULATION, "sha256"),
        "width": int(population.shape[1]),
        "height": int(population.shape[0]),
        "x_origin": x_origin,
        "y_origin": y_origin,
        "x_resolution_degrees": dx,
        "y_resolution_degrees": dy,
        "nodata": nodata,
        "national_positive_cell_population_sum": float(population[population > 0].sum(dtype=np.float64)),
        "gadm_units": len(gids),
        "static_qc_rows": len(static_qc),
        "minimum_population_sum": float(static_qc["worldpop_2010_population_sum"].min()),
        "minimum_valid_pollution_population_coverage": float(
            pd.DataFrame(year_qc)["valid_pollution_population_coverage"].min()
        ),
    }
    return pd.DataFrame(rows), pd.DataFrame(year_qc), metadata


def integrate(weighted: pd.DataFrame) -> None:
    city_year = pd.read_csv(CITY_YEAR)
    city_year = city_year.drop(columns=["pm25_population_weighted"], errors="ignore")
    city_year = city_year.merge(weighted, on=["gadm_gid", "year"], how="left", validate="many_to_one")
    if city_year["pm25_population_weighted"].isna().any():
        raise RuntimeError("Missing population-weighted city-year exposure after merge")
    city_year.to_csv(CITY_YEAR, index=False, encoding="utf-8-sig")

    window_rows = []
    for gid, group in weighted.groupby("gadm_gid"):
        by_year = group.set_index("year")["pm25_population_weighted"]
        for survey_year in SURVEY_YEARS:
            years = [survey_year - 3, survey_year - 2, survey_year - 1]
            window_rows.append(
                {
                    "gadm_gid": gid,
                    "survey_year": survey_year,
                    "pm25_population_weighted_presurvey_ma3": float(by_year.loc[years].mean()),
                }
            )
    weighted_windows = pd.DataFrame(window_rows)

    windows = pd.read_csv(WINDOWS)
    windows = windows.drop(columns=["pm25_population_weighted_presurvey_ma3"], errors="ignore")
    windows = windows.merge(weighted_windows, on=["gadm_gid", "survey_year"], how="left", validate="many_to_one")
    if windows["pm25_population_weighted_presurvey_ma3"].isna().any():
        raise RuntimeError("Missing population-weighted survey-window exposure after merge")
    windows.to_csv(WINDOWS, index=False, encoding="utf-8-sig")

    analysis = pd.read_csv(ANALYSIS_READY, low_memory=False)
    if "survey_year" not in analysis.columns and "survey_year_x" in analysis.columns:
        analysis = analysis.rename(columns={"survey_year_x": "survey_year"})
    analysis = analysis.drop(columns=[c for c in analysis.columns if c.startswith("survey_year_")], errors="ignore")
    analysis = analysis.drop(columns=["pm25_population_weighted_presurvey_ma3"], errors="ignore")
    weighted_analysis = weighted_windows.rename(columns={"survey_year": "year"})
    analysis = analysis.merge(
        weighted_analysis,
        on=["gadm_gid", "year"],
        how="left",
        validate="many_to_one",
    )
    if analysis.loc[analysis["year"].isin(SURVEY_YEARS), "pm25_population_weighted_presurvey_ma3"].isna().any():
        raise RuntimeError("Missing population-weighted exposure in analysis-ready survey rows")
    analysis.to_csv(ANALYSIS_READY, index=False, encoding="utf-8-sig")


def write_provenance(metadata: dict[str, object], qc: pd.DataFrame) -> None:
    source_url = (
        "https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj/2010/CHN/"
        "chn_ppp_2010_1km_Aggregated_UNadj.tif"
    )
    lines = [
        "# Population-weighted ADM2 exposure provenance and QC",
        "",
        "- Product: WorldPop Global 2000-2020, unconstrained, country total unadjusted, 1-km population counts.",
        "- Weight year: 2010, fixed for every 2008-2017 pollution year.",
        "- Units: estimated persons per raster cell.",
        "- CRS: WGS84 geographic coordinates; 30 arc-seconds (approximately 1 km).",
        f"- Official source URL: {source_url}",
        "- Download date: 11 July 2026.",
        "- License: Creative Commons Attribution 4.0.",
        "- Dataset DOI: https://doi.org/10.5258/SOTON/WP00647",
        f"- File size: {metadata['file_size_bytes']:,} bytes.",
        f"- MD5: {metadata['md5']}",
        f"- SHA256: {metadata['sha256']}",
        "",
        "## Computation",
        "",
        "For each GADM 4.1 ADM2 unit, WorldPop cell centres inside the polygon were retained. "
        "Annual CHAP PM2.5 was bilinearly evaluated at those cell centres and averaged using fixed 2010 cell population counts. "
        "The fixed weights isolate pollution-surface change from changes in the population model. Annual weighted means were then "
        "averaged over the three complete calendar years before each CHARLS survey.",
        "",
        "## QC",
        "",
        f"- Matched ADM2 units: {metadata['gadm_units']}",
        f"- Minimum ADM2 population sum: {metadata['minimum_population_sum']:,.1f}",
        f"- Minimum valid-pollution population coverage: {metadata['minimum_valid_pollution_population_coverage']:.6f}",
        f"- National positive-cell population sum in downloaded raster: {metadata['national_positive_cell_population_sum']:,.1f}",
        "- Every matched ADM2 had positive population weight and at least 95% valid-pollution population coverage in every year.",
        "- Duplicate source city labels mapped to the same GADM unit and therefore received identical weighted exposures.",
        "",
        "## Interpretation boundary",
        "",
        "This variable is a population-standardized city-level ambient summary. It reduces the influence of sparsely populated land "
        "within an ADM2 unit but does not reconstruct participant residence, mobility, indoor infiltration, or personal exposure.",
    ]
    (DERIVED / "population_weighted_exposure_provenance.md").write_text("\n".join(lines), encoding="utf-8")
    qc.to_csv(DERIVED / "population_weighting_qc.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    weighted, qc, metadata = calculate_weighted_exposures()
    weighted.to_csv(
        DERIVED / "population_weighted_adm2_pm25_2008_2017.csv",
        index=False,
        encoding="utf-8-sig",
    )
    integrate(weighted)
    write_provenance(metadata, qc)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
