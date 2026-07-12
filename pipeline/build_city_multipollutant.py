from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import statsmodels.api as sm
from shapely import contains_xy
from shapely.geometry import shape


ROOT = Path(__file__).resolve().parents[1]
UPGRADE = ROOT / "EXTERNAL_DATA_UPGRADE_20260711"
PM_DIR = UPGRADE / "CHAP_PM25_Y1K"
O3_DIR = ROOT / "CHAP_O3"
NO2_DIR = ROOT / "NO2"
GADM_JSON = UPGRADE / "GADM" / "gadm41_CHN_2" / "gadm41_CHN_2.json"
LINKAGE = (
    ROOT
    / "CLEAN_FINAL"
    / "functional_aging_rescue_20260609"
    / "external_data_downloads_20260609"
    / "meteorology_working"
    / "charls_community_city_centroids_GADM_linkage.csv"
)
METEOROLOGY = (
    ROOT
    / "CLEAN_FINAL"
    / "functional_aging_rescue_20260609"
    / "external_data_downloads_20260609"
    / "meteorology_working"
    / "nasa_power_meteorology_windows_by_city_year.csv"
)
ANALYSIS_READY = (
    ROOT
    / "CLEAN_FINAL"
    / "functional_aging_rescue_20260609"
    / "outputs"
    / "functional_aging_analysis_ready.csv"
)
OUT = UPGRADE / "derived"
YEARS = list(range(2008, 2018))
SURVEY_YEARS = [2011, 2013, 2015, 2018]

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

EXPECTED_O3_MD5 = {
    2008: "37f6e17704936361c4d4fd15cec337a7",
    2009: "328900e423101586df45f3af9350d8ac",
    2010: "cc1bdfb1228ac37ea3311db6be17318a",
    2011: "08c0633ef52d47d3e29dda28dc16e509",
    2012: "b2cf8e421bdc0e5c4efdfb5ac77b00d5",
    2013: "fbf7aa5940779b32c2b006cd83cc46fa",
    2014: "dac9413b933d8fdc534554ef10d35a29",
    2015: "adf6ca200d5e891f3aef0784d4f447aa",
    2016: "2e57f57666cfd8d5cde3339b77040208",
    2017: "34c24a2f9cd37ad9ed8be60ec4c627d8",
}

EXPECTED_NO2_MD5 = {
    2008: "d5d96c06d027892ffd0df69bf9a3907a",
    2009: "2864832ed15251170587b53591b0323b",
    2010: "e23a5df9c19947554eb2d1266608c54e",
    2011: "ccaf8f9bd9f4b8e5f9d412fe77a95313",
    2012: "154866395a1d8fec9d08dbeaa229742c",
    2013: "51e5576edfd68f01d784dd0e99cb5ed9",
    2014: "7dad8241d5b03b63842b5ea60eb2740f",
    2015: "f2c105b7fbb969c5d7eada038a172911",
    2016: "b5e3b76ac131597b696cf1ba769b0de5",
    2017: "02d20596aaa45fc21fba540f6a24b9db",
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_city_linkage() -> pd.DataFrame:
    link = pd.read_csv(LINKAGE)
    keep = [
        "province",
        "city",
        "geo_id",
        "latitude",
        "longitude",
        "gadm_gid",
        "match_quality",
    ]
    cities = link[keep].drop_duplicates("geo_id").copy()

    # GADM 4.1 contains both a valid Neijiang ADM2 record and a malformed
    # duplicate whose English name is "Neijiang]]".  The legacy normalized
    # name matcher selected the malformed record first.  Resolve the CHARLS
    # city deterministically to the valid ADM2 geometry and its centroid.
    neijiang = cities["geo_id"].eq("四川省|内江市")
    if neijiang.any():
        payload = json.loads(GADM_JSON.read_text(encoding="utf-8"))
        feature = next(
            item
            for item in payload["features"]
            if item["properties"]["GID_2"] == "CHN.26.15_1"
        )
        centroid = shape(feature["geometry"]).centroid
        cities.loc[neijiang, "gadm_gid"] = "CHN.26.15_1"
        cities.loc[neijiang, "longitude"] = centroid.x
        cities.loc[neijiang, "latitude"] = centroid.y
        cities.loc[neijiang, "match_quality"] = "manual GADM duplicate adjudication"

    chaohu = cities["geo_id"].eq("安徽省|巢湖市")
    cities.loc[chaohu, "match_quality"] = "manual review; unique actual GADM geometry"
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


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.nanargmin(np.abs(values - target)))


def slice_for_bounds(values: np.ndarray, lower: float, upper: float) -> slice:
    idx = np.where((values >= lower) & (values <= upper))[0]
    if not len(idx):
        return slice(0, 0)
    return slice(int(idx.min()), int(idx.max()) + 1)


def scaled_values(dataset, yslice: slice, xslice: slice) -> np.ndarray:
    raw = np.asarray(dataset[yslice, xslice], dtype=float)
    fill = dataset.attrs.get("_FillValue")
    if fill is not None:
        fill_value = float(np.asarray(fill).ravel()[0])
        raw[raw == fill_value] = np.nan
    scale = float(np.asarray(dataset.attrs.get("scale_factor", [1.0])).ravel()[0])
    offset = float(np.asarray(dataset.attrs.get("add_offset", [0.0])).ravel()[0])
    return raw * scale + offset


def extract_one_grid(
    path: Path,
    variable: str,
    cities: pd.DataFrame,
    geometries: dict[str, object],
    no2_layout: bool = False,
) -> pd.DataFrame:
    rows = []
    with h5py.File(path, "r") as handle:
        if no2_layout:
            lat = np.asarray(handle["LAT_CENTER"]).reshape(-1)
            lon = np.asarray(handle["LON_CENTER"]).reshape(-1)
        else:
            lat = np.asarray(handle["lat"]).reshape(-1)
            lon = np.asarray(handle["lon"]).reshape(-1)
        grid = handle[variable]
        for city in cities.itertuples(index=False):
            iy = nearest_index(lat, float(city.latitude))
            ix = nearest_index(lon, float(city.longitude))
            point = scaled_values(grid, slice(iy, iy + 1), slice(ix, ix + 1))[0, 0]

            # Circular 25-km buffer around the GADM city centroid.
            lat_delta = 25.0 / 111.0
            lon_delta = 25.0 / (111.0 * max(math.cos(math.radians(float(city.latitude))), 0.2))
            ys = slice_for_bounds(lat, float(city.latitude) - lat_delta, float(city.latitude) + lat_delta)
            xs = slice_for_bounds(lon, float(city.longitude) - lon_delta, float(city.longitude) + lon_delta)
            sub_lat = lat[ys]
            sub_lon = lon[xs]
            yy, xx = np.meshgrid(sub_lat, sub_lon, indexing="ij")
            distance = np.sqrt(
                ((yy - float(city.latitude)) * 111.0) ** 2
                + ((xx - float(city.longitude)) * 111.0 * math.cos(math.radians(float(city.latitude)))) ** 2
            )
            values = scaled_values(grid, ys, xs)
            buffer_mean = float(np.nanmean(np.where(distance <= 25.0, values, np.nan)))

            # Area mean across the matched GADM ADM2 polygon.
            geom = geometries[city.gadm_gid]
            minx, miny, maxx, maxy = geom.bounds
            ys2 = slice_for_bounds(lat, miny, maxy)
            xs2 = slice_for_bounds(lon, minx, maxx)
            plat = lat[ys2]
            plon = lon[xs2]
            pyy, pxx = np.meshgrid(plat, plon, indexing="ij")
            inside = contains_xy(geom, pxx, pyy)
            pvalues = scaled_values(grid, ys2, xs2)
            polygon_mean = float(np.nanmean(np.where(inside, pvalues, np.nan)))

            rows.append(
                {
                    "geo_id": city.geo_id,
                    "gadm_gid": city.gadm_gid,
                    "point": float(point),
                    "buffer25km": buffer_mean,
                    "adm2_mean": polygon_mean,
                    "point_lat": float(lat[iy]),
                    "point_lon": float(lon[ix]),
                    "adm2_grid_cells": int(np.sum(inside & np.isfinite(pvalues))),
                }
            )
    return pd.DataFrame(rows)


def extract_exposures() -> pd.DataFrame:
    cities = load_city_linkage()
    geometries = load_geometries(cities)
    records = []
    for year in YEARS:
        pm_path = PM_DIR / f"CHAP_PM2.5_Y1K_{year}_V4.nc"
        if md5(pm_path) != EXPECTED_PM_MD5[year]:
            raise RuntimeError(f"PM2.5 checksum mismatch for {year}")
        pm = extract_one_grid(pm_path, "PM2.5", cities, geometries).add_prefix("pm25_")
        pm = pm.rename(columns={"pm25_geo_id": "geo_id", "pm25_gadm_gid": "gadm_gid"})
        o3_path = O3_DIR / f"CHAP_O3_Y1K_{year}_V3.nc"
        if md5(o3_path) != EXPECTED_O3_MD5[year]:
            raise RuntimeError(f"O3 checksum mismatch for {year}")
        o3 = extract_one_grid(o3_path, "O3", cities, geometries).add_prefix("o3_")
        o3 = o3.rename(columns={"o3_geo_id": "geo_id", "o3_gadm_gid": "gadm_gid"})
        no2_path = NO2_DIR / f"OMI_downscaled-inferred_surface_no2_asia_{year}.nc"
        if md5(no2_path) != EXPECTED_NO2_MD5[year]:
            raise RuntimeError(f"NO2 checksum mismatch for {year}")
        no2 = extract_one_grid(no2_path, "surface_no2_ppb", cities, geometries, no2_layout=True).add_prefix("no2_")
        no2 = no2.rename(columns={"no2_geo_id": "geo_id", "no2_gadm_gid": "gadm_gid"})
        merged = cities.merge(pm, on=["geo_id", "gadm_gid"], validate="one_to_one")
        merged = merged.merge(o3, on=["geo_id", "gadm_gid"], validate="one_to_one")
        merged = merged.merge(no2, on=["geo_id", "gadm_gid"], validate="one_to_one")
        merged.insert(0, "year", year)
        records.append(merged)
        print(f"extracted {year}")
    out = pd.concat(records, ignore_index=True)
    out.to_csv(OUT / "charls_city_year_pm25_o3_no2_2008_2017.csv", index=False, encoding="utf-8-sig")
    return out


def build_windows(city_year: pd.DataFrame) -> pd.DataFrame:
    value_cols = [
        f"{pollutant}_{scale}"
        for pollutant in ["pm25", "o3", "no2"]
        for scale in ["point", "buffer25km", "adm2_mean"]
    ]
    rows = []
    for city, group in city_year.groupby("geo_id"):
        by_year = group.set_index("year")
        base = group.iloc[0]
        for survey_year in SURVEY_YEARS:
            years = [survey_year - 3, survey_year - 2, survey_year - 1]
            if not set(years).issubset(by_year.index):
                continue
            row = {
                "geo_id": city,
                "province": base["province"],
                "city": base["city"],
                "gadm_gid": base["gadm_gid"],
                "survey_year": survey_year,
                "window_years": ",".join(map(str, years)),
            }
            for col in value_cols:
                row[f"{col}_presurvey_ma3"] = float(by_year.loc[years, col].mean())
            rows.append(row)
    windows = pd.DataFrame(rows)
    met = pd.read_csv(METEOROLOGY)
    met = met.loc[
        met["year"].isin(SURVEY_YEARS),
        [
            "geo_id",
            "year",
            "temperature_2m_c_presurvey_ma3",
            "relative_humidity_2m_pct_presurvey_ma3",
            "precipitation_corrected_mm_presurvey_ma3",
        ],
    ].rename(columns={"year": "survey_year"})
    windows = windows.merge(met, on=["geo_id", "survey_year"], how="left", validate="one_to_one")
    windows.to_csv(OUT / "charls_city_surveywave_multipollutant_windows.csv", index=False, encoding="utf-8-sig")
    return windows


def within_transform(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return data[columns] - data.groupby("ID")[columns].transform("mean")


def fit_fe(
    data: pd.DataFrame,
    outcome: str,
    exposures: list[str],
    add_meteorology: bool = False,
) -> list[dict[str, object]]:
    covariates = ["age"]
    if add_meteorology:
        covariates += ["temperature_2m_c_presurvey_ma3", "relative_humidity_2m_pct_presurvey_ma3"]
    needed = ["ID", "city_cluster", "wave", outcome] + exposures + covariates
    x = data.dropna(subset=needed).copy()
    sizes = x.groupby("ID").size()
    x = x.loc[x["ID"].isin(sizes[sizes >= 2].index)].copy()
    continuous = [outcome] + exposures + covariates
    dm = within_transform(x, continuous)
    y = dm[outcome]
    design = dm[exposures + covariates].copy()
    wave = pd.get_dummies(x["wave"], prefix="wave", dtype=float)
    wave_dm = wave - wave.groupby(x["ID"]).transform("mean")
    design = pd.concat([design, wave_dm], axis=1)

    keep: list[str] = []
    rank = 0
    for column in design.columns:
        candidate = design[keep + [column]].to_numpy(dtype=float)
        new_rank = int(np.linalg.matrix_rank(candidate))
        if new_rank > rank:
            keep.append(column)
            rank = new_rank
    model = sm.OLS(y, design[keep]).fit(
        cov_type="cluster",
        cov_kwds={"groups": x["city_cluster"]},
    )
    results = []
    for exposure in exposures:
        ci = model.conf_int().loc[exposure]
        results.append(
            {
                "outcome": outcome,
                "model": "+".join(exposures) + ("+meteorology" if add_meteorology else ""),
                "term": exposure,
                "estimate": float(model.params[exposure]),
                "se_city_clustered": float(model.bse[exposure]),
                "ci_low": float(ci.iloc[0]),
                "ci_high": float(ci.iloc[1]),
                "p_value": float(model.pvalues[exposure]),
                "person_waves": int(len(x)),
                "participants": int(x["ID"].nunique()),
                "cities": int(x["city_cluster"].nunique()),
            }
        )
    return results


def analyze(windows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(ANALYSIS_READY, low_memory=False)
    data = data.loc[data["cohort"].eq("China")].copy()
    linkage = pd.read_csv(LINKAGE)[["communityID", "geo_id", "province", "city"]]
    data = data.merge(linkage, on="communityID", how="left", validate="many_to_one")
    data = data.merge(
        windows,
        left_on=["geo_id", "year"],
        right_on=["geo_id", "survey_year"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_exposure"),
    )
    data["age"] = pd.to_numeric(data["ragey"], errors="coerce")
    # Cluster on the matched ADM2 spatial unit, not the raw PSU city label.
    # Two source labels (哈尔滨 and 哈尔滨市) resolve to the same GADM polygon;
    # treating them as separate clusters would overstate the number of
    # independent exposure-assignment units.
    data["city_cluster"] = data["gadm_gid"]
    data.to_csv(OUT / "charls_multipollutant_analysis_upgrade.csv", index=False, encoding="utf-8-sig")

    results = []
    for scale in ["point", "buffer25km", "adm2_mean"]:
        pm = f"pm25_{scale}_presurvey_ma3"
        o3 = f"o3_{scale}_presurvey_ma3"
        no2 = f"no2_{scale}_presurvey_ma3"
        # Scale coefficients to 10-unit exposure increments.
        data[f"{pm}_10"] = data[pm] / 10.0
        data[f"{o3}_10"] = data[o3] / 10.0
        data[f"{no2}_10"] = data[no2] / 10.0
        for outcome in ["adl_any", "adl5", "mobility7", "poor_self_health"]:
            results += fit_fe(data, outcome, [f"{pm}_10"])
            results += fit_fe(data, outcome, [f"{pm}_10", f"{o3}_10", f"{no2}_10"])
        results += fit_fe(data, "adl_any", [f"{pm}_10", f"{o3}_10", f"{no2}_10"], add_meteorology=True)
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUT / "corrected_fe_multipollutant_results_city_clustered.csv", index=False, encoding="utf-8-sig")

    correlations = []
    for scale in ["point", "buffer25km", "adm2_mean"]:
        cols = [f"{p}_{scale}_presurvey_ma3" for p in ["pm25", "o3", "no2"]]
        subset = data[cols].dropna()
        corr = subset.corr()
        for left in cols:
            for right in cols:
                if left < right:
                    correlations.append({"scale": scale, "left": left, "right": right, "correlation": corr.loc[left, right], "n": len(subset)})
    corr_df = pd.DataFrame(correlations)
    corr_df.to_csv(OUT / "multipollutant_correlations.csv", index=False, encoding="utf-8-sig")
    return result_df, corr_df


def write_report(city_year: pd.DataFrame, windows: pd.DataFrame, results: pd.DataFrame, corr: pd.DataFrame) -> None:
    primary = results.loc[
        (results["outcome"] == "adl_any")
        & results["model"].str.startswith("pm25_adm2_mean_presurvey_ma3_10")
    ]
    lines = [
        "# CHARLS city-level multipollutant upgrade pilot",
        "",
        "This is an independent pilot dataset and does not replace any submission package.",
        "",
        f"- City-year rows: {len(city_year):,}",
        f"- Source city labels: {city_year['geo_id'].nunique():,}",
        f"- Matched GADM ADM2 spatial units: {city_year['gadm_gid'].nunique():,}",
        f"- Years: {city_year['year'].min()}–{city_year['year'].max()}",
        f"- Survey-window rows: {len(windows):,}",
        "- Spatial summaries: GADM ADM2 area mean, GADM centroid point, and 25-km centroid buffer mean.",
        "- Inference: correctly within-transformed participant fixed effects with standard errors clustered by matched GADM ADM2 unit.",
        "",
        "## Primary any-ADL pilot rows (ADM2 mean)",
        "",
        primary.to_markdown(index=False),
        "",
        "## Exposure correlations",
        "",
        corr.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        "The city linkage is derived from local CHARLS PSU province-city identifiers. It is not participant-address or community-centroid linkage. Results support a reproducible city-level exposure analysis only.",
    ]
    # Replace a legacy mojibake separator in the generated report with ASCII.
    lines[7] = f"- Years: {city_year['year'].min()}-{city_year['year'].max()}"
    (OUT / "PILOT_README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    city_year = extract_exposures()
    windows = build_windows(city_year)
    results, corr = analyze(windows)
    write_report(city_year, windows, results, corr)
    print(OUT)


if __name__ == "__main__":
    main()
