# Local data layout for authorized full replication

The pipeline resolves paths relative to the repository root. The following directories are ignored by Git and must remain local.

```text
EXTERNAL_DATA_UPGRADE_20260711/
  CHAP_PM25_Y1K/                 ChinaHighPM2.5 annual source files
  ACAG_V6GL03_0P01_ASIA/        ACAG annual source files
  ERA5_LAND_ADM2_MONTHLY/       ERA5-Land monthly source files
  WORLDPOP_1KM/                  WorldPop 2010 raster
  GADM/gadm41_CHN_2/             GADM ADM2 geometry
  derived/                       Restricted intermediate and aggregate outputs
CHAP_O3/                         ChinaHighO3 annual source files
NO2/                             Annual satellite-derived NO2 source files
CLEAN_FINAL/.../                 Authorized harmonized CHARLS and linkage inputs
```

The scripts include file-existence, support, and checksum checks for the files used by the authors. Local filenames may need to be aligned with the constants at the beginning of the environmental reconstruction scripts.

Never place participant identifiers, household identifiers, community identifiers, addresses, geographic linkage tables, access tokens, or `.cdsapirc` credentials in tracked directories.

