from __future__ import annotations

from pathlib import Path

import xarray as xr


START_YEAR = 2021
END_YEAR = 2024

# Texas bounding box (approx): west, east, south, north
LON_MIN = -106.7
LON_MAX = -93.5
LAT_MIN = 25.8
LAT_MAX = 36.6

SOURCE_BUCKET = "s3://noaa-nws-aorc-v1-1-1km"
SOURCE_VARS = {
    "temperature": "TMP_2maboveground",
    "precipitation": "APCP_surface",
    "humidity": "SPFH_2maboveground",
}


def subset_texas_bbox(ds: xr.Dataset) -> xr.Dataset:
    lat_slice = slice(LAT_MIN, LAT_MAX)
    lon_slice = slice(LON_MIN, LON_MAX)
    return ds.sel(latitude=lat_slice, longitude=lon_slice)


def export_variable(year: int, output_root: Path, out_name: str, source_var: str) -> None:
    src_store = f"{SOURCE_BUCKET}/{year}.zarr"
    ds = xr.open_zarr(src_store, consolidated=True, storage_options={"anon": True})
    ds = subset_texas_bbox(ds[[source_var]])

    data_arr = ds[source_var].astype("float32")
    out_ds = data_arr.to_dataset(name=out_name)
    out_ds = out_ds.chunk({"time": 168, "latitude": 256, "longitude": 256})

    output_dir = output_root / out_name
    output_dir.mkdir(parents=True, exist_ok=True)
    out_store = output_dir / f"{year}.zarr"
    out_ds.to_zarr(
        store=str(out_store),
        mode="w",
        consolidated=True,
        zarr_format=2,
    )

    print(f"Exported {out_name} for {year} -> {out_store}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_root = root / "data"
    for out_name, source_var in SOURCE_VARS.items():
        for year in range(START_YEAR, END_YEAR + 1):
            export_variable(year, data_root, out_name, source_var)

    print("Finished exporting Texas AORC data for 2021-2024.")


if __name__ == "__main__":
    main()
