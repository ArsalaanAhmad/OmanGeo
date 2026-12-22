"""Rebuild the label masks from the source geological map (reproducibility of the label pipeline).

Source: UN Geoportal 'Geology_Oman' (data: Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman),
attribute field 'geology'. The six map units listed as `source_unit` in class_map.json become classes 1-6;
every other unit and every area without a polygon becomes 0 (ignore). Rasterisation uses the pixel-centre
rule (GDAL/QGIS default, not all-touched) onto each tile's own grid (taken from its image file).

Usage:
  python build_labels.py --vector path/to/Geology_Oman.shp        # a local export (any CRS)
  python build_labels.py --from-service                            # download the polygons over the tiles
  ... --compare     also report agreement with the existing *_HighRes_Mask.tif

Writes {tile}_HighRes_Mask_rebuilt.tif (uint8, nodata 0) and never overwrites the original masks.
The original masks were made from a 2026-08-16 export; rebuilding from that export matches them at
99.94-99.95% of pixels.
"""
import argparse
import json
import urllib.parse
import urllib.request

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box

TILES = ["QEL", "QFL"]
CM = json.load(open("class_map.json"))
FIELD = CM["source"]["field"]
SERVICE = CM["source"]["feature_service"]
UNIT_TO_ID = {v["source_unit"]: int(k) for k, v in CM["classes"].items()}


def tile_grids():
    grids = {}
    for t in TILES:
        with rasterio.open(f"{t}_HighRes_Image.tif") as r:
            grids[t] = dict(crs=r.crs, transform=r.transform, shape=(r.height, r.width), bounds=r.bounds)
    return grids


def download(bounds, epsg, page=1000):
    """Page through the feature service for polygons intersecting the bounding box (returned in epsg)."""
    feats, offset = [], 0
    while True:
        q = dict(where="1=1", geometry=",".join(map(str, bounds)), geometryType="esriGeometryEnvelope",
                 inSR=epsg, spatialRel="esriSpatialRelIntersects", outFields=FIELD, outSR=epsg,
                 resultOffset=offset, resultRecordCount=page, orderByFields="fid", f="geojson")
        url = f"{SERVICE}/query?{urllib.parse.urlencode(q)}"
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = json.load(resp)
        batch = data.get("features", [])
        feats += batch
        print(f"  downloaded {len(feats)} features")
        if len(batch) < page:
            break
        offset += page
    return gpd.GeoDataFrame.from_features(feats, crs=f"EPSG:{epsg}")


def build(gdf, grid):
    sub = gdf.to_crs(grid["crs"])
    sub = sub[sub.intersects(box(*grid["bounds"]))]
    shapes = [(g, UNIT_TO_ID[u]) for g, u in zip(sub.geometry, sub[FIELD]) if u in UNIT_TO_ID and g is not None]
    present = sorted(sub[FIELD].dropna().unique())
    return rasterize(shapes, out_shape=grid["shape"], transform=grid["transform"], fill=0, dtype="uint8",
                     all_touched=False), present


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--vector", help="local copy of the geology layer (shp/gpkg/geojson)")
    src.add_argument("--from-service", action="store_true", help="download from the UN Geoportal feature service")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()

    grids = tile_grids()
    if a.vector:
        gdf = gpd.read_file(a.vector)
    else:
        b = [g["bounds"] for g in grids.values()]
        bbox = (min(x.left for x in b), min(x.bottom for x in b), max(x.right for x in b), max(x.top for x in b))
        gdf = download(bbox, grids[TILES[0]]["crs"].to_epsg())
    assert FIELD in gdf.columns, f"field '{FIELD}' not in {list(gdf.columns)}"
    missing = set(UNIT_TO_ID) - set(gdf[FIELD].unique())
    assert not missing, f"source units not found in the layer: {missing}"

    for t, grid in grids.items():
        m, present = build(gdf, grid)
        out = f"{t}_HighRes_Mask_rebuilt.tif"
        with rasterio.open(out, "w", driver="GTiff", height=m.shape[0], width=m.shape[1], count=1, dtype="uint8",
                           crs=grid["crs"], transform=grid["transform"], nodata=0, compress="deflate") as d:
            d.write(m, 1)
        counts = np.bincount(m.ravel(), minlength=7)
        print(f"{t}: wrote {out} | units in tile: {present}")
        print("   class px: " + ", ".join(f"{CM['classes'][str(c)]['name']} {counts[c]:,}" for c in range(1, 7))
              + f" | ignore {counts[0]:,}")
        if a.compare:
            with rasterio.open(f"{t}_HighRes_Mask.tif") as r:
                ref = r.read(1).astype(np.uint8)
            diff = m != ref
            print(f"   vs existing mask: {100 * (1 - diff.mean()):.4f}% identical ({int(diff.sum()):,} px differ)")


if __name__ == "__main__":
    main()
