"""Fair benchmark: Capillary CLI vs Rasterio+NumPy on a real Landsat workload.

Workload (identical inputs, identical output): for each scene, read nir08.tif
and red.tif, compute NDVI = (nir-red)/(nir+red) over valid pixels, report the
mean. Capillary does this in its own binary (`capillary ndvi --landsat`,
which applies the C2 L2 scale/offset before NDVI); the Python
side does it with rasterio + numpy. Both are timed end-to-end per scene,
including process startup for Capillary and interpreter-side read+compute
for Python (interpreter startup excluded, stated openly).

Usage:
  CAPILLARY_BIN=/path/to/capillary python bench_capillary_vs_numpy.py \
      --landsat-root /path/to/landsat-data --scenes 30
"""
import argparse, json, os, resource, subprocess, time
from pathlib import Path

import numpy as np
import rasterio


def find_scenes(root: Path, n: int):
    scenes = sorted(root.glob("*/*/nir08.tif"))
    # spread across years deterministically
    step = max(1, len(scenes) // n)
    picked = scenes[::step][:n]
    return [p.parent for p in picked]


def numpy_ndvi_mean(scene: Path) -> float:
    with rasterio.open(scene / "nir08.tif") as ds:
        nir = ds.read(1).astype(np.float64)
    with rasterio.open(scene / "red.tif") as ds:
        red = ds.read(1).astype(np.float64)
    # Landsat C2 L2 surface reflectance scaling
    nir = nir * 0.0000275 - 0.2
    red = red * 0.0000275 - 0.2
    valid = (nir + red) != 0
    ndvi = np.where(valid, (nir - red) / np.where(valid, nir + red, 1.0), np.nan)
    return float(np.nanmean(ndvi))


def capillary_ndvi_mean(binary: str, scene: Path) -> float:
    out = subprocess.run(
        [binary, "ndvi", str(scene / "nir08.tif"), str(scene / "red.tif"), "--landsat"],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(json.loads(out)["mean"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landsat-root", required=True)
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    binary = os.environ["CAPILLARY_BIN"]
    scenes = find_scenes(Path(args.landsat_root), args.scenes)
    print(f"scenes: {len(scenes)}")

    results = {}
    for name, fn in [("numpy_rasterio", lambda s: numpy_ndvi_mean(s)),
                     ("capillary", lambda s: capillary_ndvi_mean(binary, s))]:
        times, values = [], []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            values = [fn(s) for s in scenes]
            times.append(time.perf_counter() - t0)
        results[name] = {
            "total_s_median": float(np.median(times)),
            "per_scene_ms": float(np.median(times) / len(scenes) * 1000),
            "ndvi_mean_first3": values[:3],
        }
        print(name, results[name])

    diff = np.abs(np.array(results["numpy_rasterio"]["ndvi_mean_first3"])
                  - np.array(results["capillary"]["ndvi_mean_first3"]))
    results["max_abs_ndvi_diff_first3"] = float(diff.max())
    results["peak_rss_mb_python_process"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    results["capillary_binary_bytes"] = os.path.getsize(binary)
    print(json.dumps(results, indent=2))
    Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
