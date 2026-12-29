"""Prepare the shared heavy-JEPA dataset for BloodTorch and PyTorch.

Identical inputs for both implementations: standardized Landsat farm
windows (64 steps x 11 features), a contiguous 16-step gap masked out,
plus a mask channel. Target is the frozen-encoder latent (64-d) of each
gap step (JEPA objective, no pixel reconstruction). Also writes gap
truth and linear-interpolation estimates for honest evaluation.

Usage: python prep_heavy.py --series farm_series_landsat.csv --out /tmp/bloodjepa-heavy
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ["r0", "r1", "r2", "r3", "r4", "r5", "ndvi", "ndwi", "evi", "cwc", "lst_c"]
WIN, GAP, D_LAT = 64, 16, 64
rng = np.random.default_rng(7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.series, parse_dates=["dt"]).sort_values(["farm", "dt"])
    series = {}
    for farm, g in df.groupby("farm"):
        x = g[FEATURES].to_numpy(np.float64)
        ok = np.isfinite(x).all(1)
        if ok.sum() >= WIN + 20:
            series[int(farm)] = x[ok]
    farms = sorted(series); rng.shuffle(farms)
    n_test = max(20, len(farms) // 5)
    test_farms, train_farms = farms[:n_test], farms[n_test:]
    allx = np.vstack([series[f] for f in train_farms])
    mu, sd = allx.mean(0), allx.std(0)
    norm = {f: (series[f] - mu) / sd for f in farms}

    # frozen target encoder (same for both implementations)
    W1 = rng.normal(0, 1 / np.sqrt(len(FEATURES)), (len(FEATURES), 128))
    W2 = rng.normal(0, 1 / np.sqrt(128), (128, D_LAT))
    enc = lambda x: np.tanh(np.tanh(x @ W1) @ W2)

    def build(farm_list, per_farm):
        X, Y, truth, interp = [], [], [], []
        for f in farm_list:
            x = norm[f]
            starts = rng.integers(0, len(x) - WIN, size=per_farm)
            for s in starts:
                xw = x[s:s + WIN].copy()
                g0 = WIN // 3 + int(rng.integers(0, WIN // 3 - GAP))
                mask = np.zeros(WIN, bool); mask[g0:g0 + GAP] = True
                truth.append(xw[mask])
                t = np.arange(WIN)
                interp.append(np.vstack([np.interp(t[mask], t[~mask], xw[~mask, j])
                                         for j in range(len(FEATURES))]).T)
                Y.append(enc(xw[mask]))
                xw[mask] = 0.0
                inp = np.hstack([xw, mask[:, None].astype(np.float64)])
                X.append(inp.ravel())
        return (np.array(X, np.float32), np.array(Y, np.float32).reshape(len(X), -1),
                np.array(truth, np.float32).reshape(len(X), -1),
                np.array(interp, np.float32).reshape(len(X), -1))

    meta = {"features": FEATURES, "win": WIN, "gap": GAP, "d_lat": D_LAT,
            "input_dim": WIN * (len(FEATURES) + 1), "output_dim": GAP * D_LAT,
            "mu": mu.tolist(), "sd": sd.tolist(),
            "train_farms": len(train_farms), "test_farms": len(test_farms)}
    for name, fl, per in [("train", train_farms, 60), ("test", test_farms, 40)]:
        X, Y, truth, interp = build(fl, per)
        X.tofile(out / f"{name}_x.bin"); Y.tofile(out / f"{name}_y.bin")
        truth.tofile(out / f"{name}_truth.bin"); interp.tofile(out / f"{name}_interp.bin")
        meta[f"{name}_n"] = len(X)
        print(name, X.shape, Y.shape)
    # probe training pairs: target latent -> standardized features (train farms)
    lat = np.vstack([enc(norm[f]) for f in train_farms])
    feat = np.vstack([norm[f] for f in train_farms])
    lat.astype(np.float32).tofile(out / "probe_lat.bin")
    feat.astype(np.float32).tofile(out / "probe_feat.bin")
    meta["probe_n"] = len(lat)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("mu", "sd")}, indent=2))


if __name__ == "__main__":
    main()
