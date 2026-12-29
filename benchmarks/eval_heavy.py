"""Shared probe evaluation for heavy JEPA predictions (Blood and PyTorch).

Ridge probe latent -> standardized features, trained on train-farm
latents only. Reports gap RMSE per feature in original units for each
prediction file plus linear interpolation, against held-out truth.
"""
import argparse, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--pred", action="append", required=True,
                help="name=/path/to/pred.bin")
args = ap.parse_args()
d = Path(args.data)
meta = json.loads((d / "meta.json").read_text())
sd = np.array(meta["sd"]); feats = meta["features"]
lat = np.fromfile(d / "probe_lat.bin", np.float32).reshape(-1, meta["d_lat"]).astype(np.float64)
feat = np.fromfile(d / "probe_feat.bin", np.float32).reshape(-1, len(feats)).astype(np.float64)
A = np.hstack([lat, np.ones((len(lat), 1))])
probe = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ feat)
truth = np.fromfile(d / "test_truth.bin", np.float32).reshape(-1, meta["gap"], len(feats))
interp = np.fromfile(d / "test_interp.bin", np.float32).reshape(-1, meta["gap"], len(feats))

def report(name, est):
    rmse = np.sqrt(((est - truth) ** 2).mean(axis=(0, 1))) * sd
    out = {feats[i]: float(rmse[i]) for i in range(len(feats))}
    out["mean_rmse_normalized"] = float(np.sqrt(((est - truth) ** 2).mean()))
    print(name, json.dumps(out, indent=2))
    return out

results = {"linear_interpolation": report("linear_interpolation", interp)}
for spec in args.pred:
    name, path = spec.split("=", 1)
    pred = np.fromfile(path, np.float32).reshape(-1, meta["gap"], meta["d_lat"]).astype(np.float64)
    est = np.hstack([pred.reshape(-1, meta["d_lat"]),
                     np.ones((pred.size // meta["d_lat"], 1))]) @ probe
    results[name] = report(name, est.reshape(-1, meta["gap"], len(feats)))
(d / "eval_results.json").write_text(json.dumps(results, indent=2))
