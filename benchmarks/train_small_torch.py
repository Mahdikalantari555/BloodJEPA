"""Many-small-models workload, PyTorch CPU side: one small JEPA per
field (490 models), each trained online for N steps on its own window
slice. Identical architecture/data/steps as the Blood program's
`small` mode. This is the dispatch-bound regime: tiny batches, many
separate optimizers.
"""
import argparse, json, resource, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--fields", type=int, default=490)
ap.add_argument("--steps-per-field", type=int, default=200)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
torch.set_num_threads(args.threads)
d = Path(args.data)
meta = json.loads((d / "meta.json").read_text())
din, dout = meta["input_dim"], meta["output_dim"]
X = torch.from_numpy(np.fromfile(d / "train_x.bin", np.float32).reshape(-1, din))
Y = torch.from_numpy(np.fromfile(d / "train_y.bin", np.float32).reshape(-1, dout))
per = len(X) // args.fields
t0 = time.perf_counter()
total_loss, total_n = 0.0, 0
for f in range(args.fields):
    torch.manual_seed(1000 + f)
    model = nn.Sequential(nn.Linear(din, args.hidden), nn.GELU(),
                          nn.Linear(args.hidden, args.hidden), nn.GELU(),
                          nn.Linear(args.hidden, dout))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(2000 + f)
    xf, yf = X[f * per:(f + 1) * per], Y[f * per:(f + 1) * per]
    for step in range(args.steps_per_field):
        idx = torch.randint(0, per, (args.batch,), generator=g)
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(xf[idx]), yf[idx])
        loss.backward(); opt.step()
        if step >= args.steps_per_field - 20:
            total_loss += loss.item(); total_n += 1
wall = time.perf_counter() - t0
res = {"impl": "pytorch", "workload": "many_small_models",
       "fields": args.fields, "steps_per_field": args.steps_per_field,
       "total_steps": args.fields * args.steps_per_field,
       "batch": args.batch, "hidden": args.hidden, "threads": args.threads,
       "wall_s": wall, "us_per_step": wall / (args.fields * args.steps_per_field) * 1e6,
       "final_loss_mean": total_loss / total_n,
       "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
print(json.dumps(res, indent=2))
