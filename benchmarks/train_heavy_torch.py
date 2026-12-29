"""Heavy JEPA training, PyTorch CPU side. Identical architecture, data,
batch size, optimizer and step count as the BloodTorch program
(src-blood/main.blood). Reports wall time, step time, peak RSS and
latent test MSE; writes test latent predictions for the shared probe.
"""
import argparse, json, resource, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--steps", type=int, default=500)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--hidden", type=int, default=1536)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default="/tmp/bloodjepa-heavy/pred_torch.bin")
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(7)
d = Path(args.data)
meta = json.loads((d / "meta.json").read_text())
din, dout = meta["input_dim"], meta["output_dim"]
X = torch.from_numpy(np.fromfile(d / "train_x.bin", np.float32).reshape(-1, din))
Y = torch.from_numpy(np.fromfile(d / "train_y.bin", np.float32).reshape(-1, dout))
Xt = torch.from_numpy(np.fromfile(d / "test_x.bin", np.float32).reshape(-1, din))
Yt = torch.from_numpy(np.fromfile(d / "test_y.bin", np.float32).reshape(-1, dout))
H = args.hidden
model = nn.Sequential(nn.Linear(din, H), nn.GELU(), nn.Linear(H, H), nn.GELU(),
                      nn.Linear(H, H), nn.GELU(), nn.Linear(H, dout))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(11)
n = len(X)
t0 = time.perf_counter()
losses = []
for step in range(args.steps):
    idx = torch.randint(0, n, (args.batch,), generator=g)
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(X[idx]), Y[idx])
    loss.backward(); opt.step()
    losses.append(loss.item())
    if step % 100 == 0 or step == args.steps - 1:
        print(f"step {step} loss {np.mean(losses[-100:]):.5f} "
              f"elapsed {time.perf_counter()-t0:.1f}s", flush=True)
train_s = time.perf_counter() - t0
with torch.no_grad():
    pred = torch.cat([model(Xt[i:i+512]) for i in range(0, len(Xt), 512)])
    test_mse = nn.functional.mse_loss(pred, Yt).item()
pred.numpy().astype(np.float32).tofile(args.out)
res = {"impl": "pytorch", "torch": torch.__version__, "threads": args.threads,
       "steps": args.steps, "batch": args.batch, "hidden": H,
       "params": sum(p.numel() for p in model.parameters()),
       "train_s": train_s, "ms_per_step": train_s / args.steps * 1000,
       "final_loss": float(np.mean(losses[-100:])), "test_latent_mse": test_mse,
       "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
print(json.dumps(res, indent=2))
Path(args.out).with_suffix(".json").write_text(json.dumps(res, indent=2))
