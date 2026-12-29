"""BloodJEPA v0 prototype (NumPy reference implementation).

Masked latent prediction on Landsat farm time series:
- per-timestep encoder (fixed random-feature MLP in v0; trainable encoder is
  the BloodTorch port target),
- context = mean-pooled encoded visible timesteps + day-of-year encoding,
- predictor MLP trained by manual backprop + Adam to predict the latent of
  a masked contiguous gap (JEPA objective, no pixel reconstruction),
- ridge probe from latent back to features, trained on train farms only.

Evaluation is honest and locked: artificial contiguous gaps on held-out
farms, compared against linear interpolation and seasonal climatology.
Success criterion (pre-registered in README): beat both baselines on gap
RMSE for NDVI and CWC. If it does not, that is the reported result.

Input CSV columns: date,farm,ndvi,ndwi,evi,cwc,lst_c,doy (farm series).
No private farm geometry is used or shipped; only per-farm aggregated series
supplied by the user at runtime.
"""
import argparse, json
import numpy as np
import pandas as pd

FEATURES = ["ndvi", "ndwi", "evi", "cwc", "lst_c"]
rng = np.random.default_rng(7)


def load_series(path):
    df = pd.read_csv(path, parse_dates=["dt"])
    df = df.sort_values(["farm", "dt"])
    series = {}
    for farm, g in df.groupby("farm"):
        x = g[FEATURES].to_numpy(dtype=np.float64)
        ok = np.isfinite(x).all(axis=1)
        if ok.sum() >= 80:
            series[int(farm)] = (g["dt"].to_numpy()[ok], x[ok],
                                 g["doy"].to_numpy(dtype=np.float64)[ok])
    return series


def make_windows(series, farms, win=24, gap=6, per_farm=40):
    """Random windows; mask a contiguous gap in the middle third."""
    out = []
    for f in farms:
        dates, x, doy = series[f]
        if len(x) < win + 1:
            continue
        starts = rng.integers(0, len(x) - win, size=per_farm)
        for s in starts:
            g0 = s + win // 3 + rng.integers(0, max(1, win // 3 - gap))
            out.append((f, s, g0, g0 + gap))
    return out


class Encoder:
    def __init__(self, d_in, d_lat=32, d_hid=64):
        self.W1 = rng.normal(0, 1 / np.sqrt(d_in), (d_in, d_hid))
        self.W2 = rng.normal(0, 1 / np.sqrt(d_hid), (d_hid, d_lat))

    def __call__(self, x):  # x: (..., d_in)
        return np.tanh(np.tanh(x @ self.W1) @ self.W2)


class Predictor:
    """MLP context -> latent, manual backprop + Adam."""
    def __init__(self, d_in, d_lat=32, d_hid=64):
        self.W1 = rng.normal(0, 1 / np.sqrt(d_in), (d_in, d_hid)); self.b1 = np.zeros(d_hid)
        self.W2 = rng.normal(0, 1 / np.sqrt(d_hid), (d_hid, d_lat)); self.b2 = np.zeros(d_lat)
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = 0

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x):
        h = np.tanh(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2, h

    def step(self, x, y, lr=3e-3):
        pred, h = self.forward(x)
        err = pred - y
        loss = float(np.mean(err ** 2))
        d = 2 * err / err.size
        gW2 = h.T @ d; gb2 = d.sum(0)
        dh = (d @ self.W2.T) * (1 - h ** 2)
        gW1 = x.T @ dh; gb1 = dh.sum(0)
        grads = [gW1, gb1, gW2, gb2]
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params(), grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g ** 2
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return loss


def context_vec(enc, x_win, doy_win, gap_mask):
    vis = ~gap_mask
    lat = enc(x_win[vis]).mean(0)
    ang = 2 * np.pi * doy_win[gap_mask].mean() / 365.25
    return np.concatenate([lat, [np.sin(ang), np.cos(ang)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    series = load_series(args.series)
    farms = sorted(series)
    rng.shuffle(farms)
    n_test = max(20, len(farms) // 5)
    test_farms, train_farms = farms[:n_test], farms[n_test:]
    print(f"farms total={len(farms)} train={len(train_farms)} test={len(test_farms)}")

    # standardization from train farms only
    allx = np.vstack([series[f][1] for f in train_farms])
    mu, sd = allx.mean(0), allx.std(0)
    norm = {f: (series[f][0], (series[f][1] - mu) / sd, series[f][2]) for f in farms}

    enc = Encoder(len(FEATURES))
    pred = Predictor(32 + 3)

    def batch(windows):
        ctx, tgt = [], []
        for f, s, g0, g1 in windows:
            _, x, doy = norm[f]
            xw, dw = x[s:s + 24], doy[s:s + 24]
            mask = np.zeros(24, bool); mask[g0 - s:g1 - s] = True
            base = context_vec(enc, xw, dw, mask)
            for i in np.where(mask)[0]:
                ctx.append(np.concatenate([base, [i / 24.0]]))
                tgt.append(enc(xw[i:i + 1])[0])
        return np.array(ctx), np.array(tgt)

    train_win = make_windows(norm, train_farms, per_farm=40)
    X, Y = batch(train_win)
    for ep in range(args.epochs):
        idx = rng.permutation(len(X))
        losses = [pred.step(X[idx[i:i + 256]], Y[idx[i:i + 256]])
                  for i in range(0, len(X), 256)]
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep} latent_mse={np.mean(losses):.4f}")

    # ridge probe latent -> features, train farms
    lat_tr = np.vstack([enc(norm[f][1]) for f in train_farms])
    x_tr = np.vstack([norm[f][1] for f in train_farms])
    A = np.hstack([lat_tr, np.ones((len(lat_tr), 1))])
    probe = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ x_tr)

    # seasonal climatology from train farms (by doy bin)
    clim = {}
    for f in train_farms:
        _, x, doy = norm[f]
        for xi, d in zip(x, doy):
            clim.setdefault(int(d // 16), []).append(xi)
    clim = {k: np.mean(v, 0) for k, v in clim.items()}
    clim_global = np.mean(list(clim.values()), 0)

    test_win = make_windows(norm, test_farms, per_farm=40)
    errs = {k: [] for k in ["jepa", "linear", "climatology"]}
    for f, s, g0, g1 in test_win:
        _, x, doy = norm[f]
        xw, dw = x[s:s + 24], doy[s:s + 24]
        mask = np.zeros(24, bool); mask[g0 - s:g1 - s] = True
        truth = xw[mask]
        base = context_vec(enc, xw, dw, mask)
        ctx = np.vstack([np.concatenate([base, [i / 24.0]])
                         for i in np.where(mask)[0]])
        lat_hat, _ = pred.forward(ctx)
        jepa = np.hstack([lat_hat, np.ones((len(lat_hat), 1))]) @ probe
        t = np.arange(24)
        linear = np.vstack([np.interp(t[mask], t[~mask], xw[~mask, j])
                            for j in range(len(FEATURES))]).T
        clima = np.vstack([clim.get(int(d // 16), clim_global) for d in dw[mask]])
        for name, est in [("jepa", jepa), ("linear", linear), ("climatology", clima)]:
            errs[name].append((est - truth) ** 2)

    out = {}
    for name, e in errs.items():
        mse = np.vstack(e).mean(0)
        out[name] = {FEATURES[i]: float(np.sqrt(mse[i]) * sd[i])
                     for i in range(len(FEATURES))}
        out[name]["mean_rmse_normalized"] = float(np.sqrt(np.vstack(e).mean()))
    print(json.dumps(out, indent=2))
    with open("jepa_results.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
