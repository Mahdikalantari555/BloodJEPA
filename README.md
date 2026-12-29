# BloodJEPA 🩸

A lightweight JEPA (Joint-Embedding Predictive Architecture) for Landsat
8/9 farm time series, built on [Blood](https://github.com/anomalyco/blood),
[Capillary](https://github.com/Mahdikalantari555/capillary) for geospatial
I/O, and [BloodTorch](https://github.com/Mahdikalantari555/BloodTorch) for
training. CPU-first, small, and honest about what it can claim.

## Questions

1. **Can cloudy pixels be recovered?** Not as true observations. BloodJEPA
   predicts the *latent state* of a field through a cloud gap, with
   uncertainty — a reconstruction, never a measurement.
2. **Can stress be detected?** As an anomaly: when the observed trajectory
   departs from the predicted latent trajectory, the field is flagged for
   a visit. BloodJEPA does not diagnose stress cause or type.
3. **Can we build daily data?** A daily *reconstructed* series with
   uncertainty bands, clearly labelled as reconstruction, not observation.

## Design

- Input: per-field Landsat time series (NDVI, NDWI, EVI, canopy water,
  land-surface temperature), irregularly sampled, cloud gaps masked.
- Encoder: per-timestep MLP into a 32-d latent (v0: fixed random features
  in the NumPy reference; trainable encoder is the BloodTorch port target).
- Predictor: MLP from pooled visible context + day-of-year + relative
  position to the latent of each masked timestep. JEPA objective: predict
  in latent space, no pixel reconstruction.
- Probe: ridge regression latent → features, for evaluation only.
- Capillary reads scenes and builds field series; BloodTorch trains.

## Locked success criterion

On artificial contiguous gaps over held-out fields, BloodJEPA must beat
**both** linear interpolation and seasonal climatology on gap RMSE for
NDVI and canopy water. If it does not, that is the reported result.

## v0 result (2026-12-29, NumPy reference)

490 sugarcane fields, Landsat 2013–2026 series; 392 train / 98 held-out
fields; 24-step windows, 6-step contiguous gaps.

| Method | NDVI RMSE | CWC RMSE | Mean normalized RMSE |
|---|---:|---:|---:|
| BloodJEPA v0 | 0.101 | 0.204 | **0.488** |
| Linear interpolation | **0.087** | **0.194** | 0.497 |
| Seasonal climatology | 0.188 | 0.367 | 0.741 |

Honest verdict: **criterion not yet met.** BloodJEPA beats climatology
clearly and linear interpolation on mean normalized RMSE, but still loses
to linear interpolation on NDVI and CWC specifically. Next step is a
trainable encoder (BloodTorch port) and longer context.

## Capillary vs NumPy benchmark (2026-12-29)

Workload: NDVI mean over 30 real Landsat scenes, nir08+red, end-to-end.
Capillary timing includes process startup; Python timing excludes
interpreter startup (stated openly). See `benchmarks/`.

| Implementation | ms/scene |
|---|---:|
| Rasterio+NumPy, scaled reflectance | 48.0 |
| Rasterio+NumPy, raw DN | 33.5 |
| Capillary CLI (608,904-byte binary) | 52.4 |

Honest verdict: **Capillary is not faster than NumPy on this workload
today** — about 1.6× slower than raw-DN NumPy per scene including process
startup. Note also a semantic difference found by the benchmark:
Capillary's NDVI is computed on raw DN, while scaled-reflectance NDVI
differs by up to 0.15 in scene mean. Values match raw-DN NumPy exactly.

## Layout

- `src/jepa_prototype.py` — NumPy reference JEPA, runnable today
- `benchmarks/` — Capillary vs NumPy benchmark and results
- `docs/DESIGN.md` — architecture and Blood/BloodTorch port plan
- `todo.md` — roadmap

## Claim boundaries

Reconstructed values are not observations. Anomaly flags are visit
priorities, not stress diagnoses. No field-accuracy claim is made without
independent reference data. Private farm geometry is never shipped as a
fixture; the prototype reads user-supplied aggregated series at runtime.
