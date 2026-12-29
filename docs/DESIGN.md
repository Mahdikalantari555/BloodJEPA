# BloodJEPA design

## Pipeline

1. **Capillary** reads Landsat scenes (own GeoTIFF reader, no GDAL),
   applies QA/cloud masking and field polygons, emits per-field series.
2. **BloodJEPA encoder** maps each timestep (NDVI, NDWI, EVI, CWC, LST,
   day-of-year) to a 32-d latent.
3. **Predictor** predicts masked-gap latents from visible context.
4. **Outputs**: daily reconstructed series with uncertainty (ensemble /
   latent-distance based), anomaly score = latent prediction error on
   observed dates, visit-priority ranking.

## Port plan to Blood/BloodTorch

- v0 (this repo): NumPy reference, fixed random-feature encoder,
  hand-written backprop predictor. Purpose: lock the evaluation protocol
  and baselines before porting.
- v1: trainable encoder + predictor in BloodTorch (arena-tape autograd),
  EMA target encoder, variance regularization against latent collapse.
- v2: Capillary-native series builder in Blood; single binary:
  scenes in, reconstructed series + anomaly flags out.

## Evaluation protocol (locked)

- Held-out fields, artificial contiguous gaps (6 steps), identical windows
  for all methods.
- Baselines: linear interpolation, seasonal climatology.
- Success: beat both on NDVI and CWC gap RMSE.
- Report negative results as results.

## Risks

- Latent collapse without EMA/variance terms.
- Linear interpolation is a strong baseline for smooth phenology; JEPA
  must win on longer gaps and anomaly detection, not only short gaps.
- Reconstruction must never be presented as observation.
