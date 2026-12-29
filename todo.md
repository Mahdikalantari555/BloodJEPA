# BloodJEPA todo

- [x] Repo scaffold, README, design, locked success criterion
- [x] Capillary vs NumPy/Rasterio benchmark on real Landsat scenes
- [x] JEPA v0 NumPy reference: beats climatology, not yet linear interp on NDVI/CWC
- [x] Heavy JEPA in BloodTorch vs PyTorch CPU (2026-12-29): beats interpolation on 16-step gap; PyTorch faster at dense compute, Blood wins size/RSS/startup
- [ ] Trainable encoder + EMA target in BloodTorch (v1)
- [x] Longer-gap evaluation (16 steps): JEPA beats interpolation on NDVI/CWC
- [ ] 24-step gap evaluation
- [ ] Anomaly score evaluation with injected stress events
- [ ] Daily reconstructed series output with uncertainty bands
- [x] Fix raw-DN vs scaled NDVI semantics in Capillary (`--landsat`, exact vs NumPy)
- [ ] Capillary-native series builder
- [x] GitHub repository creation and first push
