# Interim seed 2026 results (superseded)

These are the Phase 2 seed 2026 numbers from a training run that a session
teardown killed at epoch 28 of 40. `best.keras` held the best checkpoint to that
point (epoch 27, val macro-F1 0.91958), and it was converted and evaluated so
that the Phase 2 table had a third seed while the rerun was in progress.

**They are interim and superseded.** The complete 40 epoch rerun is in
`artifacts/reports/` under the same file names, and that is what the thesis
reports. Nothing in this directory should be quoted as a result; it is kept only
as a record of the interruption.

The Keras and TFLite files of the interrupted run are at
`artifacts/models/mobilenetv2_seed2026_bgaug.interrupted-epoch27/` and
`artifacts/tflite/mobilenetv2_seed2026_bgaug.interrupted-epoch27/`.
