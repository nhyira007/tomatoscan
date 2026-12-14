# On-device latency, every architecture and delegate

Seed 42 throughout. Ten warm-up and fifty measured runs over a fixed image, with a 15 s cool-down between combinations and model load time recorded separately. Latency is the median over the fifty measured runs, in milliseconds; memory is peak PSS.

**The delegate named is the one that actually ran**, which is not always the one requested — see the fallback table below.


## MobileNetV2

| Config | Delegate requested | Delegate that ran | Device | Median ms | p95 ms | Load ms | Peak PSS MB | Thermal |
|---|---|---|---|---:|---:|---:|---:|---|
| FP32 | CPU | cpu-xnnpack | samsung SM-S928U | 12.53 | 12.70 | 90.6 | 222.8 | moderate |
| FP32 | CPU | cpu-xnnpack | Google Pixel 6 | 24.45 | 25.54 | 45.2 | 131.5 | moderate |
| FP32 | NNAPI | nnapi | samsung SM-S928U | 12.56 | 12.73 | 91.9 | 220.7 | moderate |
| FP32 | NNAPI | nnapi | Google Pixel 6 | 23.19 | 25.05 | 76.1 | 117.4 | moderate |
| FP32 | GPU | cpu-xnnpack | samsung SM-S928U | 12.58 | 12.84 | 115.4 | 222.6 | moderate |
| FP32 | GPU | gpu | Google Pixel 6 | 6.98 | 7.62 | 506.7 | 255.8 | moderate |
| INT8 | CPU | cpu-xnnpack | samsung SM-S928U | 4.94 | 5.03 | 61.7 | 177.4 | moderate |
| INT8 | CPU | cpu-xnnpack | Google Pixel 6 | 7.98 | 8.65 | 33.4 | 172.5 | moderate |
| INT8 | NNAPI | nnapi | samsung SM-S928U | 4.94 | 5.02 | 49.3 | 179.0 | moderate |
| INT8 | NNAPI | nnapi | Google Pixel 6 | 2.27 | 4.22 | 1760.0 | 106.7 | moderate |
| INT8 | GPU | cpu-xnnpack | samsung SM-S928U | 4.95 | 4.99 | 80.9 | 180.8 | moderate |
| INT8 | GPU | gpu | Google Pixel 6 | 7.33 | 8.17 | 638.8 | 128.2 | moderate |

## EfficientNet-Lite0

| Config | Delegate requested | Delegate that ran | Device | Median ms | p95 ms | Load ms | Peak PSS MB | Thermal |
|---|---|---|---|---:|---:|---:|---:|---|
| FP32 | CPU | cpu-xnnpack | samsung SM-S928U | 32.27 | 34.34 | 64.8 | 103.3 | severe |
| FP32 | NNAPI | nnapi | samsung SM-S928U | 27.83 | 34.20 | 69.4 | 104.2 | severe |
| FP32 | GPU | cpu-xnnpack | samsung SM-S928U | 27.82 | 34.30 | 149.2 | 106.2 | severe |
| INT8 | CPU | cpu-xnnpack | samsung SM-S928U | 11.82 | 11.89 | 76.3 | 169.3 | severe |
| INT8 | NNAPI | nnapi | samsung SM-S928U | 11.78 | 11.91 | 82.5 | 170.9 | severe |
| INT8 | GPU | cpu-xnnpack | samsung SM-S928U | 11.79 | 11.88 | 119.6 | 172.9 | severe |

## ResNet50

| Config | Delegate requested | Delegate that ran | Device | Median ms | p95 ms | Load ms | Peak PSS MB | Thermal |
|---|---|---|---|---:|---:|---:|---:|---|
| FP32 | CPU | cpu-xnnpack | samsung SM-S928U | 288.29 | 324.49 | 125.4 | 244.9 | severe |
| FP32 | NNAPI | nnapi | samsung SM-S928U | 323.52 | 404.11 | 139.2 | 250.6 | severe |
| FP32 | GPU | cpu-xnnpack | samsung SM-S928U | 245.54 | 248.14 | 226.4 | 278.7 | severe |
| INT8 | CPU | cpu-xnnpack | samsung SM-S928U | 41.11 | 42.01 | 104.0 | 115.4 | severe |
| INT8 | NNAPI | nnapi | samsung SM-S928U | 43.41 | 45.89 | 121.3 | 116.5 | severe |
| INT8 | GPU | cpu-xnnpack | samsung SM-S928U | 59.69 | 61.09 | 165.6 | 108.8 | severe |

## Delegates that did not run as requested

| Device | Architecture | Config | Requested | Actually ran |
|---|---|---|---|---|
| samsung SM-S928U | MobileNetV2 | FP32 | GPU | cpu-xnnpack |
| samsung SM-S928U | MobileNetV2 | INT8 | GPU | cpu-xnnpack |
| samsung SM-S928U | EfficientNet-Lite0 | FP32 | GPU | cpu-xnnpack |
| samsung SM-S928U | EfficientNet-Lite0 | INT8 | GPU | cpu-xnnpack |
| samsung SM-S928U | ResNet50 | FP32 | GPU | cpu-xnnpack |
| samsung SM-S928U | ResNet50 | INT8 | GPU | cpu-xnnpack |

6 of 24 combinations did not run on the delegate requested, 6 of them GPU requests that resolved to the CPU path. Where a GPU row's latency matches its CPU row, that is why: it is the same code path, measured twice.


## Thermal throttling

- **samsung SM-S928U**: 12 of 18 combinations were measured while the device reported severe thermal throttling.

A throttled measurement understates the hardware and is not comparable with a cool one. Rows above carry their own thermal state for this reason; do not quote a throttled latency as the device's capability.


## Conditions each sweep ran under

| Sweep | Battery | Temp C | Power | Aeroplane | Protocol |
|---|---:|---:|---|---|---|
| SM-S928U | 92% | 42.1 | charging | — | pilot, conditions as recorded |
