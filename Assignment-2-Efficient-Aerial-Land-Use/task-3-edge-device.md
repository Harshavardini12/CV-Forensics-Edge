## Task 3: Edge Hardware Selection

### Recommendation: NVIDIA Jetson Orin Nano Super

I recommend deploying the 50% structured-pruned ResNet-18 on the Jetson Orin Nano Super. It offers the strongest balance of model fit, compute capacity, and inference headroom among the three candidate devices.

The 50% pruned model achieves **96.10% test accuracy** with **2,801,450 parameters**, **10.71 MiB** of raw weights, and **487,876,608 MACs per image**. Using the assignment’s convention that one MAC equals two operations, this is approximately **975.8 million operations per image**.

| Device | Relevant constraints from the device comparison | Assessment for the 50% model |
|---|---|---|
| MAX78000FTHR | 442 KB dedicated memory for CNN weights | The 10.71 MiB model is far too large for the available weight memory. |
| Raspberry Pi 5 (8 GB) | 20 GOPS effective compute rate; 8 GB shared RAM | Compute-only latency is approximately **48.8 ms/image**, close to the 50 ms limit. This leaves almost no time for runtime overhead, so meeting 20 FPS is uncertain. |
| NVIDIA Jetson Orin Nano Super | 2,000 GOPS effective compute rate; 8 GB shared RAM; hardware-accelerated FP16 and INT8 | The model fits comfortably in available memory. Compute-only latency is approximately **0.49 ms/image**, leaving substantially more headroom for runtime overhead and the 20 FPS requirement. |

The compute-only estimates use:

`operations per image ÷ effective operations per second`

They are theoretical estimates from the assignment’s device specifications, not measured inference times on the target boards. My measured **2.23 ms/image** latency was obtained on a Mac using MPS, so it should not be treated as a Jetson or Raspberry Pi benchmark.

The 50% model was selected because it reduces parameters by about **74.9%** and operations per image by about **73.3%** relative to the baseline, while retaining **96.10%** test accuracy. The Jetson is the most technically plausible target because its estimated compute capacity provides meaningful performance margin. Actual deployment should still be validated on the Jetson using the intended inference runtime and numeric precision.