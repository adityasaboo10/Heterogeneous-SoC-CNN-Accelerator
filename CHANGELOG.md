# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The history below was reconstructed from the README's Implementation Timeline
(V1.x, V2.x, V3.x) and the `git log`. No releases or tags existed before this file
was written; the dates given are the dates of the commits proposed as the release
points. Entries marked **TODO: confirm** could not be pinned to a specific commit.

## [Unreleased]

### Added

- Apache License 2.0 (`LICENSE`) and `NOTICE`.
- SPDX license headers in the hand-written Verilog and Python sources.
- `CITATION.cff` citation metadata.
- This changelog.
- README badges and sections for successor work, citation and license.

## [3.0.0] - 2026-10-02

LeNet-5 dense CNN accelerator (README timeline V3.0–V3.4). The LeNet-5 RTL and
software were committed together on 2026-09-29, so V3.0, V3.1 and V3.3 cannot be
separated in the git history; V3.2 and V3.4 have their own commits on 2026-10-01.

### Added

- Six parallel 3×3 vector engines (54 DSP-backed MACs) for simultaneous Conv1
  filter execution (V3.0). `rtl/lenet5/`
- Five-stage 6-to-1 channel accumulator supporting Conv2 channel accumulation,
  bias, ReLU, requantization, clamping and bypass modes (V3.1).
  `rtl/lenet5/Channel_Accumulator_6to1.v`
- Runtime active-width and expected-output-beat configuration through AXI4-Lite,
  so Conv1 and Conv2 run natively at 28×28 and 13×13 (V3.2).
- Python flows for hardware Conv1/Conv2 with ARM pooling and fully connected
  layers: Conv1 six-filter visualizer with NumPy reference check, end-to-end digit
  classification and live webcam inference (V3.3). `software/lenet5/`
- Quantized LeNet-5 parameters. `models/lenet5/`
- PYNQ-Z2 overlay `deploy/pynq/lenet5/test_varwidth.bit` and `.hwh`.
- LeNet-5 resource-utilization reports. `results/lenet5/`

### Changed

- K−1 line buffering: the four-buffer rotation is replaced by two stored rows plus
  the current input stream, reducing the six-engine IP from 12 to 6 BRAMs and from
  4,334 to 3,890 LUTs (V3.4).
- Repository reorganized into `rtl/`, `ip/`, `software/`, `tb/`, `results/`,
  `models/` and `deploy/`, each split into `2d_processing/` and `lenet5/`.
- README rewritten for the CoreVision LeNet-5 design.

## [2.0.0] - 2026-08-16

Native signed hardware and resource optimization for the 2D accelerator (README
timeline V2.0–V2.2).

### Added

- Native signed multiplication and accumulation in the convolution datapath
  (V2.0).
- BRAM-based line buffer (`Line_buffer_bram.v`), replacing distributed LUT-RAM
  storage and cutting reported LUT use from 12,360 to 4,839 (V2.1).
- Reusable, preallocated DMA buffers outside the processing hot path (V2.2).
  **TODO: confirm** which commit introduced this.
- Signed-kernel hardware edge-detection test (`car_image_conv_test1_negative.py`)
  and pure-CPU baseline benchmark (`pure_cpu_test.py`).
- Packaged 3×3, 5×5 and 9×9 convolution IP archives.
- Live video edge detection, RGB edge detection and live multiple-filter demos.
- Benchmark images for CPU, FPGA without BRAM, and FPGA with BRAM and
  preallocated DMA.

### Changed

- Output pixel order in `ReadController` reversed.

## [1.0.0] - 2026-06-15

Configurable 2D image-processing accelerator (README timeline V1.0–V1.1).

### Added

- Processing element and vector engine for 3×3 convolution.
- AXI controller, line buffers, read controller and pipelining top level.
- AXI4-Stream output wrapper for AXI DMA.
- Testbenches for the top level and the AXI DMA path.
- PYNQ test scripts for the custom vector engine, including 256×256 images.
- Line buffer size raised from 20 to 256 pixels.
- Software compensation for signed kernels: split into positive sub-kernels and
  recombine in software (V1.1). `car_image_conv_test1_positive_kerneldecomp.py`

### Fixed

- AXI4-Stream DMA deadlock: the output-pixel count is exposed through runtime
  AXI4-Lite control so TLAST marks the correct frame boundary (V1.0).
  **TODO: confirm** the commit; in the repository RTL, `AXIS_Output_Wrapper.v`
  still takes `TOTAL_PIXELS` as a parameter, so the runtime register may live only
  in the packaged IP.

[Unreleased]: https://github.com/adityasaboo10/Heterogeneous-SoC-CNN-Accelerator/compare/v3.0.0...HEAD
[3.0.0]: https://github.com/adityasaboo10/Heterogeneous-SoC-CNN-Accelerator/compare/v2.0.0...v3.0.0
[2.0.0]: https://github.com/adityasaboo10/Heterogeneous-SoC-CNN-Accelerator/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/adityasaboo10/Heterogeneous-SoC-CNN-Accelerator/releases/tag/v1.0.0
