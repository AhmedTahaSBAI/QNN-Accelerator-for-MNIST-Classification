# MNIST INT8 QNN Accelerator on Artix-7

This repository contains a quantized neural network (QNN) for MNIST digit classification, its VHDL inference accelerator, Python model/export tools, and a Vivado project. The selected FPGA part is `xc7a100tlfgg676-2L` (Artix-7).

## Project snapshot

| Metric | Recorded result |
|---|---:|
| Network | 784 -> 128 -> 128 -> 10 |
| RTL batch simulation | 1,853 / 2,000 correct (92.65%; testbench prints 92%) |
| Float Keras test accuracy | 97.56% (saved notebook output) |
| QAT Keras test accuracy | 97.65% (saved notebook output) |
| INT8 TFLite test accuracy | Not recorded for the complete test set |
| DSP48E1 | 133 / 240 |
| LUT | 6,537 |
| Flip-flops | 15,657 |
| Block RAM | 0 |
| Clock constraint | 15 ns (66.667 MHz) |
| Routed WNS | +0.289 ns |
| Tool version | Vivado 2025.2.1 |

The accuracy above is from RTL simulation, not a physical board measurement. The saved Vivado log also contains a separate 200-image run at 94% (188/200); that result should not be confused with the 2,000-image batch.

The latest routed timing report says the specified timing constraints are met. Those constraints currently include a clock period only; Vivado also flags 10 inputs and 15 outputs without I/O delay constraints. Older root-level timing reports in `try/` disagree with the latest routed report, so regenerate reports before using these figures as final sign-off.

## 1. End-to-end flow

```text
MNIST data
   |
   v
Keras float model -> quantization-aware training -> fully INT8 TFLite
                                                   |
                                                   v
                                          python/export_fpga.py
                                                   |
                        weights, biases, test vectors, quantization constants
                                                   |
                                                   v
                       VHDL qnn_core -> Vivado synthesis and implementation
                                                   |
                                                   v
                                    prediction (digit 0 through 9)
```

The Python side trains and converts the model and exports the files consumed by the hardware. The VHDL core performs inference; it does not train the network. The top-level core accepts image pixels from an external source, so the image store itself is outside the accelerator.

## 2. Network and quantization

| Layer | Input values | Neurons | Activation |
|---|---:|---:|---|
| Input image | 784 INT8 pixels (28 x 28) | - | - |
| Hidden layer 1 (HL1) | 784 | 128 | ReLU |
| Hidden layer 2 (HL2) | 128 | 128 | ReLU |
| Output | 128 | 10 | None |

The output is the index of the largest of the ten output scores. No softmax is needed for this argmax decision.

Inputs, weights, and activations are 8-bit signed values. Biases and MAC accumulators are 32-bit signed values. The MAC centers each input and weight by subtracting its zero point before multiplication. The shared requantizer scales the accumulator, adds the output zero point, and saturates to INT8:

```text
y = clamp(((acc * M_FIXED) >> SHIFT) + ZP_OUT, -128, 127)
```

The checked-in parameters in `rtl/qnn_params_pkg.vhd` are:

| Layer | Input zero point | Weight zero point | Output zero point | `M_FIXED` | `SHIFT` |
|---|---:|---:|---:|---:|---:|
| HL1 | -128 | 0 | -128 | 2,126,971 | 31 |
| HL2 | -128 | 0 | -128 | 5,043,385 | 30 |
| Output | -128 | 0 | 30 | 365,461 | 28 |

The current exporter supports per-tensor quantization. It explicitly rejects tensors with multiple per-channel scales, so the draft claim that every neuron has a separate multiplier and shift does not describe the current exporter or parameter package.

## 3. Hardware architecture

![QNN accelerator datapath and control architecture](architecture.svg)

*Figure: The shared 128-neuron datapath, parameter memories, requantizer, activation storage, and controller.*

### 3.1 Top-level hierarchy

```text
top                         rtl/top.vhd; compatibility/IP wrapper
└── qnn_core                inference datapath and memory connections
    ├── global_fsm          layer sequencing and control
    ├── compute_engine      128 parallel neuron_wrapper instances
    │   └── neuron_wrapper  MAC + bias adder + ReLU/result selection
    ├── weight_rom / bias_rom
    ├── shared requantizer
    ├── HL1 and HL2 activation registers
    └── argmax               ten-class winner selection
```

`rtl/component.xml` describes the Vivado IP component as `top`, version 1.0. The project top is also named `top`; `rtl/top.vhd` forwards its ports to `qnn_core`. There is no separate `fpga_top.vhd` or board-specific wrapper in the current source tree.

### 3.2 Reused, parallel compute engine

The controller processes HL1, HL2, and the output layer sequentially, reusing one 128-neuron compute engine. Within a layer, the same input value is broadcast to the neuron datapaths, which multiply it by their respective weights and accumulate in parallel. This uses substantially fewer multipliers than implementing every network connection as independent hardware, in exchange for processing the layers over multiple cycles.

The input index advances through 784 pixels for HL1, then through 128 stored activations for each of HL2 and the output layer. The `image_addr` output requests pixels from external image memory; `image_pixel` supplies the addressed byte. For later layers, the input mux selects values from the internal activation registers.

### 3.3 Neuron and parameter memories

Each neuron wrapper contains a MAC accumulator, a bias adder, and a registered ReLU result. ReLU is enabled for the two hidden layers and bypassed for the output layer. Biases are added after the MAC accumulation.

Weights are held in synchronous, file-initialized ROM instances: one for each of 128 HL1 neurons, 128 HL2 neurons, and 10 output neurons. The output layer uses only ten of the 128 compute lanes. Bias ROMs provide the selected neuron's bias. The RTL uses independent ROM instances for parallel weight access; however, the saved Vivado utilization report shows **zero BRAMs**, so these should not be described as block-RAM-backed in the current implementation.

### 3.4 Shared requantizer and activation storage

After a layer's accumulations and biases are ready, the core selects the pre-requantization neuron values one at a time and sends them through one shared four-stage requantizer:

1. Multiply the 32-bit accumulator by the fixed-point multiplier.
2. Arithmetic right shift.
3. Add the output zero point.
4. Saturate to signed INT8.

The result index is delayed to match the pipeline, and requantized hidden-layer values are saved in the corresponding activation register. Sharing the requantizer avoids replicating its scaling multiplier across all 128 neurons, at the cost of serial post-processing.

### 3.5 Controller and argmax

`global_fsm.vhd` is a clocked state machine. `start` moves it out of `IDLE`; internal counters sequence the MAC, bias, ReLU, requantization, storage, and classification phases. It asserts `done` in `FINISHED`. The argmax wait is currently a fixed four-cycle counter rather than a completion handshake.

`argmax.vhd` compares the ten signed output scores using a pipelined tournament structure and carries each candidate's index with its value. Its comparisons choose the higher index when values tie.

### 3.6 Interface and simulated latency

| Port | Direction | Description |
|---|---|---|
| `clk` | Input | Accelerator clock |
| `rst` | Input | Active-high synchronous reset |
| `start` | Input | Start an inference |
| `image_addr` | Output | Address of the requested image pixel |
| `image_pixel` | Input | Pixel byte from external image memory |
| `prediction` | Output | 4-bit class index, 0-9 |
| `done` | Output | Inference-complete indication |

The saved batch simulation advances by about 18,690 ns per image with the testbench's 10 ns clock, or approximately 1,869 clock cycles per inference. At the 15 ns implementation clock constraint, the same cycle count would correspond to about 28 microseconds. This is derived from RTL simulation, not measured board throughput.

## 4. Python training and export

The `python/` directory contains:

- `qnn_project.ipynb`: trains a float32 MNIST model (Flatten, Dense 128 ReLU, Dense 128 ReLU, Dense 10), applies QAT with TensorFlow Model Optimization, then converts to fully INT8 TFLite using a representative dataset.
- `mnist_qnn_int8.tflite`: exported quantized model consumed by the FPGA exporter.
- `base_model.h5`: saved floating-point model.
- `export_fpga.py`: extracts the three fully connected operations, exports weights/biases and quantization parameters, and generates a single test image plus a test batch.
- `generate_test_image.py`, `generate_test_images.py`, `generate_test_labels.py`: standalone test-vector generators.
- `export_fpga.ipynb`: notebook interface for the export functions.
- `requirements.txt`: tested with Python 3.10; pins TensorFlow 2.13.0, TensorFlow Model Optimization 0.8.0, and NumPy 1.24.3.

The saved notebook output reports 97.56% test accuracy for the float model and 97.65% for the QAT model. It records the INT8 TFLite model size as 119.2 KB, but does not record a complete test-set accuracy for that converted model.

### Export outputs

When run with the repository root as `--project-root`, `export_fpga.py` writes:

| Output | Purpose |
|---|---|
| `mem/hl1_n*.mem`, `mem/hl2_n*.mem`, `mem/out_n*.mem` | Decimal weight values, one file per neuron |
| `mem/bias_hl1.mem`, `mem/bias_hl2.mem`, `mem/bias_out.mem` | Decimal INT32 biases |
| `rtl/qnn_params_pkg.vhd` | Generated dimensions, zero points, multipliers, and shifts |
| `params/quant_params.json`, `params/export_summary.txt` | Machine-readable and human-readable parameter summaries |
| `mem/test_image.mem`, `mem/test_image_label.txt` | Single-image test vector and expected label |
| `mem/test_images.mem`, `mem/test_labels.mem` | Flattened batch pixel data and expected labels |

The exporter writes decimal text files and can optionally write hexadecimal debug files with `--write-hex`. It first removes matching generated weight, bias, and test files under `mem/`, then recreates them. Review or back up any local changes to those generated files before running it.

The current `qnn_params_pkg.vhd` header mentions `python/export_qnn_for_vhdl.py`, which is not present in this repository. The exporter currently present is `python/export_fpga.py`.

## 5. Verification

Two VHDL testbenches are provided:

- `tb/qnn_core_tb.vhd`: single-image inference using `test_image.mem`.
- `tb/qnn_core_batch_tb.vhd`: batch inference using `test_images.mem` and `test_labels.mem`; configured for 2,000 images and reports predictions and aggregate accuracy.

The saved 2,000-image Vivado simulation log reports **1,853 correct out of 2,000**. The testbench prints integer-truncated accuracy, hence `92%`; the exact ratio is 92.65%. The earlier 200-image run reports 188/200 (94%). The testbench labels represent the MNIST expected classes.

The testbenches open data files by bare filename. The checked-in test vectors are under `tb/`, while `export_fpga.py` writes generated test vectors under `mem/`. Make sure the files the testbench expects are available in the simulator's working directory; the Vivado project should also be configured with the desired simulation top. No same-input software-vs-RTL comparison report is included.

### Example simulation waveform

![Vivado XSim waveform at inference completion](simulation.png)

*The waveform shows the single-image simulation at completion: `done` is asserted and the predicted class is 9. This is a simulation capture, not a physical FPGA measurement.*

## 6. Vivado implementation

The project is `try/try.xpr`. It targets `xc7a100tlfgg676-2L`; the clock constraint in `try/try.srcs/constrs_1/new/constraints1.xdc` is 15 ns. The latest routed report is `try/try.runs/impl_1/top_timing_summary_routed.rpt`, and the placed utilization report is `try/try.runs/impl_1/top_utilization_placed.rpt`.

| Resource / timing metric | Reported value |
|---|---:|
| Slice LUTs | 6,537 |
| Slice registers | 15,657 |
| DSP48E1 | 133 / 240 |
| Block RAM tiles | 0 / 135 |
| Clock period | 15 ns |
| Clock frequency | 66.667 MHz |
| Routed WNS | +0.289 ns |
| Setup failing endpoints | 0 |

These are Vivado implementation-report figures for the current project snapshot. A positive WNS means the constrained paths meet the specified 15 ns clock; it does not establish board-level timing because input/output delays and board pin constraints are not specified in the current XDC.

## 7. Running the project

### Python export

Use Python 3.10 and install the pinned packages:

```sh
python -m pip install -r python/requirements.txt
```

From the repository root, regenerate the hardware parameters and 2,000-image test batch from the included TFLite model:

```sh
python python/export_fpga.py --project-root . --tflite python/mnist_qnn_int8.tflite --sample-index 0 --batch-start 0 --batch-count 2000 --write-hex
```

This command rewrites generated files under `mem/` and `rtl/qnn_params_pkg.vhd`; inspect the resulting diff before using or committing the regenerated artifacts. The exporter loads MNIST through `tensorflow.keras.datasets`.

To retrain the model, open `python/qnn_project.ipynb` in Jupyter and run its cells. To export using the notebook, open `python/export_fpga.ipynb` with the project root set to the repository.

### Vivado simulation and implementation

Open `try/try.xpr` in Vivado 2025.2.1. The project currently selects `qnn_core_tb` as its simulation top. For batch simulation, add/select `tb/qnn_core_batch_tb.vhd` as the simulation top if it is not already in the simulation sources, and ensure the test vector files resolve from the simulation working directory. Synthesis and implementation can then be launched from the project.

There is no checked-in project-creation Tcl script or board-specific pin-constraint file. The scripts under `try/try.runs/` are Vivado-generated run files, not a maintained project-generation flow.

## 8. Repository layout

```text
rtl/       VHDL core, FSM, datapath, ROMs, packages, IP metadata
mem/       Weight and bias ROM initialization files
tb/        VHDL testbenches and MNIST test vectors
python/    Training/export notebooks, scripts, dependencies, model artifacts
try/       Vivado project, constraints, simulation and implementation outputs
README.md  Project and architecture documentation
```

## 9. Current limitations and follow-up

- The exporter supports per-tensor quantization only; per-channel tensor scales are rejected.
- The layers and shared requantizer are time-multiplexed/sequenced to reduce hardware area, which limits throughput.
- The argmax completion delay is hard-coded to four cycles instead of using a `done_argmax` handshake.
- The XDC defines a clock but no external input/output delay constraints or board pin assignments.
- The complete INT8 TFLite test accuracy and a same-sample software-versus-RTL comparison have not been recorded.
- The latest routed report meets the clock constraint, but older timing reports in `try/` show a different WNS. Regenerate reports after the final source changes and keep only the current result when reporting sign-off.
- No FPGA board bring-up result or repository license is documented.

## 10. Author

Taha, engineering student at INPT (Institut National des Postes et Télécommunications), Rabat, specializing in Embedded Systems and Digital Services.
