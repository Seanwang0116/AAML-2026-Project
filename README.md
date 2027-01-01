# BERT-Medium NPU on an Arty A7-100T

An int8 NPU for a RISC-V SoC on a small FPGA, with the TensorFlow Lite Micro
kernels, driver and graph rewrites that feed it. It runs BERT-Medium
(8 encoder layers, 125 tokens) in about **54 ms per inference**, with outputs
byte-identical to the reference on all 5 course test inputs.

Team project for AAML 2026 (NYCU). See [My contribution](#my-contribution) for
the parts I built.

## Results

| | |
|---|---|
| Latency, 5 inferences | **272 ms** (28.6 M cycles at 105 MHz) |
| Course baseline (stock software on the CPU, 65 MHz) | about 4,049 s |
| Correctness | 5 / 5 golden tests pass on the board |
| Timing | 105 MHz, WNS +0.136 ns, built from a fresh clone |
| FPGA resources | 51.7 K LUT (81.5%), 133 / 135 BRAM, 240 / 240 DSP |

The baseline is unaccelerated software, so the ratio to it (about 14,900x)
says more about the starting point than about the hardware. The steps between
accelerated versions are the more useful comparison:

| Version | 5 inferences | Clock | Main changes |
|---|---|---|---|
| Round 29 | 674 ms | 95 MHz | GEMM, element-wise and softmax engines; two channels per DSP |
| Round 49 | 499 ms | 95 MHz | Fused LayerNorm, data kept on chip between ops |
| Round 63 | 437 ms | 105 MHz | CPU timing fixes, CPU / NPU overlap |
| Round 66 | **272 ms** | 105 MHz | Streaming LayerNorm engine, sparse FFN, skipped attention heads |

## Architecture

```mermaid
flowchart LR
  CPU["RISC-V CPU (rv32im)<br/>TFLM kernels + driver"] -- "custom instructions" --> TOP["NPU control"]
  TOP --> GEMM["GEMM<br/>25 x 8 DSP array"]
  TOP --> LN["LayerNorm<br/>4 elements / cycle"]
  TOP --> ROW["Softmax / row sums"]
  GEMM <--> XB[("On-chip X banks")]
  LN <--> XB
  GEMM <--> AXI["AXI reader / writer"]
  LN <--> AXI
  ROW <--> AXI
  AXI <--> DDR[("DDR3")]
  AXI -- "invalidate lines" --> DC["CPU D-cache"]
```

- **GEMM** handles fully connected layers and attention products. For fully
  connected layers each DSP computes two output channels, 400 MACs per cycle.
- **LayerNorm** runs a whole int8 LayerNorm and its residual ADD in one pass.
- **X banks** pass results between engines without a trip through DDR.
- **Coherence** is in hardware: the NPU invalidates the D-cache lines it writes.

## My contribution

I worked on rounds 30-49 (674 to 499 ms) and 64-66 (437 to 272 ms).

**Streaming LayerNorm engine** ([`npu_ln.v`](Platform/hw/srcs/npu_ln.v)).
TFLite expresses each LayerNorm as ten int8 ops. The earlier fused version
needed four launches of a general element-wise engine. This engine works on
three rows at once in three pipeline stages and needs one launch. Every
intermediate int8 rounding is preserved: the cheaper fixed-point form of each
step is checked against TFLM's arithmetic for every possible input pair before
it is used.

**Skipping work without changing the result.**
- *Sparse FFN* ([`npu_sparse.v`](Platform/hw/srcs/npu_sparse.v)): the hardware
  records which activation columns are entirely at the zero point, and the
  next layer skips them and their weights. Each skipped term is `0 * w`. One
  such layer drops from 328 K cycles to 34-112 K in the profiled sample.
- *Reference rows*: computes `(x - ref) * W` with a precomputed correction in
  the bias, so columns equal to `ref` can be skipped. This holds for any `ref`.
- *Uniform attention heads*: when the range of a head's scores shows that its
  softmax is constant, the head reduces to one column sum of V.

**Keeping data on chip.** LayerNorm and FFN outputs go straight into the
GEMM's input buffers. Outputs that only the NPU reads are not written to DDR.

**Offline graph rewrites** ([`tools/model_rewrite/`](tools/model_rewrite/)).
I added passes to the team's rewrite tool, which reduces the model from 358 to
65 ops.

### Teammates

- **oscar920101**: the first NPU (GEMM with two channels per DSP, element-wise
  and softmax engines), hardware coherence, the rewrite tool, and the first
  clock increases.
- **Paul0413**: rounds 50-63, including the CPU timing work for 105 MHz and
  CPU / NPU overlap.

## Two problems worth reading about

**Simulation passed, the board was wrong.** The first LayerNorm engine passed
every RTL test and gave wrong outputs on the FPGA. Running the synthesized
netlist in lock step with the RTL exposed the cause: a true dual-port RAM
shared one port between reads and writes through an address mux, and Vivado
2024.1 dropped the mux, so writes went to the read address. The table now has
separate read and write ports.

**110 MHz did not close.** It first failed by 0.476 ns. After more timing
work it still failed by 0.111 ns, on four paths in the CPU rather than the NPU.
Builds vary by about ±0.3 ns, so the design stays at 105 MHz.

## Verification

| Level | Check |
|---|---|
| RTL | 271 cases in Verilator and xsim, with and without random AXI stalls |
| Model | Rewritten and original models compared on random inputs, byte for byte |
| Board | 5 golden tests, repeated runs, and a CPU stress test |
| Timing | Rebuilt from a fresh clone, because builds in the working tree differ |

## Limitations

- Latency depends on the input, because skipping does: 5.35-6.21 M cycles
  across the five samples.
- The neuron order, head order and reference rows were chosen using those same
  samples. They affect speed only, not results, so other inputs may run slower.
- The design is sized for this model (up to 125 tokens, 2048 FFN neurons) and
  uses every DSP on the device.

## Build and run

Needs Vivado 2024.1, a RISC-V toolchain and an Arty A7-100T.

```sh
cd Platform
make prog   # build the bitstream and program the board
make run    # build and upload the software, then choose "t" in the menu
```

Without a board, after `make sw_build` in `Platform/`:

```sh
tools/hw_sim/vl/run.sh                  # RTL tests (Verilator)
tools/host_sim/compare_models.sh 100    # original vs rewritten model
```

## Repository guide

| Path | Contents |
|---|---|
| [`Platform/hw/srcs/`](Platform/hw/srcs/) | NPU (`NPU.v`, `npu_*.v`) and CPU RTL |
| [`Platform/sw/project/`](Platform/sw/project/) | NPU driver and custom kernels |
| [`tools/`](tools/) | RTL and host simulation, model rewriting, board tests |
| [`docs/NPU_DESIGN.md`](docs/NPU_DESIGN.md) | Full design description |
| [`docs/NOTES.md`](docs/NOTES.md) | Log of every optimization round, including failures |
| [`docs/COURSE_README.md`](docs/COURSE_README.md) | Original course submission notes, including every CPU change |

The SoC platform and CPU come from the course template. `tflite-micro/` is
third-party code from the TensorFlow project.
