# Final Project: BERT-Medium Accelerator

A RISC-V system with its own neural network accelerator (NPU), running int8
BERT-Medium on an Arty A7-100T. One inference takes about **54 ms** at 105 MHz,
and every output is **bit-identical** to the reference software.

> ### 👤 [My contribution →](docs/MY_CONTRIBUTION.md)
> This was a team project for AAML 2026 at NYCU. I (Sean) built the LayerNorm
> engine, the logic that skips unneeded work, and the on-chip data path. In my
> two working periods, latency went from 674 to 499 ms and from 437 to
> **272 ms**.

## What it does

The input is a sequence of 125 tokens, and the output is two classification
scores. In between are 8 transformer layers, far too much arithmetic for a small
CPU: the course's software-only baseline needs more than 13 minutes per inference.

This project moves almost all of that work into an NPU on the same FPGA. The CPU
still runs TensorFlow Lite Micro (TFLM), but it mainly tells the NPU what to do
next.

| | |
|---|---|
| Latency | 272 ms for 5 inferences (software baseline: about 4,049 s) |
| Accuracy | No loss: the integer results are the same as TFLM's |
| NPU utilization | Busy for 99.6% of the inference |
| FPGA | 240 / 240 DSPs, 133 / 135 block RAMs, 51.7 K LUTs (81.5%) |
| Timing | 105 MHz with +0.136 ns slack, from a fresh clone |

## System architecture

![System architecture: the CPU starts the NPU with custom instructions, and the NPU reads and writes DDR3 by itself](docs/images/system.drawio.svg)

*Figure 1. System architecture. Orange: weights. Blue: inputs. Green: results.
Dashed red: control.*

Every operation goes through the same five steps, numbered in the figure:

1. **Start.** The CPU writes addresses and sizes into NPU registers with custom
   instructions, then starts one engine.
2. **Load.** The NPU reads inputs and weights from DDR3 by itself.
3. **Compute.** One of three engines does the work. Meanwhile, the CPU prepares
   the next operation.
4. **Hand over.** If the next operation runs on the NPU, the result can go
   straight into its on-chip input banks. It is also written to DDR3 unless
   nothing else reads it.
5. **Stay coherent.** For every line written to DDR3, the NPU invalidates the
   old copy in the CPU's D-cache.

## What runs where

![One inference from tokens to scores, with each step colored by the engine that runs it](docs/images/inference.drawio.svg)

*Figure 2. (a) One inference, colored by the engine that runs each step. (b) Where
the time goes. The split of the fully connected layers is approximate.*

| Engine | Job | Share of NPU time |
|---|---|---|
| **GEMM** | Fully connected layers and the matrix products in attention | 83% for fully connected layers |
| **LayerNorm** | LayerNorm together with the residual add, and row copies | 8.5% for LayerNorm |
| **Row** | Softmax | Part of attention, 8.0% in total |

Before any of this runs, an offline tool rewrites the model. It fuses and removes
operations, from 358 down to 65, without changing any result.

### Inside the GEMM engine

![The 25 by 8 DSP array, and how one DSP computes two output channels](docs/images/gemm.drawio.svg)

*Figure 3. (a) The array. (b) One processing element (PE). (c) How two sums share
one accumulator.*

Each of the 25 rows works on one token, so 125 tokens take five passes. Weights
move down the array one row per cycle.

One DSP normally does one multiplication. Here it multiplies two weights by the
same input at once. The lower sum overflows into the upper one, so a small
counter records each overflow and the result is corrected at the end. That gives
400 multiply-accumulates per cycle from 200 DSPs.

The LayerNorm engine is explained in [my contribution](docs/MY_CONTRIBUTION.md#1-streaming-layernorm-engine),
and all engines in the [NPU design](docs/NPU_DESIGN.md).

## How it got fast

Two limits shaped the design: every DSP is in use, and DDR delivers at most
4 bytes per cycle. Progress came from getting more out of each DSP, moving less
data, and skipping work that cannot change the result.

![Latency of five inferences after every accepted design round, from 3,611 to 272 ms](docs/images/latency.drawio.svg)

*Figure 4. Latency on the board after each accepted round. Green: my rounds.*

| Version | 5 inferences | What made the difference |
|---|---|---|
| First NPU | 3,611 ms | Matrix, element-wise and softmax engines |
| Round 29 | 674 ms | Two channels per DSP, hardware coherence, fused operations |
| Round 49 | 499 ms | LayerNorm steps merged, results kept on chip |
| Round 63 | 437 ms | 95 to 105 MHz, CPU and NPU work at the same time |
| Round 66 | **272 ms** | New LayerNorm engine, skipped work |

The [optimization story](docs/OPTIMIZATION.md) covers the decisions, the
debugging and the ideas that failed.

## Verification

- **Hardware:** 271 test cases in two simulators, with random memory stalls
- **Model:** original and rewritten model compared byte for byte on random inputs
- **Board:** golden tests, repeated runs and a CPU stress test
- **Timing:** accepted only from a fresh clone

## Limitations

- Part of the speed is specific to this model. Its quantization makes attention
  uniform in 6 of 8 layers, and the software uses that. A model without this
  property would run slower.
- Latency depends on the input: 5.35 to 6.21 M cycles over the five samples. The
  order of neurons and heads was tuned on those samples. This affects speed,
  never results.
- The buffers are sized for this model: up to 125 tokens and 2048 feed-forward
  neurons.

## Build and run

Requires Vivado 2024.1, a RISC-V toolchain and an Arty A7-100T.

```sh
cd Platform
make prog    # build the bitstream and program the board
make run     # build and upload the software, then press "t"
```

[Section 9 of the design document](docs/NPU_DESIGN.md#9-build-and-test) covers
the setup, tests that need no board, and troubleshooting.

## Documentation

| Document | Read it for |
|---|---|
| [My contribution](docs/MY_CONTRIBUTION.md) | What I built, and how I know it works |
| [Optimization story](docs/OPTIMIZATION.md) | Decisions, debugging and failed ideas |
| [NPU design](docs/NPU_DESIGN.md) | How the hardware and software work |
| [CPU changes](docs/CPU_CHANGES.md) | What changed in the processor to reach 105 MHz |
| [Model rewrite](tools/model_rewrite/README.md) | The 14 graph passes |
| [Experiment log](docs/NOTES.md) | Raw notes of all 67 rounds |

The diagrams in [`docs/images/`](docs/images/) can be opened and edited in
[draw.io](https://app.diagrams.net).

## Team

| | Main work |
|---|---|
| **Sean** | LayerNorm engine, skipped work, on-chip data path ([details](docs/MY_CONTRIBUTION.md)) |
| **oscar920101** | First NPU, two-channel DSP scheme, hardware coherence, model rewrite tool, clock to 100 MHz |
| **Paul0413** | Clock to 105 MHz, CPU and NPU working in parallel |

The SoC and CPU are based on the course template. `tflite-micro/` is
third-party code from the TensorFlow project.
