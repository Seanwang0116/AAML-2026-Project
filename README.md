# BERT-Medium on a small FPGA

An int8 neural network accelerator for a RISC-V system on an Arty A7-100T,
together with the TensorFlow Lite Micro kernels, driver and model compiler
passes that use it.

It runs BERT-Medium (8 layers, 125 tokens) in about **54 ms per inference** at
105 MHz, and its outputs are **bit-identical** to the reference software.

*Team project for AAML 2026 at NYCU. My own part is described
[below](#my-contribution).*

## At a glance

| | |
|---|---|
| Latency | 272 ms for 5 inferences. First accelerated version: 3,611 ms |
| Accuracy | No loss: the integer results are the same as TFLM's |
| NPU utilization | Busy for 99.6% of the inference |
| FPGA | 240 / 240 DSPs, 133 / 135 block RAMs, 51.7 K LUTs (81.5%) |
| Timing | 105 MHz with +0.136 ns slack, from a fresh clone |

The course's unaccelerated software baseline takes about 4,049 s, which makes
the full speedup about 14,900x. The steps between accelerated versions say more
about the engineering:

| Version | 5 inferences | What made the difference |
|---|---|---|
| First NPU | 3,611 ms | Matrix, element-wise and softmax engines |
| Round 29 | 674 ms | Two channels per DSP, hardware coherence, fused operations |
| Round 49 | 499 ms | LayerNorm steps merged, results kept on chip |
| Round 63 | 437 ms | 95 to 105 MHz, CPU and NPU work at the same time |
| Round 66 | **272 ms** | New LayerNorm engine, work skipped without changing results |

## How it works

```mermaid
flowchart LR
  CPU["RISC-V CPU<br/>TFLM + driver"] -- "custom instructions" --> NPU
  subgraph NPU["NPU"]
    GEMM["GEMM<br/>400 MAC / cycle"] <--> XB[("Input banks<br/>on chip")]
    LN["LayerNorm<br/>4 elements / cycle"] <--> XB
    SM["Softmax"]
  end
  NPU <-- "AXI, 32 bit" --> DDR[("DDR3")]
  NPU -- "invalidate lines" --> DC["CPU D-cache"]
```

Two limits shaped the design: every DSP is in use, and DDR delivers at most
4 bytes per cycle. Progress therefore came from three directions:

- **More from each DSP.** One DSP computes two output channels, and a counter
  corrects the overflow between them exactly.
- **Less memory traffic.** Engines pass results to each other on chip.
- **Less work.** Columns and attention heads that cannot affect the result are
  skipped.

## My contribution

I worked on rounds 30–49 (674 to 499 ms) and 64–66 (437 to 272 ms).

**A streaming LayerNorm engine** ([`npu_ln.v`](Platform/hw/srcs/npu_ln.v)). I
first merged LayerNorm's ten operations step by step in the existing engine,
until a measurement showed that the engine itself had become the limit. The
replacement processes three rows at once in a single pass and uses only 20 DSPs.
Its cheaper arithmetic is checked against TFLM for every possible input pair, so
it stays exact.

**Skipping work, exactly** ([`npu_sparse.v`](Platform/hw/srcs/npu_sparse.v)).
The hardware detects input columns that contribute nothing and skips them
together with their weights. The second feed-forward layer went from 337 K to
61 K cycles on average. Attention heads with a constant softmax are detected at
run time and reduced to one sum.

**Data kept on chip.** LayerNorm and feed-forward results go straight into the
next operation's input buffer. This needed block RAM that was not free, so I
first resized buffers the model never filled.

**Model rewriting and timing.** I added passes to the team's
[graph rewrite tool](tools/model_rewrite/), which reduces the model from 358 to
65 operations. I also rewrote the D-cache control logic for timing and checked
it against the original for 100 million random cycles.

**Teammates.** *oscar920101* built the first NPU, including the two-channel DSP
scheme, hardware coherence and the rewrite tool, and raised the clock to
100 MHz. *Paul0413* brought the system to 105 MHz and made the CPU and the NPU
work in parallel.

## One bug worth telling

The new LayerNorm engine passed every RTL test, and every output on the FPGA was
wrong. Simulating the synthesized netlist next to the RTL showed that one table
behaved differently. It shared a RAM port between reads and writes through a
multiplexer, and synthesis had dropped that multiplexer. Giving the table
separate read and write ports fixed it.

More of these, and the ideas that failed, are in the
[optimization story](docs/OPTIMIZATION.md).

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
| [Optimization story](docs/OPTIMIZATION.md) | Decisions, debugging and failed ideas |
| [NPU design](docs/NPU_DESIGN.md) | How the hardware and software work |
| [CPU changes](docs/CPU_CHANGES.md) | What changed in the processor to reach 105 MHz |
| [Model rewrite](tools/model_rewrite/README.md) | The 14 graph passes |
| [Experiment log](docs/NOTES.md) | Raw notes of all 67 rounds |

The SoC and CPU are based on the course template. `tflite-micro/` is
third-party code from the TensorFlow project.
