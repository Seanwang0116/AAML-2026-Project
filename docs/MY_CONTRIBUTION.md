# My contribution

This was a three-person project. I am *Sean* in the commit history. This page
lists what I built, what it gained, and how I checked it. My teammates' work is
[at the end](#what-my-teammates-built).

| Period | 5 inferences | Main work |
|---|---|---|
| Rounds 30–49 | 674 → 499 ms (−26%) | Merged LayerNorm steps, kept data on chip |
| Rounds 64–66 | 437 → **272 ms** (−38%) | New LayerNorm engine, skipped work, fewer DDR writes |

![Latency after every accepted design round, with my rounds in green](images/latency.drawio.svg)

*Latency on the board after each accepted round. My rounds are green.*

One rule applied to everything: the output must stay bit-identical to TFLM for
any input, not only for the test samples.

1. [Streaming LayerNorm engine](#1-streaming-layernorm-engine)
2. [Skipping work without changing the result](#2-skipping-work-without-changing-the-result)
3. [Keeping data on chip](#3-keeping-data-on-chip)
4. [Model rewrite passes](#4-model-rewrite-passes)
5. [Timing and CPU work](#5-timing-and-cpu-work)
6. [Verification tools](#6-verification-tools)
7. [A bug that simulation could not show](#7-a-bug-that-simulation-could-not-show)

## 1. Streaming LayerNorm engine

**Problem.** TFLite splits one LayerNorm into ten operations. Together with the
residual add, they took 28% of the time, mostly for reading and writing
intermediate results in DDR.

**First attempt.** In rounds 30–47 I merged the steps one by one inside the
existing element-wise engine. One LayerNorm fell from about 210 K to 104 K
cycles, then stopped improving. An experiment on the board showed why: the
engine pushed two steps through one shared slot, and that alone took 32 K
cycles. More merging could not fix it.

**Solution.** I replaced it with an engine made for LayerNorm,
[`npu_ln.v`](../Platform/hw/srcs/npu_ln.v).

![Three pipeline stages, each working on a different row at the same time](images/ln-engine.drawio.svg)

*(a) The datapath. Orange units use DSPs. (b) While row 0 is in stage 3, later rows
are already in stages 1 and 2.*

- Three stages work on three rows at the same time, 4 elements per cycle.
- No intermediate result goes to DDR.
- It uses only 20 DSPs. All 240 on the chip were already taken, so each step
  needed cheaper arithmetic than TFLM's.
- To stay exact, [`ln_params.h`](../Platform/sw/project/ln_params.h) compares
  every step with TFLM for every input pair it can see, before the first
  inference. If one differs, the CPU runs the reference code instead.

**Result.** About 29 K cycles per LayerNorm on the board, DDR traffic included.

## 2. Skipping work without changing the result

With every DSP busy, the only way left was to compute less. Three kinds of work
can be skipped, each because of an integer identity.

**Zero columns in the feed-forward layer**
([`npu_sparse.v`](../Platform/hw/srcs/npu_sparse.v)). After the activation
function, most inputs of the second feed-forward layer (FFN 2) are zero. While
FFN 1 writes its output, the hardware marks which columns matter. FFN 2 then
computes only those, and loads only the weights they need.

![FFN 1 output columns are marked with one bit each, and FFN 2 computes only the marked ones](images/ffn-skip.drawio.svg)

*(a) Only marked columns of X and the matching rows of W take part; the pattern is
an example. (b) Measured cycles, average per call.*

**Columns equal to a constant row.** In the last layers, many LayerNorm outputs
hold the same value in every token. Their contribution is computed ahead of time
and added to the bias, so the array can skip them.

**Uniform attention heads.** In two of the eight layers, a head's softmax may be
constant, depending on the input. The NPU reports the smallest and largest score
of each head. If both lead to the same softmax input, the head needs neither
softmax nor the matrix product that follows.

**Result.** FFN 2 went from 337 K to 61 K cycles on average. Together with the
new LayerNorm engine, this took latency from 437 to 285 ms.

The speed depends on the model and the input. I ordered neurons and heads using
the five public samples, which changes how much is skipped but never the output.

## 3. Keeping data on chip

DDR delivers only 4 bytes per cycle, so I removed transfers wherever the next
operation could take its input directly.

| Change | Effect |
|---|---|
| Consecutive operations with the same input read it once | 570 → 557 ms, with other changes in round 39 |
| LayerNorm writes its result into the next layer's input bank | 557 → 545 ms |
| FFN 1 writes its result into FFN 2's input bank | 545 → 521 ms |
| Results that only the NPU reads are not written to DDR; other writes use longer bursts | 285 → 272 ms |

The third change needed 25 more block RAMs, and there were not enough. I first
shrank buffers that this model never fills, which freed 5.5.

The last one started from a mismatch. One layer took 367 K cycles on the board
but 266 K in simulation. My first guess, conflicts between DRAM banks, was wrong:
moving the buffers changed nothing. The likely cause was DDR switching between
reads and writes. With fewer and longer writes, the layer took 266 K cycles on
the board too.

I also overlapped work in the existing softmax and GEMM engines, which brought
507 to 499 ms (rounds 48 and 49).

## 4. Model rewrite passes

oscar920101 wrote the [graph rewrite tool](../tools/model_rewrite/README.md) and
its first five passes. I added passes 6 to 14:

- merging the residual add into LayerNorm
- removing operations whose result is constant
- fusing softmax and, later, a whole attention block into one operation
- ordering layers, neurons and heads so the hardware can reuse or skip more

## 5. Timing and CPU work

| Change | Check |
|---|---|
| D-cache control logic rewritten so that the slow tag comparison enters last | 100 million random cycles side by side with the original |
| Smaller divider, saving about 4 K LUTs and flip-flops around the NPU | 2 million operand pairs against the RISC-V definition |
| Sign bit of loads moved to the last logic level | 20 million random inputs against the old logic |
| Registers with high fan-out in the GEMM array duplicated | Same cycle behavior; slack rose from +0.151 to +0.335 ns in round 40 |

The full list of processor changes, including those by my teammates, is in
[`CPU_CHANGES.md`](CPU_CHANGES.md).

## 6. Verification tools

- **Fast RTL simulation** ([`tools/hw_sim/vl`](../tools/hw_sim/vl/)): runs all
  hardware tests in Verilator in about a minute. The same tests take hours in
  Vivado's simulator.
- **D-cache comparison** ([`tools/hw_sim/dcache_eq`](../tools/hw_sim/dcache_eq/)):
  runs the old and the new cache in lock step on random input.
- **Node hashes** (`-DNODE_HASH`): print a hash of every operation's output, on
  the board and in the host simulation. The first difference shows where to look.
- **Step profiler** (`-DSTEP_PROFILE`): times the steps inside one operation.
  Most decisions above started from it.

## 7. A bug that simulation could not show

The new LayerNorm engine passed every RTL test, and every output on the FPGA was
wrong.

1. Node hashes showed which operation differed first.
2. I simulated the synthesized netlist next to the RTL. One table behaved
   differently.
3. That table shared a RAM port between reads and writes through an address
   multiplexer. Vivado had dropped the multiplexer, so every write went to the
   read address.
4. Giving the table one write port and a separate read port fixed it.

RTL simulation checks the code I wrote, not what synthesis makes of it.

## What did not work

| Round | Idea | Result |
|---|---|---|
| 46 | Faster LayerNorm bookkeeping on the CPU | No change. The CPU was the limit, so I moved the step into hardware in round 47 |
| 65 | Buffers in other DRAM banks | No change. The bank conflict was not the cause |
| 67 | 110 MHz | Missed timing by 0.111 ns, so the design stayed at 105 MHz |

## What my teammates built

- **oscar920101**: the first NPU with its GEMM and softmax engines, the scheme
  that computes two channels per DSP, hardware cache coherence, the model rewrite
  tool, and the clock from 65 to 100 MHz.
- **Paul0413**: the clock to 105 MHz, and the CPU and NPU working in parallel.

My work builds on all of this. To see my commits:

```sh
git log --author=Sean --no-merges
```
