# NPU design

How the accelerator works today: hardware, software, and the rules that keep
them consistent. How it got here is in [`OPTIMIZATION.md`](OPTIMIZATION.md).

1. [System overview](#1-system-overview)
2. [GEMM engine](#2-gemm-engine)
3. [LayerNorm engine](#3-layernorm-engine)
4. [Row engine](#4-row-engine)
5. [Memory system](#5-memory-system)
6. [Software](#6-software)
7. [Cache coherence](#7-cache-coherence)
8. [Performance and resources](#8-performance-and-resources)
9. [Build and test](#9-build-and-test)

## 1. System overview

The workload is an int8 BERT-Medium: 8 encoder layers, hidden size 512, 8
heads, feed-forward size 2048, 125 input tokens, 2 output scores. It runs on a
RISC-V SoC on an Arty A7-100T at 105 MHz, under TensorFlow Lite Micro (TFLM).

```mermaid
flowchart LR
  subgraph CPU["RISC-V CPU (rv32im)"]
    PIPE["Pipeline"] --- DC["D-cache, 32 KB"]
  end
  subgraph NPU["NPU"]
    CTRL["32 registers<br/>command decode"] --> E["GEMM, LayerNorm, Row<br/>(one runs at a time)"]
    RD["AXI reader"] --> E
    E --> WR["AXI writer"]
  end
  PIPE -- "CUSTOM-0" --> CTRL
  WR -- "invalidate line" --> DC
  DDR[("DDR3")] --> RD
  WR --> DDR
  DC --- DDR
```

The CPU configures the NPU with custom instructions. The NPU then reads its
inputs from DDR and writes its results back by itself.

| `funct3` | Command | Effect |
|---|---|---|
| 0 | REGW | Write two registers |
| 1 | START | Launch engine 1 (GEMM), 2 (LayerNorm) or 3 (row), return at once |
| 2 | WAIT | Block until the engine is done, return its cycle count |
| 3 | STATUS | Busy bit, and the smallest and largest output of the last GEMM |

[`npu.h`](../Platform/sw/project/npu.h) defines the registers and the exact
arithmetic of every operation. The RTL, the C model and the test generator all
follow it.

**Exactness is the main constraint.** Every engine reproduces TFLM's integer
arithmetic, including each intermediate rounding. An optimization is allowed
only if the output is the same for any input, not just for the test inputs.

| File in [`Platform/hw/srcs/`](../Platform/hw/srcs/) | Role |
|---|---|
| `NPU.v` | Registers, command decode, engine selection |
| `npu_gemm.v`, `npu_ram.v` | GEMM engine, block RAM and DSP wrappers |
| `npu_sparse.v` | Finds the input columns the GEMM can skip |
| `npu_ln.v` | LayerNorm engine |
| `npu_rowop.v` | Softmax and row sums |
| `npu_requant.v` | TFLM's int32 to int8 requantization, 9 pipeline stages |
| `npu_axi_rd.v`, `npu_axi_wr.v` | AXI reader and writer |

## 2. GEMM engine

`Y = clamp(requant(sum_k (X + x_off)(W + w_off) + bias) + zp)`

The array has 25 rows of 8 DSPs. Each row holds one token's input in its own
bank, and weights flow down the rows one register at a time. One *pass* covers
25 tokens, so 125 tokens take five passes. Limits: M ≤ 125, 25 ≤ K ≤ 2048,
N ≤ 2048.

### Two output channels per DSP

All fully connected weights have zero point 0, so one DSP can compute two
channels at once. Its pre-adder forms `hi * 2^16 + lo` from two weights, and
the accumulator holds `HI * 2^16 + LO`.

The low sum overflows its 16 bits and disturbs the high one, so the overflow
has to be counted:

- One product satisfies `|lo * x| <= 128 * 255 < 2^15`.
- So when the low field wraps, bit 15 flips against the sign of the product.
  Without a wrap it cannot flip that way.
- A 12-bit counter `c` per DSP counts these wraps. At the end,
  `LO = c * 2^16 + p[15:0]` and `HI = p[43:16] - c`, exactly.

This gives 400 multiply-accumulates per cycle from 200 DSPs, for any int8
weights. Attention products have a nonzero weight offset and use one channel
per DSP.

The DSP is instantiated directly (`DSP48E1`). From behavioral code, synthesis
used a second DSP for the pre-adder and moved the remaining multipliers into
about 24 K LUTs.

### Input banks

Each of the 25 banks has two regions, so an engine can prepare the next input
while the current one is in use.

| Region | Words per bank | Written by |
|---|---|---|
| A | 2560 | Loads from DDR, FFN 1's output |
| B | 1024 | LayerNorm output, and GEMM output for the next LayerNorm |

Flags connect the operations:

| Flag | Meaning |
|---|---|
| `X_KEEP` | Do not read X: the banks already hold it |
| `X_REGB` | Take X from region B |
| `Y_XBANK`, `Y_XBANK_B` | Also write Y into region A or B, as the next input |
| `NO_Y` | Do not write Y to DDR: only the NPU reads it |

The driver sets `X_KEEP` only if address, stride and shape match and nothing
may have written that memory since. It sets `NO_Y` only if the graph shows that
the next node is the only reader and that node takes its input inside the NPU.

### Skipping columns

Three mechanisms leave out work that cannot change the result.

**`SPARSE` (second FFN layer).** The activation puts most FFN 1 outputs at the
zero point, and such an input contributes `0 * w`. While FFN 1 writes its
output, `npu_sparse.v` keeps one bit per column and pass: does any of the 25
rows differ from the zero point? FFN 2 then issues only the marked columns, and
loads only the weight columns that some pass needs. Small gaps are loaded too,
because that is cheaper than starting another DDR burst.

**`REF` (after a LayerNorm).** In the last layers, many columns hold the same
value in every token. For any constant row `ref`:

```
sum_k (x[k] + x_off) W[n,k] + bias[n]
  = sum_k (x[k] - ref[k]) W[n,k] + (bias[n] + sum_k (ref[k] + x_off) W[n,k])
```

The second part is constant and computed during model preparation. Columns where
`x` equals `ref` in a whole pass are then skipped. The identity holds for every
`ref`, so the choice affects speed only.

**`ACC_BIAS` and `BIAS_KEEP` (attention output).** Uniform heads, described in
[section 6](#attention), give the same partial sum in every row. It is computed
once, left in the bias memory and reused for all rows.

`Y_SUM` adds one more output row, the requantized column sum of Y. Uniform
attention needs exactly this row, so V does not have to be read back for it.

### Small attention products

For products without bias and with N ≤ 128 (`P_OUTER`), the weights are loaded
first and X arrives while the array computes. Results are collected in the
unused bias memory and written in row order, so they leave as full 32-byte
lines instead of short unaligned pieces.

## 3. LayerNorm engine

TFLite splits an int8 LayerNorm into ten operations. With the residual ADD in
front, the chain is:

```
x  = a + b                      rg = r * gamma
m  = mean(x)                    ms = m * rg
q  = (x - m)^2                  xs = x * rg
r  = 1 / sqrt(mean(q) + eps)    t  = beta - ms
                                y  = xs + t
```

Every step rounds to int8 with its own scale, and all of these roundings are
kept. `npu_ln.v` does the whole chain in one launch, 4 elements per cycle:

| Stage | Work on one row |
|---|---|
| 1 | `x` and its row sum, then a search for `m` |
| 2 | `q` and its row sum, then a search for `r` |
| 3 | `rg`, `ms`, `xs`, `t`, `y` |

The three stages work on three different rows at the same time, and no
intermediate result goes to DDR. A 125 × 512 input needs 16 K cycles of
compute.

### Cheap arithmetic, checked to be exact

A full TFLM requantizer in every step would need far more DSPs than are left.
Each step is, however, a function of at most two int8 values, so the engine
uses a cheaper form: small table sums for additions and one multiplication per
product.

[`ln_params.h`](../Platform/sw/project/ln_params.h) derives the constants during
preparation and then **compares every step with TFLM's arithmetic for every
input pair it can see**, 65,536 pairs for most steps. If one differs, the kernel
runs the reference code on the CPU. An engine result is therefore TFLM's result
for any input.

`m` and `r` come from a binary search in 255 thresholds on the row sum. Each is
a step function of that sum, so a threshold table describes it completely.

The engine also copies rows, which serves the embedding lookup.

## 4. Row engine

`npu_rowop.v` computes TFLM's int8 softmax, one row at a time:

1. Find the row maximum while the row loads.
2. Sum table entries of `exp(x - max)`, 4 per cycle.
3. Compute the reciprocal with gemmlowp's Newton-Raphson steps (about 45
   cycles).
4. Scale and write 2 outputs per cycle.

These steps overlap across rows: the next row's sum and reciprocal are computed
while the current row is written. A 125-column row takes about 72 cycles in
simulation.

An optional 256-byte table remaps every input byte first. It holds the
operations between attention scores and softmax, so those need no pass of their
own. A second mode writes plain row sums for MEAN.

## 5. Memory system

The NPU port is 32 bits wide, which the course rules fix, so reading is limited
to 4 bytes per cycle. Much of the design exists to avoid that limit.

**Reader.** Splits requests into bursts of up to 256 beats that never cross a
4 KB boundary, keeps several in flight and realigns unaligned data.

**Writer.** Merges 8-byte pieces into 32-byte lines, and consecutive lines into
bursts of up to 512 bytes. Switching DDR between reading and writing is
expensive, so fewer and longer writes also speed up the reads around them.
Before writing a line, the writer invalidates it in the CPU's D-cache
([section 7](#7-cache-coherence)).

## 6. Software

### Path of an operation

1. A TFLM kernel calls the driver, [`npu.cc`](../Platform/sw/project/npu.cc).
2. The driver writes back dirty cache lines the NPU will read, sets the
   registers and sends START.
3. For most launches the CPU does not wait. It prepares the next operation and
   waits only before it needs the NPU or its output again.

| Operation | Calls | Runs on |
|---|---|---|
| FULLY_CONNECTED | 36 | GEMM |
| `AAML_LAYER_NORM`, including the residual ADD | 17 | LayerNorm engine |
| `AAML_UNIFORM_ATTN` | 6 | GEMM (`Y_SUM`) and a row copy |
| `AAML_SELF_ATTN` | 2 | GEMM and row engine |
| GATHER | 1 | LayerNorm engine (copy) |
| STRIDED_SLICE, TANH, DEQUANTIZE | 1 each | CPU |

The course does not allow changes under `tflite-micro/`. Modified TFLM files
are in [`tflm_patches/`](../Platform/sw/tflm_patches/) and replace the originals
during the build.

### Model rewrite

An offline tool turns the original graph of 358 operations into 65. It removes
reshapes and transposes, fuses LayerNorm and attention, and reorders operations
that share an input. No quantization parameter changes. Weights are only
reordered, together with everything that reads them, so each output is the same
integer sum in another order. All 14 passes are described in
[`tools/model_rewrite/README.md`](../tools/model_rewrite/README.md).

The classifier reads only the first token, so everything after the last
layer's attention is computed for that row only.

### Attention

In this quantized model, attention is often uniform, and the software uses
that.

- **Six of eight layers are always uniform.** The scaling
  `MUL(scores, 0.125)` has such a coarse output scale that all 256 possible
  scores give the same value. Every softmax row is then the same, and the
  context is one column sum of V. The Q and K projections are not needed. The
  kernel checks this property again with TFLM's arithmetic in its Prepare step.
- **In the other two layers it depends on the input.** The NPU reports the
  smallest and largest score of each head. If every value between them maps to
  the same softmax input, that head is uniform and skips softmax and P·V. The
  test is exact for any input.

The attention mask has no effect in this model either. Its quantized value is
the same for 0 and 1, so padding tokens take part, and skipping them would
change the result.

### Work moved out of inference

All lookup tables and constants are built in TFLM's Prepare step, which runs
once: LayerNorm parameters, softmax tables, reference-row biases and the
reordered FFN 2 weights.

### Memory layout

- The tensor arena is 17,000,000 bytes (`Platform/sw/project.mk`), mainly for
  1 MB of reordered weights per FFN layer.
- [`linker.ld`](../Platform/sw/runtime/linker.ld) groups the code that runs for
  every node, because the I-cache is only 16 KB, and fixes the addresses of
  read-only data and the arena. Before this, an unrelated code change could
  move the total time by about 1%.

## 7. Cache coherence

The NPU accesses DDR directly, while the CPU may hold newer or older copies in
its D-cache.

**NPU writes: handled in hardware.** Before writing a 32-byte line, the NPU
sends its address to the D-cache over three extra non-AXI wires. The cache drops
the line and acknowledges. Invalidating *before* the write means an old dirty
copy can never be written back over the NPU's data. This also works while the
CPU is running: a new memory access waits for at most two cycles.

**NPU reads: handled in software.** The driver writes back the input range
first. It remembers ranges that are already clean and skips them.

Rules for a new kernel:

1. While an NPU operation is pending, do not touch any cache line it writes,
   including the other bytes of a partly written line. Call `npu_sync()` or
   `npu_sync_if_touches()` first.
2. After CPU writes to tensor memory in a kernel that also uses the NPU, set
   `g_npu_node_npu_only = false` or declare the range with
   `npu_note_cpu_write()`. Otherwise a later operation may read old data.
3. Output lines that the NPU only partly overwrites must be written back before
   the launch. The driver does this for its own operations.

## 8. Performance and resources

Measured on the board at 105 MHz.

| Sample | 0 | 1 | 2 | 3 | 4 | Total |
|---|---|---|---|---|---|---|
| M cycles | 5.58 | 5.35 | 5.64 | 5.84 | 6.21 | **28.6 (272 ms)** |

Samples differ because the skipped work depends on the input.

### Where the time goes

Profile of sample 1, 5.25 M cycles in the profiled build. The NPU is busy for
99.6% of them.

| Operation | NPU cycles | Share |
|---|---|---|
| FULLY_CONNECTED | 4.34 M | 83.0% |
| `AAML_LAYER_NORM` | 0.44 M | 8.5% |
| `AAML_SELF_ATTN` | 0.42 M | 8.0% |
| GATHER, `AAML_UNIFORM_ATTN` | 0.03 M | 0.6% |

The fully connected layers compared with their lower bound. The bound is the
larger of the compute time (400 MAC per cycle) and the time to read the weights
(4 bytes per cycle), without any skipping:

| M × K × N | Layer | Calls | Cycles per call | Bound |
|---|---|---|---|---|
| 125 × 512 × 2048 | FFN 1 | 5 | 332 K | 328 K |
| 125 × 512 × 2048 | FFN 1 with a reference row | 2 | 266 K | 328 K |
| 125 × 2048 × 512 | FFN 2, sparse | 7 | 61 K (34–112 K) | 328 K |
| 125 × 512 × 512 | Q, K, V | 12 | 69–85 K | 82 K |
| 1 × 512 × 512 | Uniform attention output, pooler | 7 | 67 K | 66 K |
| 1 × 512 × 2048 | Last layer, FFN 1 | 1 | 265 K | 264 K |
| 1 × 2048 × 512 | Last layer, FFN 2, sparse | 1 | 13 K | 263 K |

Layers without skipping run within a few percent of the bound. Entries below it
are the ones that skip columns.

### Resources

After routing, on an XC7A100T:

| | LUT | FF | BRAM tiles | DSP |
|---|---|---|---|---|
| Whole design | 51,658 (81.5%) | 54,108 | 133 / 135 | 240 / 240 |
| NPU | 27,210 | 26,390 | 114 | 236 |
| – GEMM | 18,086 | 18,520 | 106.5 | 208 |
| – LayerNorm | 4,361 | 4,291 | 6.5 | 20 |
| – Row engine | 3,363 | 1,918 | 1 | 8 |

Timing: WNS +0.136 ns, WHS +0.005 ns.

DSPs and block RAM are used up, so further speed needs a higher clock or less
work, not more parallel hardware.

## 9. Build and test

### Requirements

- Linux or WSL, Vivado **2024.1**, and `riscv64-unknown-elf-gcc` (10.1 was used)
- Arty A7-100T over USB. Under WSL, attach it with
  `usbipd attach --wsl --busid <id>`.

```sh
cd Platform
make prog    # bitstream and programming, about 13-25 minutes
make run     # build and upload the software, then press "t"
```

The clock is `PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`, in
steps of 5 MHz.

### Tests

Run from the repository root. The simulations need `make sw_build` (in
`Platform/`) once.

| Check | Command | Time |
|---|---|---|
| RTL, 271 cases, Verilator | `tools/hw_sim/vl/run.sh` | 1 min |
| RTL, same cases, xsim with and without random stalls | `tools/hw_sim/run_parallel.sh` | 3–4 h |
| Full inference with a C model of the NPU | `cd tools/host_sim && make && ./build/host_sim 5` | 10 s |
| Original against rewritten model on random inputs | `tools/host_sim/compare_models.sh 100` | 2 min |
| Bitstream only, for timing | `tools/hw_build_only.sh` | 13–25 min |
| Five samples on the board | `tools/board/run_eval.sh <name>` | 4 min |
| Four runs without reprogramming | `tools/board/rerun_test.sh` | 25 min |
| CPU stress test against a host build | `tools/board/cpu_stress/run.sh` | 5 min |

In addition, unmodified TFLM with the original model was compared with this
software stack, using the C model of the NPU, on 320 random and perturbed
inputs: no differences.

A new hardware feature needs a case in `tools/hw_sim/gen_tests.cc` and the same
change in the C model, `tools/host_sim/npu_model.cc`.

### Profiling

```sh
DEFS="-DOP_PROFILE -DMODEL_SAMPLE_LIMIT=2" UNTIL="npu_ln calls" \
  tools/board/run_eval.sh <name>
```

This prints cycles per operation. CPU and NPU overlap, so an operation's NPU
time can be charged to the next one: `cycles` minus `npu` is not the CPU time.
For single operations, add `-DNPU_TRACE` and use `tools/board/npu_trace.py`.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `make run` waits without a menu or `SYNC` | Board not attached to WSL, UART in use, or the reset was missed: close and run again |
| No permission for the UART | `sudo usermod -aG dialout $USER`, then log in again |
| Another Vivado build stops | `make prog` and `make run` kill all running Vivado processes |
| Compile errors after switching versions | Old patched files remain: `make sw_clean` |
| Wrong results | Check that the bitstream matches the source |
| Board and simulation differ | Build both with `-DNODE_HASH` and compare node by node |
