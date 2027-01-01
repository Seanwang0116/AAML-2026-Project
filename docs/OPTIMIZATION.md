# Optimization story

How five inferences went from 3.6 seconds to 272 ms, what the measurements
showed along the way, and what did not work. The full log of all 67 rounds is in
[`NOTES.md`](NOTES.md); the round numbers below refer to it.

## How we worked

Each change was one round:

1. Profile the current version on the board and pick the target from that.
2. Estimate the gain before building anything.
3. Check correctness in simulation, then latency on the board.
4. Rebuild from a fresh clone to check timing.
5. Record the result, including failures, and merge only if it helped.

Profiling again each time mattered, because the distribution changes after
every improvement.

## Timeline

| Round | 5 inferences | Clock | What changed | By |
|---|---|---|---|---|
| 1 | 3,611 ms | 65 MHz | First NPU: GEMM, element-wise and softmax engines | oscar920101 |
| 14 | 1,322 ms | 80 MHz | Hardware coherence, first model rewrite, uniform attention | oscar920101 |
| 23 | 950 ms | 100 MHz | Fused LayerNorm, CPU timing | oscar920101 |
| 25 | 666 ms | 100 MHz | Two output channels per DSP | oscar920101 |
| 29 | 674 ms | 95 MHz | Lower clock for more timing margin | oscar920101 |
| 38 | 570 ms | 95 MHz | LayerNorm steps merged in hardware | Sean |
| 45 | 521 ms | 95 MHz | Results kept on chip between layers | Sean |
| 49 | 499 ms | 95 MHz | LayerNorm bookkeeping in hardware, overlapped softmax and attention | Sean |
| 57 | 438 ms | 105 MHz | CPU timing, CPU and NPU overlap | Paul0413 |
| 63 | 437 ms | 105 MHz | Final version of that branch | Paul0413 |
| 64 | 285 ms | 105 MHz | Streaming LayerNorm engine, skipped work | Sean |
| 66 | **272 ms** | 105 MHz | Fewer and longer DDR writes | Sean |

For reference, the course's unaccelerated baseline takes about 4,049 s at
65 MHz.

## What limited each stage

### LayerNorm: merging steps, then starting over

After round 29 the fully connected layers were close to the limit of the DSPs.
LayerNorm and its residual ADD were the next block, 28% of the time.

TFLite splits LayerNorm into ten operations, and most passes read and wrote a
full 64 KB tensor. Rounds 30–47 removed these passes one at a time: the residual
ADD also produced the row sums, steps were chained so intermediate results
stayed on chip, and the search for repeated rows moved from the CPU into the
NPU. In instrumented runs, one LayerNorm went from about 210 K to 104 K cycles.

Then it stopped paying off. A board experiment explained why. Removing the input
read from the last step altogether saved only 4 K of 40 K cycles. The engine
issued two steps through one shared slot, which alone took 32 K cycles. The
general-purpose element-wise engine had become the limit.

Round 64 replaced it with an engine built for LayerNorm. Three stages work on
three rows at once, and compute falls to 16 K cycles. The hard part was DSPs:
all 240 were in use. The new engine needs only 20, because each step uses
cheaper arithmetic that is checked against TFLM for every possible input pair.
On the board one LayerNorm now takes about 29 K NPU cycles. The rest is DDR
traffic.

### Feed-forward layers: keep data on chip, then skip it

The second feed-forward layer took 401 K cycles, although its arithmetic needs
only 328 K. The difference was reading 256 KB that the previous layer had just
written.

Keeping it on chip needed one more block RAM for each of the 25 rows, and there
were not enough. Round 43 first resized buffers that the model never filled,
from 111.5 to 106 tiles. Round 45 then added the memory, and the layer fell to
337 K cycles, almost exactly the compute limit.

With the DSPs at their limit, the only way forward was less arithmetic. Most
inputs of this layer are zero after the activation function. Skipping columns
that are zero in all 25 rows of a pass brought the layer to 61 K cycles on
average.

### Doing less work

The largest step, 437 to 285 ms, came from asking which results were already
known:

- columns whose input contributes zero
- columns that equal a constant reference row
- attention heads whose softmax is provably constant

Each skip follows from an integer identity, so it holds for any input. The
details are in [`NPU_DESIGN.md`](NPU_DESIGN.md#skipping-columns).

### DDR: the simulation was too optimistic

After round 64, one type of layer took 367 K cycles on the board but 266 K in
simulation. A LayerNorm took 29.3 K against 19.9 K. Both had writes mixed into
their reads, and the simulation had no DDR model.

The first guess was conflicts between memory banks. Moving the buffers to other
banks (round 65) changed nothing, so that was wrong. The remaining explanation
was the cost of switching DDR between reading and writing. Round 66 stopped
writing results that only the NPU reads and made the other writes longer. That
layer then took 266 K cycles on the board too.

## Debugging stories

### Correct in simulation, wrong on the board

The first version of the new LayerNorm engine passed every RTL test and gave
wrong outputs on the FPGA.

- **Narrowing down.** Hashes of every node's output, on the board and in the
  host simulation, show where the two first differ.
- **Finding the cause.** The synthesized netlist of the engine was simulated
  next to the RTL in lock step. They disagreed on one table.
- **Cause.** That table was a true dual-port RAM with one port shared by reads
  and writes through an address multiplexer. Vivado 2024.1 dropped the
  multiplexer, so every write went to the read address.
- **Fix.** One write port and one separate read port.

Passing RTL simulation says nothing about what synthesis made of the code.

### The second run crashed

Programming the board and running once worked. Running again without
reprogramming crashed. The UART reset restarts the CPU, but the D-cache's valid
and dirty bits are in RAM without a reset. Lines of the previous program
survived and were written back over the newly uploaded one.

The cache now clears all 512 sets after reset (round 28, oscar920101). Every
later CPU change was tested with four runs on one programming.

### Same source, different timing

One commit had +0.182 ns of slack in the working directory and −0.428 ns from a
fresh clone. Earlier builds had regenerated some block design files, which
changed the placement. Since then, only fresh-clone builds count (round 25).

## What did not work

| Round | Idea | Result |
|---|---|---|
| 24 | Load a whole operand block before computing | No gain: the load no longer overlapped with the work |
| 26 | Longer write bursts for the old engine | No gain: the writer was not the limit at that time |
| 46 | Faster LayerNorm bookkeeping on the CPU | No change in ms. It showed the CPU was limited by instructions, which led to the hardware version |
| 51 | Compiler flags | Within the noise of about 1% |
| 54 | Let the CPU compute part of a layer | Slower: about 14 cycles per multiplication, because its cache misses waited behind NPU bursts |
| 61 | Load LayerNorm tables early | Saved 24 K cycles, and took as much read bandwidth from other layers |
| 65 | Move buffers to other DRAM banks | No gain |
| 67 | 110 MHz | Failed timing by 0.111 ns |

Long write bursts failed in round 26 and helped in round 66. The bottleneck had
moved in between.

## Why it stops at 105 MHz

At 110 MHz the design first missed timing by 0.476 ns. After more work on the
NPU, all NPU paths passed, but four endpoints in the CPU still failed, by up to
0.111 ns. Success would have saved about 12 ms of 272. Changes in the source
move the slack by about ±0.3 ns, and negative slack would have failed the whole
project, so the design stayed at 105 MHz.

## What is left

The NPU is busy for 99.6% of the time, and DSPs and block RAM are full.

| Remaining cost | At most |
|---|---|
| LayerNorm still alternates between DDR reads and writes | 3.7% |
| Attention scores are limited by two output values per cycle | 1.6% |

About 1.9 M of 5.3 M cycles are limited by reading at 4 bytes per cycle. A wider
memory port would help there, but the course rules did not allow one.
