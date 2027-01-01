# CPU changes

The CPU comes from the course template. With the NPU on the same clock, its
slowest paths limited the whole system, so reaching 105 MHz from 65 MHz was
mostly CPU work. This page lists what differs from the template, by module.

Instruction behavior is unchanged everywhere. Some changes cost cycles, which
is stated. The bus interfaces, the memory map, the timing constraints, the
performance counters and `build_SoC.tcl` were not modified.

Most of this work is by oscar920101 (up to 100 MHz) and Paul0413 (105 MHz).
Items marked **(S)** are mine; see [my contribution](MY_CONTRIBUTION.md).

All files are in
[`Platform/hw/srcs/sources_1/imports/`](../Platform/hw/srcs/sources_1/imports/).

## The recurring problem

Most critical paths had the same shape: a late result, such as a branch
comparison or a cache tag match, controlled hundreds of registers in the same
cycle. Three techniques solved most of them:

- **Register the decision** and act on it one cycle later, cancelling what
  should not have happened.
- **Let the late signal enter last**, so it passes through one level of logic.
- **Do not clear data** that an invalid instruction never uses. Clear only its
  control bits.

## Functional additions

| Change | Files | Why |
|---|---|---|
| The NPU can invalidate D-cache lines over three non-AXI wires | `dcache_pro.v`, `Backend_top.v`, `MEM.v`, `CPU.v` | Hardware coherence. Accepted while the CPU runs; a new memory access waits for at most two cycles |
| The D-cache clears all valid and dirty bits after reset (512 cycles) | `dcache_pro.v` | After a UART reset, lines of the previous program could be written over the new one |

## Branches and frontend

| Change | Files | Cost |
|---|---|---|
| A mispredicted branch, `fence.i` and branch-predictor training reach the frontend from registers, one cycle later. Wrong-path instructions are dropped in the following cycle | `Backend_top.v`, `PipelineCtrl.v`, `Exec.v` | 1 cycle per misprediction, about 0.5% in total |
| The redirect address is stored in parts and selected in the next cycle | `Exec.v`, `Backend_top.v` | – |
| Branch targets have their own adder instead of using the ALU | `Exec.v` | – |
| The return-address stack moves when an instruction is admitted, and undoes moves of wrong-path instructions | `RAS.v` | – |
| The instruction queue no longer depends on the redirect or on a simultaneous pop | `lB_queue.v`, `PipelineCtrl.v` | – |
| I-cache tag and valid bits are read through a register, like the data | `icache_plus.v`, `way_32Bx256.v` | – |

## Execute stage

| Change | Files | Cost |
|---|---|---|
| The register file is written on the rising edge, with a bypass. The template wrote on the falling edge, which left half a cycle for the next logic | `Register.v` | – |
| Forwarding selects are computed one cycle early and registered | `ForwardUnit.v`, `Exec.v`, `EX_MEM_Reg.v`, `Writeback.v` | – |
| Each ALU operand comes from one 4:1 multiplexer | `Exec.v`, `Backend_top.v` | – |
| Subtraction uses the adder's carry input; shifts take their amount directly | `ALU.v` | – |
| Bubbles clear only control bits | `Exec.v` | – |
| The multiplier registers its operands | `DSP_Multiplier.v` | 1 cycle per multiplication |
| **(S)** A one-bit-per-cycle divider replaces the SRT divider and saves about 4 K LUTs and flip-flops around the NPU | `IterDivider.v`, `MUL_DIV_top.v` | 36 cycles per division instead of 22 |

The model's inner loops contain no divisions. The SRT divider files remain in
the repository but are not instantiated.

## Load and store path

| Change | Files | Cost |
|---|---|---|
| A second memory instruction waits until the first has finished, even on a known hit | `PipelineCtrl.v`, `Backend_top.v`, `MEM.v` | About 0.5% in total |
| The cache index is selected by registers prepared in the previous cycle | `dcache_pro.v`, `MEM.v` | – |
| Store data, and the valid, dirty and replacement bits, are written one cycle late, with a bypass for a following read | `dcache_pro.v`, `data_block32B.v`, `DistributedRAM.v`, `lru_1b.v`, `way_32Bx512.v` | – |
| The data RAM bypass registers the address match and the write enable separately | `SDPBRAMD.v` | – |
| Load data is selected from both ways by one multiplexer, and the result uses early decoded byte selects | `way_32Bx512.v`, `MEM.v` | – |
| **(S)** The cache state machine is rewritten so tag matches enter last, with a comparator for each half of the tag RAM | `dcache_pro.v`, `tag_block18b.v`, `way_32Bx512.v` | – |
| **(S)** The sign bit of a byte or half-word load enters in the last level of logic | `MEM.v` | – |
| The load queue uses 8-bit pointers and registered full and empty flags | `lsu_queue.v` | – |

## Reset

The CPU and the NPU each have a local reset with limited fan-out, instead of one
board reset driving thousands of registers (`CPU.v`, `NPU.v`).

## How the changes were checked

The course tests alone would not catch a rare CPU bug, because BERT uses only
part of the instruction set.

| Change | Check |
|---|---|
| D-cache rewrite | Old and new cache in lock step for 100 million random cycles: same outputs in every cycle (`tools/hw_sim/dcache_eq`) |
| Divider | 2,002,048 random and edge-case operand pairs against the RISC-V definition |
| Load sign bit | 20 million random inputs against the old logic |
| Whole CPU | Stress test on the board against a host build: arithmetic, mixed-width memory access with evictions, recursion and indirect calls (`tools/board/cpu_stress`) |
| Reset and caches | Four consecutive runs on one programming (`tools/board/rerun_test.sh`) |
