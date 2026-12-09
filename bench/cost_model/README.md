# leanVM cost calculator

The cost calculator takes the size of one execution and gives, for its leanVM proof, the operation count of each step of the prover, an estimate of the CPU time of each step, and the headroom before each cliff. A cliff is a power of two: a size that passes it adds one to a logarithm of the proof's shape, which doubles a part of the prover's work.

```
input → shape → operation count of each step → time of each step
```

- The input is the size of one execution: the rows of each of the six tables, the memory cells used, the bytecode instructions and `log_inv_rate`.
- The shape is what the protocol derives from the input: the height of each table, the stack size, the lanes, the depth of the bus's three grand-product trees, the WHIR levels and their queries. `shape.py` follows `layout.rs`, `multilinear.rs`, `bus.rs` and `whir.rs` in `crates/verifier/src/`.
- An operation count is a size that the stable prover processes in one step, such as the butterflies of an encoding or the leaves of the bus. The shape and the operation counts are exact integers and do not depend on the machine. Two kinds of value are expected values: the grinds and the bytes of the Merkle openings.
- A time is an operation count divided by a calibration constant. `calib/` holds one file of constants per device and prover.

`model.json` holds the protocol constants and the shape of the six tables, read from `crates/verifier/src/` at the leanVM commit in its `commit` field. Its `verified_commits` field lists the commits that the formulas were checked at.

The calculator needs Python 3 and no package. Run the commands of this document from the repository root.

## Files

The files are in `bench/cost_model/`.

| File | Role |
| --- | --- |
| `model.json` | The static tables: the protocol constants, the shape of the six tables, the WHIR query table. |
| `shape.py` | The shape layer: from the input to the shape and the headroom before each cliff. |
| `cost.py` | The formula layer: from the shape to the operation count and the time of each step. It also answers what-if questions. |
| `extract.py` | From a benchmark log to a `run.json`: the span tree, the probe events and the report lines. It checks the anchors of the run. |
| `verify.py` | Checks the formulas against the probes, integer for integer. |
| `calib.py` | From timed runs to the calibration constants, with their spread, coverage and portability. |
| `circuit.py` | The same three layers for a leanCircuit proof: its shape from the circuit's structure, the operation counts, the checks against the probes. |
| `probe/count.patch` | The counting probe: a patch to leanVM that prints the sizes that the steps of the stable prover process. |
| `tools/run_matrix.sh` | Runs the run matrix: every configuration, on both provers, several times. |
| `tools/calibrate.sh` | Calibrates a device in one command. |
| `tools/coverage_tables.py` | Prints the constants, the coverage and the portability of a device as Markdown tables. |
| `tools/timeline.py` | Draws the span tree of one run as a swimlane timeline (SVG). |
| `calib/` | The calibration files. |

## Price a proof

Give the size of the execution on the command line:

```
python3 bench/cost_model/cost.py --rows XOR=161293,MUL=106715,SET=188899,DEREF=111712,JUMP=36301,KECCAK=140664 \
    --memory-used 1227073 --code-len 354468 --log-inv-rate 2 --calib bench/cost_model/calib/m3pro-stable.json
```

These are the sizes of `leanvm-bench --log-inv-rate 2 aggregate --xmss 1400` at leanVM commit `b813e6792f`. `--memory-used` is the memory cells used, and `--code-len` is the bytecode instructions. Both act only through their rounding up to a power of two.

To price a run of the benchmark, pass its `run.json` (see "Get a log with the counting probe"):

```
python3 bench/cost_model/cost.py --run .build/run.json --calib bench/cost_model/calib/m3pro-stable.json
```

The report has three sections:

1. **Shape**: the rows and the height of each table, the stack size, the depth of the bus's three trees, the folds and the queries of each WHIR level, the scalars in the proof and the expected proof size.
2. **Operation count of each step**: one row per step, with its operation count, its unit, its predicted time, its share of the total and its formula. The section ends with a subtotal per stage and the predicted total. Without `--calib`, the rows have no times.
3. **Headroom before each cliff**: how much the rows of each table, the memory cells, the bytecode instructions, the stacked words and the bus leaves can grow before the next power of two, and what doubles there. The percentage is of the current value.

The calibration file decides which rows section 2 lists. The bus leaves and the bus GKR have two rows each. The stable prover skips identity leaves, so its rows count the non-identity leaves. On ARM the experimental prover does not skip them (`SKIP_IDENTITY` in `crates/experimental_prover/lean_vm_core/src/gkr.rs`), so its rows count every leaf. With `--calib`, the report lists the pair that the file's prover uses. Without it, the report lists both pairs: they count the same step in two ways, so do not add them.

`counts` in `cost.py` holds the formula of each row. `GROUPS` in `calib.py` says which `tracing` spans measure each row.

## Ask a what-if question

With `--set` or `--scale-rows`, the report compares the baseline with the changed run and marks each cliff that the change crosses.

`--scale-rows` multiplies the rows of all six tables by one factor:

```
python3 bench/cost_model/cost.py --run .build/run.json --calib bench/cost_model/calib/m3pro-stable.json --scale-rows 0.9
```

`--set KEY=VALUE` changes one value, and can be repeated. The value is the new absolute value and must be an integer. To scale one table, compute its new row count first:

```
python3 bench/cost_model/cost.py --run .build/run.json --calib bench/cost_model/calib/m3pro-stable.json --set rows.KECCAK=56268
```

The keys are of three kinds:

- `rows.<table>`, `memory_used`, `code_len` and `log_inv_rate` change the size of the execution.
- `params.<name>` changes a protocol constant of `model.json`.
- `table.<table>.<field>` changes the shape of a table of `model.json`.

For example, `--set params.keccak_depth=24 --set table.KECCAK.stacked=35` changes one protocol constant and one field of the KECCAK table.

Section 1 of the comparison marks each shape quantity that crosses a power of two. `log_qkeccak` follows the height of the KECCAK table and is marked with it.

## Price a circuit

`circuit.py` does for a leanCircuit proof what `cost.py` does for a VM proof. Its input is the circuit's structure, which the benchmark prints without proving anything:

```
cargo leanvm-bench --prover stable circuit --xmss 1400 --describe > .build/circuit.json
python3 bench/cost_model/circuit.py --circuit .build/circuit.json --log-inv-rate 2 \
    --calib bench/cost_model/calib/m3pro-4t-stable.json --calib bench/cost_model/calib/m3pro-4t-circuit.json
```

- The structure lists, per table, its rows, its height, its columns by kind, the terms of its structure columns, and the monomials of its constraints and of its flushes' coordinates. `circuit.py` derives the proof's shape from it: the stack, the bus's trees, each table's summand as the table sumcheck groups it, the claims of the stacked opening, the scalars in the proof.
- A circuit's proof runs the VM's protocol, so the rows from the commitment on are `cost.py`'s and take the VM's constants. The witness of a circuit has a step of its own, the structure columns, whose constant is in the device's `-circuit.json` file.
- With `--log`, `circuit.py` also checks the shape against the probes of a traced run, entry by entry, as `verify.py` does for a VM run, and sets each stage's predicted time beside its span.

The module's docstring lists how a circuit's layout differs from the VM's.

## Calibration files

| Files | Device | Threads |
| --- | --- | --- |
| `calib/m3pro-stable.json`, `calib/m3pro-experimental.json` | Apple M3 Pro | one thread per physical core |
| `calib/m3pro-1t-*.json` | Apple M3 Pro | 1 thread |
| `calib/m3pro-4t-*.json`, `calib/m3pro-8t-*.json` | Apple M3 Pro | 4 threads, 8 threads |
| `calib/epyc9355-4t-*.json`, `calib/epyc9355-8t-*.json` | AMD EPYC 9355 | 4 threads pinned to CPUs 0 to 3, 8 threads pinned to CPUs 0 to 7 |

The `provenance` field of a file records the machine, the thread count, the leanVM commit, the compiler and the runs that the constants come from. The two provers give the same proof bytes at different speeds, so each has its own file.

A calibration file also records how well its constants predict:

- `detail.<constant>.spread` is (max − min) / median of the constant over the runs of the reference workload.
- `coverage.ratio` is the sum of the rows' predicted times over the measured `Prove`, on the reference workload.
- `portability.<configuration>` gives, for each configuration of the run matrix, the measured and the predicted `Prove` and, in `by_constant`, measured / predicted for each constant.

`python3 bench/cost_model/tools/coverage_tables.py <device>` prints these values as tables.

## Get a log with the counting probe

`probe/count.patch` adds `[count]` events and a few spans to the stable prover, a `[count] stats` event to the benchmark, and one read-only method to the prover's transcript. It also adds `[count] circuit` and `[count] circuit_table` events to leanCircuit's prover.

1. Apply the patch and build the benchmark:

   ```
   git apply bench/cost_model/probe/count.patch
   cargo build --release -p leanvm-bench
   ```

2. Run `cargo test --release -p leanvm-bench --test identical_proofs`. The test compares the proof bytes of the two provers, and the probes are in the stable prover only, so it fails if a probe changes the stable prover's proof.

3. Run one benchmark with `--tracing` and `--repeat 1`, and keep its output:

   ```
   mkdir -p .build
   target/release/leanvm-bench --prover stable --tracing --repeat 1 --log-inv-rate 2 aggregate --xmss 1400 > .build/run.log 2>&1
   ```

4. Extract the log:

   ```
   python3 bench/cost_model/extract.py --log .build/run.log --out .build/run.json
   ```

   `extract.py` prints the anchors of the run and exits with a nonzero status if one fails. A failed anchor means that the log is incomplete, or that `model.json` does not match the code that wrote the log. `--tree` prints the span tree.

5. Remove the probe with `git apply -R bench/cost_model/probe/count.patch`.

To keep the checkout clean, apply the patch in another clone or worktree of leanVM. A log of the experimental prover holds only the `stats` event. `cost.py` and `calib.py` read such a log, and `verify.py` needs a log of the stable prover.

## Check the formulas against the probe

```
python3 bench/cost_model/verify.py --run .build/run.json --all
```

`verify.py` takes only the four inputs from the `stats` event of the run. It derives every other value with `shape.py` and `cost.py`, and compares each one with a probe of the same run. An `exact` entry passes when the two integers are equal. An `expected` entry (the bytes of the Merkle openings) passes within `EXPECT_TOLERANCE`. The exit status is nonzero if an entry fails or its probe is missing. Without `--all`, it lists only the group totals and the entries that fail.

## Calibrate on a machine

1. Apply the probe patch and build the benchmark, as in steps 1 and 2 of "Get a log with the counting probe".

2. Run the calibration. `<device>` is a short name that you choose, used in directory and file names:

   ```
   bench/cost_model/tools/calibrate.sh <device>
   ```

   The script runs the run matrix (`CONFIGS` in `tools/run_matrix.sh`, both provers, 5 runs each), extracts each log and checks its anchors, checks the counts of the stable runs with `verify.py`, writes `calib/<device>-stable.json` and `calib/<device>-experimental.json`, and prints the portability table. If it is interrupted, the same command resumes. Do not use the machine for other work while it runs.

3. Read two values in the report. The coverage of the reference workload is the share of the measured `Prove` that the rows explain. In the portability table, a ratio of 1.00 means that the constants predict that configuration exactly.

4. Remove the probe with `git apply -R bench/cost_model/probe/count.patch`.

The scripts write the logs and the `run.json` files to `bench/cost_model/.build/runs/<device>/`, which the repository's `.gitignore` ignores.

- **Thread count.** Set `THREADS` and use another device name, for example `THREADS=1 bench/cost_model/tools/calibrate.sh m3pro-1t`. On Linux, `PIN` gives the CPU list that `taskset -c` pins the benchmark to.
- **Constants only.** `bench/cost_model/tools/calibrate.sh <device> reference` runs only the reference workload. The grind constant then has one sample and can be far off.
- **Another tree.** By default the scripts run `target/release/leanvm-bench` of the repository that holds them. Set `LEANVM_MEASURE` to use another leanVM tree, or `BIN` to use another binary.
- **A remote machine.** `tools/run_matrix.sh` needs only bash. Copy `tools/` to the machine, run `tools/run_matrix.sh <device>` there with `LEANVM_MEASURE` set, copy `.build/runs/<device>/` back to `bench/cost_model/.build/runs/<device>/`, then run `bench/cost_model/tools/calibrate.sh <device> collected`.
- **x86.** The experimental prover skips the bus's identity leaves on x86_64. `calib.py` reads the architecture from `machine.json` and gives the two bus steps of the experimental prover the stable prover's rows.

## After a protocol change

`model.json` is pinned to one commit. When the protocol or the stable prover changes, check the model again in this order:

1. **Apply the patch again.** If `git apply` reports a conflict, move each probe to its new place. A probe must print the length that the code walks, not the result of a formula. Build, run `identical_proofs`, and save the new `git diff` as `probe/count.patch`.
2. **Update `model.json`.** Check `params` and `tables` against `layout.rs`, `whir.rs`, `bus.rs`, `keccak.rs` and `transcript.rs` in `crates/verifier/src/`. Copy `whir_queries` from `WHIR_QUERIES` in `whir.rs`. Set `commit`.
3. **Run `bench/cost_model/tools/calibrate.sh <device>`.** A failed anchor means that `model.json` and the code differ. If `verify.py` reports a difference, find which of two causes holds: a probe moved to the wrong place, or the protocol changed and a formula must change.

## What the calculator does not model

- **Only the CPU provers.** The operation counts follow the stable prover's algorithm. The experimental prover has its own constants.
- **Times are averages.** The shape, the operation counts and the cliffs are exact. A time is an operation count divided by a constant fitted on the reference workload (`aggregate --xmss 1400` at `log_inv_rate` 2). `portability` in a calibration file gives measured / predicted on the other configurations.
- **One `Prove` span.** The proving time of an aggregation also holds the spans `Replay children`, `Build witness` and `Batch deferred claims` outside `Prove`. No row covers them.
- **Work without a row.** The rows do not cover all of `Prove`. `coverage.ratio` gives the share that they cover on the reference workload. Work that does not scale with the proof is not modeled, so read `portability` for a configuration close in size to yours.
- **The cost of a VM step.** The constant `exec_steps` comes from leanXMSS aggregation, and the cost of a VM step depends on the guest. `by_constant.exec_steps` in `portability` gives measured / predicted on the other workloads.
- **Data-dependent work.** The formulas take only the shape. The level 0 projection reuses the work of a block equal to the block before it (`crates/stable_prover/pcs/src/stack_open/basis.rs`), so its time depends on the data.
- **Grinds.** The grind rows are expected values. The work of the grinds of one proof is random.
- **Memory pressure.** No row depends on the peak memory of the run.
- **Changes to the work per unit.** A what-if question gets a time only for a change that the formula layer can express. A change to the work per unit, such as a sumcheck of a higher degree, needs its own estimate.
- **Other machines.** The constants depend on the machine, the thread count and the build options. Calibrate on the machine that the question is about.
