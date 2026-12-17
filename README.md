# ERQS

A C++23 library for quantum states represented as sums and products.

## Requirements

- CMake 3.31 or newer
- A C++23 compiler
- OpenMP, LAPACK, and NLopt
- Network access on the first CMake configure to fetch cxxopts and, if not
  installed, GoogleTest

## Configure and build

From the repository root, configure and build the default targets:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The default build includes the `erqs` library and the `main`, `benchmark`,
`opt`, and `tests` executables. The randomtest and benchmark programs
are excluded by default. To include them, enable `ERQS_BUILD_RANDOMTESTS`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DERQS_BUILD_RANDOMTESTS=ON
cmake --build build
```

## Run the programs

### Demo

```sh
./build/main
```

### Benchmark

The benchmark accepts maximum tree depth, terms per sum, factors per product,
number of qubits, and a Hamiltonian term count:

```sh
./build/benchmark 5 5 5 10 5
```

It prints JSON containing state size, timing, memory, and inner-product results.
The Hamiltonian term count is currently reported in the output; the benchmark
currently constructs its Hamiltonian with five terms.

### Optimizer

Use `--help` to see the options:

```sh
./build/opt --help
```

The Hamiltonian, update count, lambda, and starting and ending temperatures are
required. The output CSV defaults to `out.csv`, and the save interval defaults
to 100 updates. For example:

```sh
./build/opt \
  --hamiltonian python/instances/cluster_chain_n4_e-4.0000.txt \
  --updates 1000 \
  --lambda 0.1 \
  --start-temperature 10 \
  --end-temperature 0.01 \
  --output out.csv \
  --save-every 100
```

Short aliases are available: `-H`, `-U`, `-L`, `-S`, `-E`, and `-O` for the
Hamiltonian, updates, lambda, start temperature, end temperature, and output
options respectively.

Pass `--seed 123` to replay a run. If omitted, a seed is generated and printed.
The same seed, Hamiltonian, options, executable, and numerical environment
reproduce the trajectory; timings are expected to differ. This is replay from
initialization, not checkpoint/resume support. Temperature endpoints must be
finite and positive, lambda must be finite, and `--save-every` must be positive.
Zero updates writes an empty trajectory with a header and reports the initial
optimized state; one update uses the starting temperature.

The CSV retains its original six columns and one row per attempted update.
`energy`, `memory` (distinct DAG nodes), `free_energy` (the objective
`energy + lambda * memory`), and `max_depth` describe the current state after
acceptance or rejection. `update_time_ms` still measures coefficient optimization
in integer milliseconds. Additional columns record:

- `temperature`, `move` (`add`, `unify`, `remove`), and `status` (`accepted`,
  `metropolis_rejected`, `invalid_norm`, `invalid_cost`, or `numerical_rejected`).
- `proposal_unchanged`: exact equality of ordered structure, coefficients, and
  DAG sharing immediately after mutation, before simplification/minimization.
  An unchanged proposal still undergoes coefficient optimization and acceptance.
  The removal mutation includes the selected pruning and random removal;
  absolute mode also performs its legacy root normalization first.
- `proposed_energy`, `proposed_memory`, `proposed_cost`, and their `delta_*`
  values relative to the current state before the attempt.
- `acceptance_probability` and `acceptance_draw`. A draw is recorded only for
  uphill candidates. Unavailable proposal/acceptance fields are empty.
- `best_cost`, `attempt_time_ms` (the complete update, including diagnostics),
  and `elapsed_time_ms` (since initialization began, including output work).
- Coefficient local-update/normalization counts, zero-environment counts, and
  numerical-failure stage, message, sweep/node indices and reproducer prefix.
- `pruning_time_ms`: removal cleanup time, including root normalization in the
  absolute mode, and excluding random removal and coefficient optimization.

Coefficient optimization internally normalizes at entry and after every local
update, then normalizes the root at exit. Explicitly classified numerical
failures reject the candidate without an acceptance draw. The current/best
states remain intact, and the executables save `<output>.failure_N.input.state`,
`.candidate.state` and `.json` with RNG state and failure context. Configuration,
programming and I/O errors remain fatal; initialization failures also remain
fatal. Removal now uses `PruneRelative` by default. `--pruning-mode absolute`
retains the previous absolute cleanup for comparisons; both modes use the same
coefficient normalization. `--prune-threshold` defaults to `1e-10` and must be
finite and nonnegative. A zero/unusable relative-pruned proposal is rejected
before drawing a random term to remove. Add/unify and move probabilities are
unchanged. See [relative pruning](docs/relative_pruning.md) for local-threshold
semantics and numerical limitations.

The `<output>.meta.json` sidecar records the actual 32-bit seed, options,
initialization/mutation constants, coefficient-normalization/pruning policies,
initial optimized metrics, and loaded
Hamiltonian terms and masks. Floating-point values use round-trip precision.
Keep this file with the CSV when comparing runs. The final console output
distinguishes the current state from the best objective state.

`opt` also accepts `--initial-state FILE` and can capture reusable DAG snapshots
with `--state-output PREFIX --snapshot-every N`. The new `opt_diagnostics` target
provides fixed-temperature recovery trajectories and repeated proposals from a
fixed state. Its standard-library-only process runner is
`python/structure_sweep.py`. See [Structural diagnostics](docs/structure_diagnostics.md)
for the CLI, controlled examples, output schema, and analysis workflow.

### Randomized checks and experiments

First configure with `-DERQS_BUILD_RANDOMTESTS=ON` and build. These programs
take positional arguments:

| Target | Arguments |
| --- | --- |
| `randomtest_inner` | `MAX_DEPTH TERMS_PER_SUM FACTORS_PER_PRODUCT` |
| `randomtest_simplify` | `MAX_DEPTH TERMS_PER_SUM FACTORS_PER_PRODUCT` |
| `randomtest_io` | `MAX_DEPTH TERMS_PER_SUM FACTORS_PER_PRODUCT` |
| `randomtest_expectation` | `MAX_DEPTH TERMS_PER_SUM FACTORS_PER_PRODUCT H_TERMS` |
| `randomtest_policy` | `MAX_DEPTH TERMS_PER_SUM FACTORS_PER_PRODUCT H_TERMS` |
| `randomtest_dense_skew` | `MAX_DEPTH TERMS_PER_SUM FACTORS_PER_PRODUCT H_TERMS` |

For example:

```sh
./build/randomtest_inner 2 2 2
./build/randomtest_simplify 2 2 2
./build/randomtest_io 2 2 2
./build/randomtest_expectation 2 2 2 4
./build/randomtest_policy 2 2 2 4
./build/randomtest_dense_skew 2 2 2 4
```

These are randomized experiments; their results can vary between runs.

## Tests

Build the `tests` target (included in the default build), then run the suite
with CTest:

```sh
cmake --build build --target tests
ctest --test-dir build --output-on-failure
```

The default build also includes `opt_tests`, which compiles the optimizer's
deterministic tests from `opt.cpp`. Run only those cases with
`ctest --test-dir build -R '^Optimizer\.' --output-on-failure`.

## Python sweep

`python/temp_sweep.py` runs the parameter sweep. It requires Python packages
`pandas`, `simple-slurm`, and `python-dotenv`. From the `python` directory,
run it with one or more Hamiltonian files:

```sh
python3 temp_sweep.py --h-files instances/cluster_chain_n4_e-4.0000.txt
```

Use `--help` for options, including worker count, manifest name, resume or
restart behavior, and Slurm submission. The script writes its manifest and
trial outputs under `SCRATCH_DIR` when that environment variable is set, or in
the current directory otherwise.
