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
