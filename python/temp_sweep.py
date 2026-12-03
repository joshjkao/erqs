import argparse
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import simple_slurm
from dotenv import load_dotenv


def run_command(cmd, env=None):
    return subprocess.run(cmd, env=env, check=False)


def update_instances_manifest(instances_file: Path, new_instances: list[dict]) -> pd.DataFrame:
    new_df = pd.DataFrame(new_instances)
    new_df["out_file"] = new_df["out_file"].astype(str)

    if instances_file.exists() and instances_file.stat().st_size > 0:
        existing_df = pd.read_csv(instances_file)
        existing_df = existing_df.loc[:, ~existing_df.columns.str.startswith("Unnamed:")]
        existing_df["out_file"] = existing_df["out_file"].astype(str)

        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=["out_file"], keep="last")
    else:
        combined_df = new_df

    sort_cols = [
        c for c in ["lambda", "start_temp", "end_temp", "n_updates", "trial"]
        if c in combined_df.columns
    ]
    if sort_cols:
        combined_df = combined_df.sort_values(by=sort_cols).reset_index(drop=True)

    tmp_file = instances_file.with_suffix(".csv.tmp")
    combined_df.to_csv(tmp_file, index=False)
    os.replace(tmp_file, instances_file)

    return combined_df


def main(h_file, n_proc, shuffle_order):
    load_dotenv()

    # Detect Slurm multi-node rank (defaults to 0 and 1 if run locally)
    node_rank = int(os.getenv("SLURM_PROCID", 0))
    total_nodes = int(os.getenv("SLURM_NTASKS", 1))

    # If n_proc <= 0, automatically use all cores allocated to this node
    if n_proc <= 0:
        n_proc = len(os.sched_getaffinity(0))

    scratch_dir = os.getenv("SCRATCH_DIR", ".")

    start_temps = [10.0]
    lambdas = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
    end_temps = [0.01]
    n_updates = 2000
    save_every = 500
    n_trials = 100

    data_dir = Path(scratch_dir) / Path(h_file).stem
    data_dir.mkdir(parents=True, exist_ok=True)

    commands = []
    instances = []

    instances_file = data_dir / "instances.csv"

    for l, start_temp, end_temp in product(lambdas, start_temps, end_temps):
        for trial in range(n_trials):
            out_file = data_dir / f"out_l{l}_s{start_temp}_e{end_temp}_t{trial}.csv"
            instance = {
                "lambda": l,
                "n_updates": n_updates,
                "h_file": h_file,
                "start_temp": start_temp,
                "end_temp": end_temp,
                "trial": trial,
                "out_file": str(out_file),
            }
            instances.append(instance)

            commands.append(
                [
                    "../build/opt",
                    "--hamiltonian",
                    h_file,
                    "--updates",
                    f"{n_updates}",
                    "--lambda",
                    f"{l}",
                    "--output",
                    f"{out_file}",
                    "--start-temperature",
                    f"{start_temp}",
                    "--end-temperature",
                    f"{end_temp}",
                    "--save-every",
                    f"{save_every}"
                ]
            )

    # Only let the primary node write the shared manifest files to prevent race conditions
    if node_rank == 0:
        with open("sweep_tasks.txt", "w") as f:
            f.writelines([" ".join(c) + "\n" for c in commands])
        update_instances_manifest(instances_file, instances)

    # Split the commands evenly across all allocated nodes BEFORE shuffling
    my_commands = commands[node_rank::total_nodes]

    if shuffle_order:
        random.shuffle(my_commands)

    print(f"[Node {node_rank}/{total_nodes}] Running {len(my_commands)} tasks across {n_proc} workers...")

    # Force single-threaded execution in underlying C++/math libraries
    thread_env = os.environ.copy()
    for var in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ]:
        thread_env[var] = "1"

    # ThreadPoolExecutor is fine here because subprocess.run spawns independent C++ OS processes
    with ThreadPoolExecutor(max_workers=n_proc) as executor:
        results = list(executor.map(lambda c: run_command(c, thread_env), my_commands))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h-file", type=str, required=True)
    # Default to 0 so it auto-detects all cores on exclusive nodes unless specified
    parser.add_argument("--n-proc", type=int, default=0)
    parser.add_argument("--as-slurm", action="store_true")
    parser.add_argument("--shuffle-order", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    n_nodes = 1

    if args.as_slurm:
        print(f"Submitting to Slurm across {n_nodes} exclusive nodes...")
        slurm = simple_slurm.Slurm(
            job_name="erqs_temp_sweep",
            partition="albash",
            nodes=n_nodes,
            ntasks_per_node=1,
            exclusive=True,
            time="4-00:00:00",
        )
        slurm.add_cmd("source .venv/bin/activate")
        
        shuffle_flag = "--shuffle-order" if args.shuffle_order else ""
        # srun launches this command simultaneously on both allocated nodes
        slurm.add_cmd(
            f"srun python3 temp_sweep.py --h-file {args.h_file} --n-proc {args.n_proc} {shuffle_flag}".strip()
        )
        slurm.sbatch()
    else:
        main(args.h_file, args.n_proc, args.shuffle_order)
