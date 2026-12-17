import argparse
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd
import simple_slurm
from dotenv import load_dotenv

# ==========================================
# CONFIGURATION
# ==========================================
SWEEP_CONFIG = {
    "executable": "../build/opt",
    "start_temps": [10.0],
    "lambdas": [0.1, 0.2, 0.4, 0.8, 1.6],
    "end_temps": [0.01],
    "n_updates": 5000,
    "save_every": 500,
    "n_trials": 100,
}

SLURM_CONFIG = {
    "job_name": "erqs_temp_sweep_nocrash",
    "partition": "main",
    "nodes": 1,
    "ntasks_per_node": 1,
    "exclusive": True,
    "time": "2-00:00:00",
    "venv_path": ".venv/bin/activate",
}

THREAD_ENV_VARS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]


def is_trial_complete(out_file: Path, expected_updates: int) -> bool:
    """Verify output exists, is non-empty, and reached the final update step."""
    if not out_file.exists() or out_file.stat().st_size == 0:
        return False
    # Rows may exceed 256 bytes once proposal diagnostics are included. Read
    # backwards until the complete final row is available, not a truncated tail.
    try:
        with open(out_file, "rb") as f:
            end = f.seek(0, os.SEEK_END)
            window = 256
            while True:
                start = max(0, end - window)
                f.seek(start)
                tail = f.read()
                if start == 0 or b"\n" in tail.rstrip():
                    break
                window *= 2
            tail = tail.decode("utf-8").strip()
            last_line = tail.splitlines()[-1]
            return int(last_line.split(",", 1)[0]) == expected_updates - 1
    except Exception:
        return False


def build_sweep_tasks(h_files: list[str], scratch_dir: Path) -> list[dict]:
    """Generate all task metadata and CLI commands across all Hamiltonians."""
    tasks = []
    cfg = SWEEP_CONFIG

    for h_file in h_files:
        h_stem = Path(h_file).stem
        data_dir = scratch_dir / h_stem
        data_dir.mkdir(parents=True, exist_ok=True)

        log_dir = data_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        param_grid = product(cfg["lambdas"], cfg["start_temps"], cfg["end_temps"])
        for l, start_temp, end_temp in param_grid:
            for trial in range(cfg["n_trials"]):
                out_file = data_dir / f"out_l{l}_s{start_temp}_e{end_temp}_t{trial}.csv"
                log_file = log_dir / f"out_l{l}_s{start_temp}_e{end_temp}_t{trial}.log"
                cmd = [
                    cfg["executable"],
                    "--hamiltonian",
                    h_file,
                    "--updates",
                    str(cfg["n_updates"]),
                    "--lambda",
                    str(l),
                    "--output",
                    str(out_file),
                    "--start-temperature",
                    str(start_temp),
                    "--end-temperature",
                    str(end_temp),
                    "--save-every",
                    str(cfg["save_every"]),
                ]
                tasks.append(
                    {
                        "h_stem": h_stem,
                        "h_file": h_file,
                        "lambda": l,
                        "start_temp": start_temp,
                        "end_temp": end_temp,
                        "n_updates": cfg["n_updates"],
                        "trial": trial,
                        "out_file": str(out_file),
                        "log_file": str(log_file),
                        "cmd": cmd,
                    }
                )
    return tasks


def save_manifests(tasks: list[dict], global_manifest: Path, scratch_dir: Path):
    """Save global manifest and per-Hamiltonian local manifests."""
    df = pd.DataFrame([{k: v for k, v in t.items() if k != "cmd"} for t in tasks])
    sort_cols = ["h_stem", "lambda", "start_temp", "end_temp", "n_updates", "trial"]
    df = df.sort_values(by=sort_cols).reset_index(drop=True)

    # Atomic write for global manifest
    tmp_global = global_manifest.with_suffix(".csv.tmp")
    df.to_csv(tmp_global, index=False)
    os.replace(tmp_global, global_manifest)

    # Optional: write per-Hamiltonian manifests for backwards compatibility
    for h_stem, group_df in df.groupby("h_stem"):
        local_manifest = scratch_dir / str(h_stem) / "instances.csv"
        tmp_local = local_manifest.with_suffix(".csv.tmp")
        group_df.to_csv(tmp_local, index=False)
        os.replace(tmp_local, local_manifest)


def run_command(cmd: list[str], log_file: Path, env: dict | None = None):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "w") as f:
        return subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,  # Captures C++ errors/warnings in the same log
            env=env,
            check=False,
        )


def main(
    h_files: list[str],
    n_proc: int,
    shuffle_order: bool,
    on_exists: str,
    manifest_name: str,
):
    load_dotenv()

    node_rank = int(os.getenv("SLURM_PROCID", 0))
    total_nodes = int(os.getenv("SLURM_NTASKS", 1))

    if n_proc <= 0:
        n_proc = len(os.sched_getaffinity(0))

    scratch_dir = Path(os.getenv("SCRATCH_DIR", "."))
    global_manifest = scratch_dir / manifest_name
    ready_sentinel = scratch_dir / f".{manifest_name}.ready"

    all_tasks = build_sweep_tasks(h_files, scratch_dir)

    # Node 0 handles file cleanup / manifest initialization to avoid multi-node races
    if node_rank == 0:
        if ready_sentinel.exists():
            ready_sentinel.unlink()

        if global_manifest.exists():
            if on_exists == "abort":
                print(
                    f"Error: Manifest {global_manifest} already exists. Use --on-exists resume|restart.",
                    file=sys.stderr,
                )
                sys.exit(1)
            elif on_exists == "restart":
                print(
                    f"[Node 0] Restarting: removing {global_manifest} and existing outputs..."
                )
                global_manifest.unlink(missing_ok=True)
                for t in all_tasks:
                    Path(t["out_file"]).unlink(missing_ok=True)
            elif on_exists == "resume":
                print(f"[Node 0] Resuming from existing manifest {global_manifest}...")

        save_manifests(all_tasks, global_manifest, scratch_dir)
        ready_sentinel.touch()
    else:
        # Other nodes wait until Node 0 finishes cleaning/writing manifests
        while not ready_sentinel.exists():
            time.sleep(0.5)

    # Filter out completed tasks if resuming
    if on_exists == "resume":
        pending_tasks = [
            t
            for t in all_tasks
            if not is_trial_complete(Path(t["out_file"]), t["n_updates"])
        ]
        if node_rank == 0:
            print(
                f"Resuming: {len(all_tasks) - len(pending_tasks)}/{len(all_tasks)} complete, {len(pending_tasks)} remaining."
            )
    else:
        pending_tasks = all_tasks

    if not pending_tasks:
        print(f"[Node {node_rank}/{total_nodes}] No pending tasks to run.")
        return

    my_tasks = pending_tasks[node_rank::total_nodes]

    if shuffle_order:
        random.shuffle(my_tasks)

    thread_env = os.environ.copy()
    for var in THREAD_ENV_VARS:
        thread_env[var] = "1"


    print(f"[Node {node_rank}/{total_nodes}] Running {len(my_tasks)} tasks across {n_proc} workers...")

    with ThreadPoolExecutor(max_workers=n_proc) as executor:
        list(executor.map(
            lambda t: run_command(t["cmd"], Path(t["log_file"]), thread_env),
            my_tasks,
        ))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run parameter sweep across one or more Hamiltonians."
    )
    parser.add_argument(
        "--h-files",
        type=str,
        nargs="+",
        required=True,
        help="One or more Hamiltonian files.",
    )
    parser.add_argument(
        "--n-proc",
        type=int,
        default=0,
        help="Workers per node (0 = all allocated cores).",
    )
    parser.add_argument("--as-slurm", action="store_true", help="Submit job via Slurm.")
    parser.add_argument(
        "--shuffle-order",
        action="store_true",
        help="Shuffle task execution order per node.",
    )
    parser.add_argument(
        "--on-exists",
        type=str,
        choices=["abort", "restart", "resume"],
        default="abort",
        help="Behavior when manifest already exists (default: abort).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="global_instances.csv",
        help="Filename for the global manifest inside SCRATCH_DIR.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.as_slurm:
        # Fail fast on login node if aborting so you don't queue a doomed Slurm job
        load_dotenv()
        scratch_dir = Path(os.getenv("SCRATCH_DIR", "."))
        if args.on_exists == "abort" and (scratch_dir / args.manifest).exists():
            print(
                f"Error: Manifest {scratch_dir / args.manifest} already exists. Aborting submission.",
                file=sys.stderr,
            )
            sys.exit(1)

        print(
            f"Submitting to Slurm across {SLURM_CONFIG['nodes']} exclusive node(s) for {len(args.h_files)} Hamiltonian(s)..."
        )
        slurm = simple_slurm.Slurm(
            job_name=SLURM_CONFIG["job_name"],
            partition=SLURM_CONFIG["partition"],
            nodes=SLURM_CONFIG["nodes"],
            ntasks_per_node=SLURM_CONFIG["ntasks_per_node"],
            exclusive=SLURM_CONFIG["exclusive"],
            time=SLURM_CONFIG["time"],
        )
        slurm.add_cmd(f"source {SLURM_CONFIG['venv_path']}")

        h_files_str = " ".join(args.h_files)
        shuffle_flag = "--shuffle-order" if args.shuffle_order else ""
        script_name = Path(__file__).name

        slurm.add_cmd(
            f"srun python3 {script_name} "
            f"--h-files {h_files_str} "
            f"--n-proc {args.n_proc} "
            f"--on-exists {args.on_exists} "
            f"--manifest {args.manifest} "
            f"{shuffle_flag}".strip()
        )
        slurm.sbatch()
    else:
        main(
            args.h_files, args.n_proc, args.shuffle_order, args.on_exists, args.manifest
        )
