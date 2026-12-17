"""Run controlled structural experiments as independent opt_diagnostics processes.

Only the Python standard library is required. See --help and
examples/structure/cases.json. Paths in cases files are relative to that file.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import subprocess
import sys
import time


THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS",
    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def acceptance_probability(row, temperature):
    """Re-evaluate a recorded candidate at T without another coefficient solve."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not row.get("delta_cost"):
        return 0.0
    delta = float(row["delta_cost"])
    return 1.0 if delta <= 0 else math.exp(-delta / temperature)


def summarize_rows(rows, metadata, energy_tolerance=1e-8, target_fraction=0.8):
    """Per-attempt metrics; probe rows are independent, not a cumulative walk."""
    n = len(rows)
    valid = [r for r in rows if r["status"] in ("accepted", "metropolis_rejected")]
    accepted = [r for r in rows if r["status"] == "accepted"]
    compressed = [r for r in valid if float(r["delta_memory"]) < 0]
    accepted_compression = [r for r in compressed if r["status"] == "accepted"]
    total_ms = sum(float(r["attempt_time_ms"]) for r in rows)
    removed = sum(max(0., -float(r["delta_memory"])) for r in accepted)
    added = sum(max(0., float(r["delta_memory"])) for r in accepted)
    initial_energy, initial_nodes = metadata["initial_energy"], metadata["initial_memory"]
    eligible = [r for r in rows if float(r["energy"]) <= initial_energy + energy_tolerance]
    target = initial_nodes * target_fraction
    hits = [r for r in eligible if int(r["memory"]) <= target]
    initial_hit = initial_nodes <= target
    retained = rows if initial_hit else [r for r in rows if hits and int(r["update"]) >= int(hits[0]["update"])]
    best_gain = sum(float(r.get("_best_gain", 0.)) for r in rows)
    return {
        "attempts": n,
        "invalid_attempts": n - len(valid),
        "proposal_unchanged_rate": sum(r["proposal_unchanged"] == "1" for r in rows) / n if n else None,
        "structure_unchanged_rate": sum(r.get("structure_unchanged") == "1" for r in rows) / n if n else None,
        "acceptance_rate": len(accepted) / n if n else None,
        "compression_proposals": len(compressed),
        "compression_proposal_rate": len(compressed) / n if n else None,
        "compression_acceptance_rate": len(accepted_compression) / len(compressed) if compressed else None,
        "accepted_nodes_removed": removed,
        "accepted_nodes_added": added,
        "accepted_net_node_change": added - removed,
        "accepted_cost_change": sum(float(r["delta_cost"]) for r in accepted),
        "compression_within_energy_tolerance": sum(float(r["delta_energy"]) <= energy_tolerance for r in accepted_compression),
        "best_cost_improvement": best_gain,
        "best_cost_improvement_per_second": best_gain * 1000 / total_ms if total_ms else None,
        "attempt_time_ms": total_ms,
        "nodes_removed_per_second": removed * 1000 / total_ms if total_ms else None,
        "best_cost": min([metadata["initial_cost"]] + [float(r["free_energy"]) for r in rows]),
        "min_nodes_within_initial_energy_tolerance": min([initial_nodes] + [int(r["memory"]) for r in eligible]),
        # In probe mode these are first successful samples, not chain hitting times.
        "first_target_attempt": 0 if initial_hit else int(hits[0]["update"]) + 1 if hits else None,
        "first_target_elapsed_ms": 0.0 if initial_hit else float(hits[0]["elapsed_time_ms"]) if hits else None,
        "target_retention_rate": sum(int(r["memory"]) <= target and float(r["energy"]) <= initial_energy + energy_tolerance for r in retained) / len(retained) if retained else None,
        "target_fraction": target_fraction,
        "energy_tolerance": energy_tolerance,
    }


def build_tasks(args):
    case_path = args.cases.resolve()
    cases = json.loads(case_path.read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty JSON list")
    executable = args.executable.resolve()
    executable_hash = digest(executable)
    output_dir = args.output_dir.resolve()
    tasks = []
    names = set()
    for case in cases:
        name = case["name"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("case names must be nonempty and unique")
        names.add(name)
        h = (case_path.parent / case["hamiltonian"]).resolve()
        state = (case_path.parent / case["state"]).resolve()
        source = {"case": name, "hamiltonian": str(h), "state": str(state),
                  "hamiltonian_sha256": digest(h), "state_sha256": digest(state),
                  "executable_sha256": executable_hash}
        modes = ("trajectory", "probe") if args.mode == "both" else (args.mode,)
        for mode in modes:
            temperatures = args.temperatures if mode == "trajectory" else args.temperatures[:1]
            moves = ["random"] if mode == "trajectory" else args.moves
            for lam, temperature, seed, move in product(args.lambdas, temperatures, args.seeds, moves):
                config = dict(source, mode=mode, temperature=temperature, **{"lambda": lam},
                              seed=seed, move=move, updates=args.updates,
                              prepare_state=args.prepare_state, pruning_mode=args.pruning_mode,
                              prune_threshold=args.prune_threshold,
                              snapshot_every=args.snapshot_every if mode == "trajectory" else 0)
                key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
                output = output_dir / f"{key}.csv"
                command = [str(executable), "--hamiltonian", str(h), "--initial-state", str(state),
                           "--mode", mode, "--move", move, "--updates", str(args.updates),
                           "--temperature", str(temperature), "--lambda", str(lam),
                           "--seed", str(seed), "--output", str(output),
                           "--snapshot-every", str(config["snapshot_every"]),
                           "--pruning-mode", args.pruning_mode, "--prune-threshold", str(args.prune_threshold)]
                if args.prepare_state:
                    command.append("--prepare-state")
                tasks.append(dict(config, id=key, output=str(output),
                                  log=str(output) + ".log", command=command))
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("duplicate parameter combinations")
    return tasks


def expected_artifacts(task):
    output = task["output"]
    paths = [output, output + ".meta.json"]
    paths += [output + f".{stage}.state" for stage in ("input", "initial", "final", "best")]
    every = task["snapshot_every"]
    if every:
        paths += [output + f".step_{i}.state" for i in range(every, task["updates"] + 1, every)]
    return paths


def is_complete(task):
    try:
        done = json.loads(Path(task["output"] + ".done.json").read_text())
        return (done["id"] == task["id"] and done["returncode"] == 0
                and done["artifacts"] == {p: digest(p) for p in expected_artifacts(task)})
    except (OSError, ValueError, KeyError):
        return False


def check_sources(task):
    for path, expected in ((task["state"], task["state_sha256"]),
                           (task["hamiltonian"], task["hamiltonian_sha256"]),
                           (task["command"][0], task["executable_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"input/executable changed during run: {path}")


def execute(task, timeout):
    environment = os.environ.copy()
    environment.update({name: "1" for name in THREAD_VARIABLES})
    start = time.monotonic()
    try:
        check_sources(task)
        with Path(task["log"]).open("w") as log:
            result = subprocess.run(task["command"], stdout=log, stderr=subprocess.STDOUT,
                                    env=environment, timeout=timeout, check=False)
        if result.returncode:
            return {"status": "failed", "returncode": result.returncode, "log": task["log"]}
        check_sources(task)
        rows = read_rows(task["output"])
        if [int(r["update"]) for r in rows] != list(range(task["updates"])):
            raise ValueError("output is incomplete")
        metadata = json.loads(Path(task["output"] + ".meta.json").read_text())
        if (metadata["seed"] != task["seed"] or metadata["mode"] != task["mode"]
                or metadata["pruning_mode"] != task["pruning_mode"]
                or metadata["prune_threshold"] != task["prune_threshold"]):
            raise ValueError("output metadata does not match task")
        done = {"id": task["id"], "returncode": 0,
                "elapsed_seconds": time.monotonic() - start,
                "artifacts": {p: digest(p) for p in expected_artifacts(task)}}
        write_json(task["output"] + ".done.json", done)
        return {"status": "complete", "returncode": 0}
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {"status": "failed", "error": str(error), "log": task["log"]}


def write_table(path, records):
    if not records:
        Path(path).write_text("")
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def analyze_tasks(tasks, output_dir, temperatures, tolerance, fraction):
    summaries, probabilities = [], []
    for task in tasks:
        if not is_complete(task):
            continue
        rows = read_rows(task["output"])
        metadata = json.loads(Path(task["output"] + ".meta.json").read_text())
        previous_best = metadata["initial_cost"]
        for row in rows:
            row["_best_gain"] = max(0., previous_best - float(row["best_cost"]))
            previous_best = float(row["best_cost"])
        identity = {key: task[key] for key in ("id", "case", "mode", "lambda", "temperature", "seed", "pruning_mode", "prune_threshold")}
        for move in ["all"] + sorted({r["move"] for r in rows}):
            selected = rows if move == "all" else [r for r in rows if r["move"] == move]
            summaries.append(dict(identity, move=move, **summarize_rows(selected, metadata, tolerance, fraction)))
        if task["mode"] == "probe":
            for temperature in temperatures:
                weights = [acceptance_probability(r, temperature) for r in rows]
                n = len(rows)
                probabilities.append(dict(identity, move=task["move"], evaluation_temperature=temperature,
                    attempts=n, expected_acceptance_rate=sum(weights) / n if n else None,
                    expected_node_change_per_attempt=sum(p * float(r["delta_memory"]) for p, r in zip(weights, rows) if r["delta_memory"]) / n if n else None,
                    expected_cost_change_per_attempt=sum(p * float(r["delta_cost"]) for p, r in zip(weights, rows) if r["delta_cost"]) / n if n else None))
    write_table(output_dir / "summary.csv", summaries)
    write_table(output_dir / "probe_acceptance.csv", probabilities)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path, help="JSON list of name/hamiltonian/state cases")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--executable", type=Path, default=Path(__file__).resolve().parents[1] / "build/opt_diagnostics")
    parser.add_argument("--mode", choices=("both", "trajectory", "probe"), default="both")
    parser.add_argument("--moves", choices=("add", "unify", "remove", "random"), nargs="+", default=["add", "unify", "remove"])
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.1, 1.0])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepare-state", action="store_true")
    parser.add_argument("--pruning-mode", choices=("relative", "absolute"), default="relative")
    parser.add_argument("--prune-threshold", type=float, default=1e-10)
    parser.add_argument("--snapshot-every", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=None, help="Optional timeout in seconds per process")
    parser.add_argument("--on-exists", choices=("abort", "resume"), default="abort")
    parser.add_argument("--energy-tolerance", type=float, default=1e-8)
    parser.add_argument("--target-fraction", type=float, default=0.8)
    args = parser.parse_args(argv)
    if (not math.isfinite(args.prune_threshold) or args.prune_threshold < 0
            or args.workers < 1 or args.updates < 0 or args.snapshot_every < 0
            or any(not 0 <= s <= 2**32 - 1 for s in args.seeds)
            or any(not math.isfinite(t) or t <= 0 for t in args.temperatures)
            or any(not math.isfinite(lam) for lam in args.lambdas)
            or not math.isfinite(args.energy_tolerance) or args.energy_tolerance < 0
            or not math.isfinite(args.target_fraction) or not 0 < args.target_fraction <= 1
            or (args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0))):
        parser.error("invalid counts, seed, temperature, lambda, timeout, or recovery threshold")
    if args.mode == "probe" and args.snapshot_every:
        parser.error("snapshot-every requires trajectory mode")
    return args


def main(argv=None):
    args = parse_args(argv)
    tasks = build_tasks(args)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest = {"schema_version": 1, "tasks": tasks}
    if manifest_path.exists():
        if args.on_exists == "abort":
            raise ValueError(f"{manifest_path} exists; use --on-exists resume")
        previous = json.loads(manifest_path.read_text())
        if previous.get("tasks") != tasks:
            raise ValueError("resume inputs/options/executable changed; use a new output directory")
    write_json(manifest_path, manifest)
    results = {t["id"]: {"status": "complete" if is_complete(t) else "pending"} for t in tasks}
    pending = [t for t in tasks if results[t["id"]]["status"] == "pending"]
    print(f"Running {len(pending)}/{len(tasks)} processes with {args.workers} worker(s)", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(execute, t, args.timeout): t for t in pending}
        for future in as_completed(futures):
            task = futures[future]
            results[task["id"]] = future.result()
            write_json(output_dir / "status.json", results)
            print(f"{task['case']} {task['mode']} {task['move']} seed={task['seed']}: {results[task['id']]['status']}", flush=True)
    write_json(output_dir / "status.json", results)
    analyze_tasks(tasks, output_dir, args.temperatures, args.energy_tolerance, args.target_fraction)
    failures = sum(r["status"] != "complete" for r in results.values())
    print(f"{len(tasks) - failures}/{len(tasks)} complete; summaries in {output_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"structure_sweep: {error}", file=sys.stderr)
        sys.exit(1)
