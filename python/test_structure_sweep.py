"""Deterministic tests; CLI checks require built opt and opt_diagnostics targets."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import structure_sweep as sweep

REPO = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO / "build/opt_diagnostics"
OPT = REPO / "build/opt"
EXAMPLES = REPO / "examples/structure"
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def row(status="accepted", **kwargs):
    data = dict(update="0", status=status, move="remove", proposal_unchanged="0",
                structure_unchanged="0", delta_memory="-2", delta_energy=".1",
                delta_cost="-.1", attempt_time_ms="10", elapsed_time_ms="10",
                energy=".1", memory="8", free_energy=".9", best_cost=".9")
    data.update(kwargs)
    return data


class StructuralAnalysisTests(unittest.TestCase):
    def test_summaries_include_rejections_and_invalid_attempts(self):
        rows = [row(), row("metropolis_rejected", update="1", delta_memory="-3", energy="0", memory="10", free_energy="1"),
                row("invalid_norm", update="2", delta_memory="", delta_cost="", delta_energy="", proposal_unchanged="1", structure_unchanged="1", energy="0", memory="10", free_energy="1")]
        result = sweep.summarize_rows(rows, dict(initial_energy=0., initial_memory=10, initial_cost=1.))
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["invalid_attempts"], 1)
        self.assertEqual(result["compression_proposals"], 2)
        self.assertEqual(result["compression_acceptance_rate"], .5)
        self.assertEqual(result["accepted_net_node_change"], -2)
        self.assertEqual(result["compression_within_energy_tolerance"], 0)
        self.assertIsNone(result["first_target_attempt"])
        self.assertAlmostEqual(result["nodes_removed_per_second"], 2 / .03)
        self.assertEqual(sweep.summarize_rows([], dict(initial_energy=0, initial_memory=10, initial_cost=1))["attempts"], 0)

    def test_acceptance_reweighting(self):
        self.assertEqual(sweep.acceptance_probability(row(), .1), 1.)
        self.assertAlmostEqual(sweep.acceptance_probability(row(delta_cost="1"), .5), math.exp(-2.))
        self.assertEqual(sweep.acceptance_probability(row(delta_cost=""), .5), 0.)
        with self.assertRaises(ValueError):
            sweep.acceptance_probability(row(), 0.)

    def test_probe_pool_is_not_duplicated_for_each_temperature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exe = root / "fake"; exe.write_text("identity only")
            args = sweep.parse_args(["--cases", str(EXAMPLES / "cases.json"), "--output-dir", str(root / "out"),
                                     "--executable", str(exe), "--seeds", "7", "--temperatures", ".1", "1"])
            tasks = sweep.build_tasks(args)
            self.assertEqual(len(tasks), 15)  # Three cases, two trajectories and three proposal pools each.
            self.assertEqual(sum(t["mode"] == "probe" for t in tasks), 9)
            self.assertTrue(all(Path(t["state"]).is_absolute() for t in tasks))
            task = tasks[0]
            changed = sweep.parse_args(["--cases", str(EXAMPLES / "cases.json"),
                                       "--output-dir", str(root / "out"), "--executable", str(exe),
                                       "--seeds", "7", "--temperatures", ".1", "1",
                                       "--pruning-mode", "absolute", "--prune-threshold", ".01"])
            changed_task = sweep.build_tasks(changed)[0]
            self.assertNotEqual(task["id"], changed_task["id"])
            self.assertIn("--pruning-mode", task["command"])
            self.assertEqual(changed_task["pruning_mode"], "absolute")
            Path(task["output"]).parent.mkdir()
            for path in sweep.expected_artifacts(task):
                Path(path).write_text("test")
            sweep.write_json(task["output"] + ".done.json", dict(id=task["id"], returncode=0,
                             artifacts={p: sweep.digest(p) for p in sweep.expected_artifacts(task)}))
            self.assertTrue(sweep.is_complete(task))
            Path(task["output"]).write_text("changed")
            self.assertFalse(sweep.is_complete(task))


@unittest.skipUnless(DIAGNOSTICS.exists() and OPT.exists(), "build opt and opt_diagnostics first")
class StructuralCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="erqs-structure-test-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def run_cli(self, args, success=True):
        process = subprocess.run([str(x) for x in args], text=True, capture_output=True, env=ENV, timeout=30)
        self.assertEqual(process.returncode == 0, success, process.stderr + process.stdout)
        return process

    def test_numerical_rejections_continue_and_preserve_best(self):
        state = self.root / "tiny-component.state"
        state.write_text("ERQS_DAG_V1\n3 2\nP 15 0\nP 15 15\n"
                         "S 15 2 1 4.9406564584124654e-324 0 0.5 0 1\n")
        output = self.root / "numeric.csv"
        self.run_cli([DIAGNOSTICS, "--hamiltonian", EXAMPLES / "hamiltonian.txt",
                      "--initial-state", state, "--updates", 2, "--lambda", .1,
                      "--temperature", .5, "--seed", 13, "--move", "unify",
                      "--output", output])
        rows = sweep.read_rows(output)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["status"] == "numerical_rejected" for r in rows))
        self.assertTrue(all(r["acceptance_draw"] == "" for r in rows))
        initial = Path(str(output) + ".initial.state").read_text()
        for suffix in (".final.state", ".best.state"):
            self.assertEqual(Path(str(output) + suffix).read_text(), initial)
        for i, row_ in enumerate(rows):
            prefix = row_["reproducer_prefix"]
            metadata = json.loads(Path(prefix + ".json").read_text())
            self.assertEqual(metadata["seed"], 13)
            self.assertEqual(metadata["attempt"], i)
            self.assertEqual(metadata["stage"], "coefficient_optimization/entry_normalization")
            self.assertTrue(metadata["move_was_specified"])
            self.assertEqual(metadata["rng_before_attempt"], metadata["rng_at_failure"])
            self.assertTrue(Path(prefix + ".input.state").exists())
            self.assertTrue(Path(prefix + ".candidate.state").exists())
        # Preparation has no current chain to fall back on: fail visibly.
        self.run_cli([DIAGNOSTICS, "--hamiltonian", EXAMPLES / "hamiltonian.txt",
                      "--initial-state", state, "--prepare-state", "--updates", 0,
                      "--lambda", .1, "--temperature", .5,
                      "--output", self.root / "initialization.csv"], success=False)

    def test_pruning_configuration_zero_results_and_metadata(self):
        state = self.root / "equal.state"
        state.write_text("ERQS_DAG_V1\n3 2\nP 15 0\nP 15 15\nS 15 2 1 0 0 1 0 1\n")
        output = self.root / "pruning.csv"
        base = [DIAGNOSTICS, "--hamiltonian", EXAMPLES / "hamiltonian.txt",
                "--initial-state", state, "--updates", 2, "--lambda", .1,
                "--temperature", .5, "--move", "remove", "--output", output]
        self.run_cli([*base, "--prune-threshold", .8])
        meta = json.loads(Path(str(output) + ".meta.json").read_text())
        self.assertEqual(meta["pruning_mode"], "relative")
        self.assertEqual(meta["prune_threshold"], .8)
        rows = sweep.read_rows(output)
        self.assertTrue(all(r["status"] == "invalid_norm" for r in rows))
        self.assertTrue(all(r["acceptance_draw"] == "" for r in rows))
        self.assertTrue(all(float(r["pruning_time_ms"]) >= 0 for r in rows))
        self.run_cli([*base, "--pruning-mode", "absolute", "--prune-threshold", .01])
        meta = json.loads(Path(str(output) + ".meta.json").read_text())
        self.assertEqual(meta["pruning_mode"], "absolute")
        self.assertEqual(meta["prune_threshold"], .01)
        for extra in (("--pruning-mode", "invalid"), ("--prune-threshold", "-1")):
            self.run_cli([*base, *extra], success=False)
        opt_output = self.root / "opt-pruning.csv"
        self.run_cli([OPT, "--hamiltonian", EXAMPLES / "hamiltonian.txt",
                      "--initial-state", state, "--updates", 0, "--lambda", .1,
                      "--start-temperature", .5, "--end-temperature", .5,
                      "--pruning-mode", "absolute", "--prune-threshold", .02,
                      "--output", opt_output])
        meta = json.loads(Path(str(opt_output) + ".meta.json").read_text())
        self.assertEqual(meta["pruning_mode"], "absolute")
        self.assertEqual(meta["prune_threshold"], .02)

    def diagnostic(self, state="compact", mode="probe", updates=3, extra=()):
        path = self.root / f"{state}-{mode}.csv"
        self.run_cli([DIAGNOSTICS, "--hamiltonian", EXAMPLES / "hamiltonian.txt", "--initial-state", EXAMPLES / f"{state}.state",
                      "--mode", mode, "--move", "remove", "--updates", updates, "--lambda", .1, "--temperature", .5,
                      "--seed", 7, "--output", path, *extra])
        return path

    def test_equivalent_inputs_and_probe_reset(self):
        compact = self.diagnostic()
        expanded = self.diagnostic("expanded")
        a = json.loads(Path(str(compact) + ".meta.json").read_text())
        b = json.loads(Path(str(expanded) + ".meta.json").read_text())
        self.assertEqual(a["initial_energy"], b["initial_energy"])
        self.assertAlmostEqual(a["initial_energy"], -4.)
        self.assertEqual(a["initial_memory"], 12)
        self.assertEqual(b["initial_memory"], 17)
        for path, nodes in ((compact, 12), (expanded, 17)):
            rows = sweep.read_rows(path)
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(int(r["before_nodes"]) == nodes for r in rows))
            self.assertTrue(all(r["mode"] == "probe" for r in rows))
            self.assertTrue(all(None not in r for r in rows))
            for r in rows:
                json.loads(r["before_terms_hist"])
                json.loads(r["before_partitions_hist"])

    def test_preparation_and_inline_input(self):
        for state, nodes in (("compact", 12), ("expanded", 17)):
            output = self.diagnostic(state, updates=0, extra=("--prepare-state",))
            metadata = json.loads(Path(str(output) + ".meta.json").read_text())
            self.assertTrue(metadata["prepare_state"])
            self.assertEqual(metadata["initial_memory"], nodes)
            self.assertAlmostEqual(metadata["initial_energy"], -4.)
        output = self.root / "inline.csv"
        self.run_cli([DIAGNOSTICS, "--hamiltonian", EXAMPLES / "hamiltonian.txt", "--state-string",
                      (EXAMPLES / "compact.state").read_text(), "--mode", "probe", "--move", "unify",
                      "--updates", 1, "--lambda", .1, "--temperature", .5, "--output", output])
        self.assertEqual(len(sweep.read_rows(output)), 1)

    def test_opt_snapshot_import_export_and_replay(self):
        output = self.root / "opt.csv"
        prefix = self.root / "snapshot"
        args = [OPT, "--hamiltonian", EXAMPLES / "hamiltonian.txt", "--initial-state", EXAMPLES / "compact.state",
                "--updates", 2, "--lambda", .1, "--start-temperature", .5, "--end-temperature", .5,
                "--seed", 9, "--output", output, "--state-output", prefix, "--snapshot-every", 1]
        self.run_cli(args)
        self.assertTrue(Path(str(prefix) + ".step_1.state").exists())
        initial = Path(str(prefix) + ".initial.state")
        self.assertTrue(initial.read_text().startswith("ERQS_DAG_V1"))
        second = self.root / "replayed.csv"
        self.run_cli([*args, "--initial-state", initial, "--output", second, "--state-output", self.root / "second"])
        timing = {"update_time_ms", "attempt_time_ms", "elapsed_time_ms"}
        clean = lambda p: [{k: v for k, v in r.items() if k not in timing} for r in sweep.read_rows(p)]
        self.assertEqual(clean(output), clean(second))
        self.diagnostic(mode="trajectory", updates=0)
        self.assertEqual(sweep.read_rows(self.root / "compact-trajectory.csv"), [])

    def test_runner_resume_repair_and_reweighting(self):
        cases = self.root / "cases.json"
        cases.write_text(json.dumps([dict(name="compact", hamiltonian=str(EXAMPLES / "hamiltonian.txt"),
                                         state=str(EXAMPLES / "compact.state"))]))
        output = self.root / "grid"
        args = ["--cases", str(cases), "--output-dir", str(output), "--executable", str(DIAGNOSTICS),
                "--updates", "3", "--workers", "2", "--seeds", "7", "--temperatures", ".1", "1"]
        self.assertEqual(sweep.main(args), 0)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(len(manifest["tasks"]), 5)
        self.assertEqual(len(sweep.read_rows(output / "probe_acceptance.csv")), 6)
        task = manifest["tasks"][0]
        old_time = Path(task["output"]).stat().st_mtime_ns
        self.assertEqual(sweep.main(args + ["--on-exists", "resume"]), 0)
        self.assertEqual(Path(task["output"]).stat().st_mtime_ns, old_time)
        Path(task["output"]).write_text("truncated")
        self.assertEqual(sweep.main(args + ["--on-exists", "resume"]), 0)
        self.assertTrue(sweep.is_complete(task))
        with self.assertRaises(ValueError):
            sweep.main(args + ["--on-exists", "resume", "--updates", "4"])

    def test_bad_state_and_failed_child(self):
        bad = self.root / "bad.state"
        bad.write_text("[(1) 1 0] trailing")
        self.run_cli([DIAGNOSTICS, "--hamiltonian", EXAMPLES / "hamiltonian.txt", "--initial-state", bad,
                      "--mode", "probe", "--updates", 1, "--lambda", .1, "--temperature", .5], success=False)
        exe = self.root / "failure"
        exe.write_text("#!/bin/sh\nexit 7\n"); exe.chmod(0o755)
        output = self.root / "failed"
        args = ["--cases", str(EXAMPLES / "cases.json"), "--output-dir", str(output), "--executable", str(exe),
                "--mode", "trajectory", "--updates", "1", "--seeds", "7", "--temperatures", ".1"]
        self.assertEqual(sweep.main(args), 1)
        self.assertTrue(all(r["returncode"] == 7 for r in json.loads((output / "status.json").read_text()).values()))


if __name__ == "__main__":
    unittest.main()
