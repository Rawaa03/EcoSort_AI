"""Safe Phase 4.2 contract tests; no images, fitting, predictions, or test data."""

from __future__ import annotations

import unittest
import gc
import inspect
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.feature_selection import SelectKBest

from src.experiments import phase42_config as config
from src.experiments import phase42_runner as runner
from src.experiments import train_only_features as train_data
from src.experiments.phase42_config import Candidate


class FakeArchive:
    def __init__(self, arrays):
        self.arrays = arrays
        self.files = list(arrays)
        self.requested = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __getitem__(self, key):
        self.requested.append(key)
        return self.arrays[key]


class FakeWorker:
    def __init__(self, ignore_terminate=False, ignore_kill=False, exit_code=None,
                 exits_on_start=False):
        self.pid = 1234
        self.alive = False
        self.ignore_terminate = ignore_terminate
        self.ignore_kill = ignore_kill
        self._exit_code = exit_code
        self.exits_on_start = exits_on_start
        self.events = []

    def start(self):
        self.events.append("start")
        self.alive = not self.exits_on_start
        if self.exits_on_start and self._exit_code is None:
            self._exit_code = 0

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.events.append("terminate")
        if not self.ignore_terminate:
            self.alive = False
            self._exit_code = -15

    def kill(self):
        self.events.append("kill")
        if not self.ignore_kill:
            self.alive = False
            self._exit_code = -9

    def join(self, timeout=None):
        self.events.append(("join", timeout))

    def close(self):
        self.events.append("close")

    @property
    def exitcode(self):
        return None if self.alive else self._exit_code


class FakeProcessContext:
    def __init__(self, worker, receive_connection):
        self.worker = worker
        self.receive_connection = receive_connection
        self.send_connection = FakeConnection()

    def Pipe(self, duplex=False):
        return self.receive_connection, self.send_connection

    def Process(self, *args, **kwargs):
        return self.worker


class FakeConnection:
    def __init__(self):
        self.closed = False

    def poll(self):
        return False

    def recv(self):
        raise AssertionError("No result expected for watchdog-triggered termination.")

    def close(self):
        self.closed = True


class MessageConnection(FakeConnection):
    def __init__(self, messages):
        super().__init__()
        self.messages = list(messages)

    def poll(self):
        return bool(self.messages)

    def recv(self):
        return self.messages.pop(0)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Phase42ConfigurationTests(unittest.TestCase):
    def test_exact_candidate_and_group_counts(self):
        self.assertEqual(len(config.CANDIDATES), 54)
        self.assertEqual({g: sum(c.group == g for c in config.CANDIDATES)
                          for g in config.GROUP_COUNTS}, config.GROUP_COUNTS)
        self.assertEqual(config.candidate_budget(), {
            "candidates": 54, "groups": 5, "inner_fits": 486,
            "outer_fits": 15, "total_fits": 501,
        })
        self.assertEqual(config.candidate_budget(False), {
            "candidates": 45, "groups": 4, "inner_fits": 405,
            "outer_fits": 12, "total_fits": 417,
        })
        self.assertEqual(len(config.eligible_candidates(False)), 45)
        self.assertFalse(any(c.group == "42-E" or c.candidate_id == "E-R1"
                             for c in config.eligible_candidates(False)))

    def test_four_reference_candidates_are_exact(self):
        refs = {item.candidate_id: (item.group, item.model, item.feature_set, item.parameters())
                for item in config.CANDIDATES if item.reference}
        self.assertEqual(set(refs), {"A-R1", "B-R1", "C-R1", "E-R1"})
        self.assertEqual(refs["A-R1"], ("42-A", "RBF SVM", "color",
                                         {"C": 10.0, "gamma": "scale", "class_weight": "balanced"}))
        self.assertEqual(refs["B-R1"][3], {"n_neighbors": 3, "weights": "distance", "p": 2})
        self.assertEqual(refs["C-R1"][3], {"n_estimators": 100, "max_depth": 40,
            "max_features": 0.5, "min_samples_leaf": 1, "class_weight": "balanced"})
        self.assertEqual(refs["E-R1"][3], {"alpha": 0.001, "class_weight": "balanced"})

    def test_candidate_parameters_are_immutable(self):
        candidate = config.CANDIDATES[0]
        with self.assertRaises((AttributeError, TypeError)):
            candidate.candidate_id = "changed"
        with self.assertRaises(TypeError):
            candidate.params[0] = ("C", 999)

    def test_selector_is_inside_pipeline_and_all_is_passthrough(self):
        selected = next(c for c in config.CANDIDATES if c.group == "42-D" and
                        c.model == "Logistic Regression" and c.parameters()["k"] == 256)
        pipeline = config.build_pipeline(selected, n_features=4426)
        self.assertIsInstance(pipeline.named_steps["select"], SelectKBest)
        all_candidate = next(c for c in config.CANDIDATES if c.group == "42-D" and
                             c.model == "Logistic Regression" and c.parameters()["k"] == "all")
        all_pipeline = config.build_pipeline(all_candidate, n_features=4426)
        self.assertEqual(all_pipeline.named_steps["select"], "passthrough")

    def test_one_se_choice_is_deterministic_and_score_based(self):
        candidates = tuple(c for c in config.CANDIDATES if c.group == "42-D" and
                           c.model == "SGD hinge" and c.parameters()["k"] in (256, 512))
        scores = {candidate.candidate_id: [0.70, 0.72, 0.71] for candidate in candidates}
        first = config.select_within_one_se(scores, candidates)
        second = config.select_within_one_se(scores, candidates)
        self.assertEqual(first, second)
        self.assertEqual(first.parameters()["k"], 256)

    def test_one_se_requires_three_shared_inner_scores(self):
        candidate = next(c for c in config.CANDIDATES if c.group == "42-A")
        with self.assertRaisesRegex(ValueError, "exactly 3"):
            config.select_within_one_se({candidate.candidate_id: [0.6] * 9}, (candidate,))

    def test_one_se_threshold_uses_sample_sd_over_sqrt_three(self):
        anchor = Candidate("anchor", "42-A", "RBF SVM", "color_lbp",
                           (("C", 100.0), ("gamma", "scale"), ("class_weight", None)))
        near = Candidate("near", "42-A", "RBF SVM", "color_lbp",
                         (("C", 1.0), ("gamma", "scale"), ("class_weight", None)))
        far = Candidate("far", "42-A", "RBF SVM", "color_lbp",
                        (("C", 0.1), ("gamma", "scale"), ("class_weight", None)))
        scores = {"anchor": [0.8, 0.7, 0.9], "near": [0.75, 0.75, 0.75],
                  "far": [0.73, 0.73, 0.73]}
        chosen = config.select_within_one_se(scores, (anchor, near, far))
        self.assertEqual(chosen, near)

    def test_complexity_order_prefers_stronger_sgd_regularization(self):
        weak = next(c for c in config.CANDIDATES if c.group == "42-E" and
                    c.parameters().get("alpha") == 0.0001 and c.parameters().get("k") == 256)
        strong = next(c for c in config.CANDIDATES if c.group == "42-E" and
                      c.parameters().get("alpha") == 0.001 and c.parameters().get("k") == 256)
        self.assertLess(config.complexity_key(strong), config.complexity_key(weak))

    def test_one_se_exact_score_tie_uses_complexity_not_mapping_order(self):
        simple = Candidate("sgd-simple", "42-D", "SGD hinge", "combined",
                           (("alpha", 0.001), ("class_weight", "balanced"), ("k", 256)))
        complex_ = Candidate("sgd-weak", "42-D", "SGD hinge", "combined",
                             (("alpha", 0.0001), ("class_weight", "balanced"), ("k", 256)))
        values = {simple.candidate_id: [0.7, 0.8, 0.75],
                  complex_.candidate_id: [0.7, 0.8, 0.75]}
        self.assertEqual(config.select_within_one_se(values, (simple, complex_)), simple)
        self.assertEqual(config.select_within_one_se(dict(reversed(list(values.items()))),
                                                     (complex_, simple)), simple)

    def test_practical_complexity_order_for_each_family(self):
        sgd_weak = Candidate("sgd-weak", "42-E", "SGD hinge", "color_hog",
                             (("alpha", 0.0001), ("class_weight", "balanced"), ("k", 256)))
        sgd_strong = Candidate("sgd-strong", "42-E", "SGD hinge", "color_hog",
                              (("alpha", 0.001), ("class_weight", "balanced"), ("k", 256)))
        self.assertLess(config.complexity_key(sgd_strong), config.complexity_key(sgd_weak))
        lr_small_c = Candidate("lr-small", "42-D", "Logistic Regression", "combined",
                               (("C", 0.1), ("class_weight", "balanced"), ("k", 256)))
        lr_large_c = Candidate("lr-large", "42-D", "Logistic Regression", "combined",
                               (("C", 10.0), ("class_weight", "balanced"), ("k", 256)))
        self.assertLess(config.complexity_key(lr_small_c), config.complexity_key(lr_large_c))
        knn_smooth = Candidate("knn-smooth", "42-B", "KNN", "color_lbp",
                               (("n_neighbors", 21), ("weights", "uniform"), ("p", 2)))
        knn_local = Candidate("knn-local", "42-B", "KNN", "color_lbp",
                              (("n_neighbors", 5), ("weights", "distance"), ("p", 1)))
        self.assertLess(config.complexity_key(knn_smooth), config.complexity_key(knn_local))
        svm_regular = Candidate("svm-regular", "42-A", "RBF SVM", "color_lbp",
                                (("C", 1.0), ("gamma", "scale"), ("class_weight", None)))
        svm_complex = Candidate("svm-complex", "42-A", "RBF SVM", "color_lbp",
                                (("C", 100.0), ("gamma", 0.1), ("class_weight", None)))
        self.assertLess(config.complexity_key(svm_regular), config.complexity_key(svm_complex))
        tree_sqrt = Candidate("tree-sqrt", "42-C", "Extra Trees", "color_lbp",
                              (("n_estimators", 100), ("max_depth", 40), ("max_features", "sqrt"),
                               ("min_samples_leaf", 1), ("class_weight", None)))
        tree_half = Candidate("tree-half", "42-C", "Extra Trees", "color_lbp",
                              (("n_estimators", 100), ("max_depth", 40), ("max_features", 0.5),
                               ("min_samples_leaf", 1), ("class_weight", None)))
        self.assertLess(config.complexity_key(tree_sqrt), config.complexity_key(tree_half))
        fewer_features = Candidate("fewer", "42-D", "SGD hinge", "combined",
                                   (("alpha", 0.001), ("class_weight", "balanced"), ("k", 256)))
        more_features = Candidate("more", "42-D", "SGD hinge", "combined",
                                  (("alpha", 0.001), ("class_weight", "balanced"), ("k", 512)))
        self.assertLess(config.complexity_key(fewer_features), config.complexity_key(more_features))

    def test_outer_global_selection_compares_all_group_finalists_from_one_outer_fold(self):
        finalists = tuple(Candidate(f"candidate-{i}", f"42-{letter}", "SGD hinge", "combined",
                                    (("alpha", 0.001), ("class_weight", "balanced"), ("k", 256)))
                          for i, letter in enumerate("ABCDE"))
        scores = {candidate.candidate_id: [0.60 + i * 0.02, 0.61 + i * 0.02, 0.62 + i * 0.02]
                  for i, candidate in enumerate(finalists)}
        chosen = config.select_outer_fold_winner(finalists, scores)
        self.assertEqual(chosen, finalists[-1])
        with self.assertRaisesRegex(ValueError, "one finalist per group"):
            config.select_outer_fold_winner((finalists[0], finalists[0]),
                                            {finalists[0].candidate_id: [0.5] * 3})
        self.assertEqual(tuple(inspect.signature(config.select_outer_fold_winner).parameters),
                         ("finalists", "inner_scores"))

    def test_fit_accounting_separates_pilot_from_cv_budgets(self):
        passed = config.fit_accounting(True, pilot_worker_attempted=True,
                                       pilot_fit_started=True, pilot_fit_completed=True)
        self.assertEqual((passed["inner_cv_fits"], passed["outer_refits"],
                          passed["nested_cv_fits"], passed["pilot_fit_attempts"],
                          passed["total_fit_attempts_including_pilot"],
                          passed["pilot_fit_completed"]), (486, 15, 501, 1, 502, True))
        failed_after_fit = config.fit_accounting(False, pilot_worker_attempted=True, pilot_fit_started=True)
        self.assertEqual((failed_after_fit["nested_cv_fits"],
                          failed_after_fit["total_fit_attempts_including_pilot"]), (417, 418))
        self.assertFalse(failed_after_fit["pilot_fit_completed"])
        omitted_before_pilot = config.fit_accounting(False, pilot_worker_attempted=False,
                                                      pilot_fit_started=False)
        self.assertEqual(omitted_before_pilot["total_fit_attempts_including_pilot"], 417)

    def test_hog_pilot_configuration_and_input_limit(self):
        candidate = runner.hog_pilot_candidate()
        self.assertEqual((candidate.model, candidate.feature_set), ("SGD hinge", "color_hog"))
        self.assertEqual(candidate.parameters(), {
            "alpha": 0.0001, "class_weight": "balanced", "k": "all"})
        records = [SimpleNamespace(path=f"p{i}", label="Plastic") for i in range(501)]
        payload = runner.hog_pilot_payload(records)
        self.assertEqual(len(payload), 500)
        self.assertEqual(payload[0], ("p0", "Plastic"))
        self.assertEqual(payload[-1], ("p499", "Plastic"))


class Phase42DataBoundaryTests(unittest.TestCase):
    def test_split_reader_requests_only_train_idx(self):
        fake = FakeArchive({"train_idx": np.arange(3801), "test_idx": np.arange(951)})
        with patch.object(train_data.np, "load", return_value=fake):
            indices = train_data.load_train_indices()
        self.assertEqual(len(indices), 3801)
        self.assertEqual(fake.requested, ["train_idx"])

    def test_metadata_reader_never_requests_x_members_and_aligns_train_order(self):
        records = [SimpleNamespace(path=f"no-open-{i}", relative_path=f"Plastic_{i}.jpg",
                                   label="Plastic") for i in range(3)]
        archive = FakeArchive({"image_paths": np.array([r.relative_path for r in records]),
                               "y": np.array([r.label for r in records]),
                               "X_color": np.zeros((3, 60), dtype=np.float32)})
        with patch.object(train_data, "discover_labeled_images", return_value=records), \
             patch.object(train_data.np, "load", return_value=archive):
            aligned = train_data.load_aligned_train_records(np.array([2, 0]), expected_rows=3)
        self.assertEqual([r.relative_path for r in aligned], ["Plastic_2.jpg", "Plastic_0.jpg"])
        self.assertEqual(archive.requested, ["image_paths", "y"])
        self.assertFalse(any(key.startswith("X_") for key in archive.requested))

    def test_alignment_failure_happens_before_feature_loader(self):
        records = [SimpleNamespace(path=f"no-open-{i}", relative_path=f"Plastic_{i}.jpg",
                                   label="Plastic") for i in range(3)]
        archive = FakeArchive({"image_paths": np.array(["wrong.jpg", "Plastic_1.jpg", "Plastic_2.jpg"]),
                               "y": np.array(["Plastic"] * 3)})
        with patch.object(train_data, "discover_labeled_images", return_value=records), \
             patch.object(train_data.np, "load", return_value=archive), \
             patch.object(train_data, "_extract_one") as extract:
            blocks = train_data.iter_training_feature_blocks(np.array([0]), expected_rows=3)
            with self.assertRaisesRegex(ValueError, "paths do not match"):
                next(blocks)
        extract.assert_not_called()

    def test_nontraining_catalogue_records_are_discarded_after_selection(self):
        record_type = type("CatalogRecord", (), {})
        catalog = []
        for i in range(3):
            record = record_type()
            record.path = f"p{i}"
            record.relative_path = f"Plastic_{i}.jpg"
            record.label = "Plastic"
            catalog.append(record)
        nontraining_ref = weakref.ref(catalog[1])
        holder = [catalog]
        archive = FakeArchive({"image_paths": np.array([r.relative_path for r in catalog]),
                               "y": np.array([r.label for r in catalog])})
        del catalog
        def return_catalog(_):
            return holder.pop()
        with patch.object(train_data, "discover_labeled_images", side_effect=return_catalog), \
             patch.object(train_data.np, "load", return_value=archive):
            selected = train_data.load_aligned_train_records(np.array([2, 0]), expected_rows=3)
        gc.collect()
        self.assertEqual([record.path for record in selected], ["p2", "p0"])
        self.assertIsNone(nontraining_ref())

    def test_extraction_iterator_passes_only_train_records_to_feature_function(self):
        catalog = [SimpleNamespace(path=f"p{i}", relative_path=f"{label}_{i}.jpg", label=label)
                   for i, label in enumerate(("Plastic", "Metal", "Glass"))]
        archive = FakeArchive({"image_paths": np.array([r.relative_path for r in catalog]),
                               "y": np.array([r.label for r in catalog])})
        seen = []
        def fake_extract(record, family):
            seen.append(record.path)
            return np.array([1.0, 2.0], dtype=np.float32), ["f1", "f2"]
        with patch.object(train_data, "discover_labeled_images", return_value=catalog), \
             patch.object(train_data.np, "load", return_value=archive), \
             patch.object(train_data, "_extract_one", side_effect=fake_extract):
            blocks = train_data.iter_training_feature_blocks(np.array([2, 0]), expected_rows=3)
            _, matrix, labels = next(blocks)
        self.assertEqual(seen, ["p2", "p0"])
        self.assertEqual(matrix.shape, (2, 2))
        self.assertEqual(labels.tolist(), ["Glass", "Plastic"])

    def test_label_mismatch_stops_alignment(self):
        records = [SimpleNamespace(path="unused", relative_path="Plastic_0.jpg", label="Plastic")]
        archive = FakeArchive({"image_paths": np.array(["Plastic_0.jpg"]), "y": np.array(["Metal"])})
        with patch.object(train_data, "discover_labeled_images", return_value=records), \
             patch.object(train_data.np, "load", return_value=archive):
            with self.assertRaisesRegex(ValueError, "labels do not match"):
                train_data.load_aligned_train_records(np.array([0]), expected_rows=1)


class Phase42NestedCVAndResourceTests(unittest.TestCase):
    def test_nested_folds_are_reproducible_and_valid(self):
        y = np.array([f"class-{i % 3}" for i in range(90)])
        first = runner.shared_nested_folds(y)
        second = runner.shared_nested_folds(y)
        self.assertEqual(len(first), 3)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a["outer_train"], b["outer_train"])
            np.testing.assert_array_equal(a["outer_valid"], b["outer_valid"])
            self.assertEqual(len(a["inner"]), 3)
            for (ai, av), (bi, bv) in zip(a["inner"], b["inner"], strict=True):
                np.testing.assert_array_equal(ai, bi)
                np.testing.assert_array_equal(av, bv)
                self.assertFalse(np.intersect1d(ai, av).size)

    def test_hog_pilot_guard_and_projection(self):
        self.assertEqual(runner.pilot_eligibility(1.9, 100, 8)[0], False)
        self.assertEqual(runner.pilot_eligibility(10, 4.9, 8)[0], False)
        self.assertEqual(runner.pilot_eligibility(10, 100, 2.9)[0], False)
        passed, _, projected = runner.pilot_passes(5, 10, 4, 0.5, 10, 100)
        self.assertTrue(passed)
        self.assertAlmostEqual(projected, 5 * (2534 / 500) * 2)
        failed, reason, _ = runner.pilot_passes(60, 20, 4, 0.5, 10, 100)
        self.assertFalse(failed)
        self.assertIn("60 seconds", reason)
        failed, reason, _ = runner.pilot_passes(1, 901, 4, 0.5, 10, 100)
        self.assertFalse(failed)
        self.assertIn("15-minute", reason)
        failed, reason, _ = runner.pilot_passes(1, 10, 4, 1.8, 10, 100)
        self.assertFalse(failed)
        self.assertIn("RAM", reason)

    def test_pilot_worker_is_killed_at_hard_deadline_and_reaped(self):
        worker, connection, clock = FakeWorker(), FakeConnection(), FakeClock()
        monitored = runner.monitor_pilot_worker(
            worker, connection, deadline_seconds=0.5, memory_probe=lambda: 4.0,
            rss_probe=lambda pid: 0.2, disk_probe=lambda: {}, storage_probe=lambda: 1.0,
            clock=clock, sleeper=clock.sleep, poll_interval=0.25,
        )
        self.assertIsNone(monitored.result)
        self.assertIn("hard pilot deadline", monitored.reason)
        self.assertGreaterEqual(monitored.elapsed_seconds, 0.5)
        self.assertFalse(monitored.fit_started)
        self.assertFalse(worker.alive)
        self.assertIn("terminate", worker.events)
        self.assertIn("close", worker.events)
        self.assertTrue(connection.closed)

    def test_worker_result_observed_after_deadline_is_rejected(self):
        worker = FakeWorker()
        connection = MessageConnection([{"event": "result", "ok": True, "fit_seconds": 1.0}])
        clock_values = iter((0.0, 2.0, 2.0, 2.0))
        monitored = runner.monitor_pilot_worker(
            worker, connection, deadline_seconds=1.0, memory_probe=lambda: 4.0,
            rss_probe=lambda pid: 0.1, disk_probe=lambda: {}, storage_probe=lambda: 0.0,
            clock=lambda: next(clock_values), sleeper=lambda seconds: None,
        )
        self.assertIsNotNone(monitored.result)
        self.assertIn("hard pilot deadline", monitored.reason)
        self.assertFalse(worker.alive)

    def test_pilot_worker_is_killed_on_system_memory_limit(self):
        worker, connection = FakeWorker(), FakeConnection()
        monitored = runner.monitor_pilot_worker(
            worker, connection, deadline_seconds=10, memory_probe=lambda: 1.49,
            rss_probe=lambda pid: 0.2, disk_probe=lambda: {}, storage_probe=lambda: 1.0,
            clock=FakeClock(), sleeper=lambda seconds: None,
        )
        self.assertIn("below 1.5 GB", monitored.reason)
        self.assertFalse(worker.alive)
        self.assertIn("close", worker.events)

    def test_pilot_worker_is_killed_on_process_rss_and_escalates_if_needed(self):
        worker, connection = FakeWorker(ignore_terminate=True), FakeConnection()
        monitored = runner.monitor_pilot_worker(
            worker, connection, deadline_seconds=10, memory_probe=lambda: 4.0,
            rss_probe=lambda pid: 2.0, disk_probe=lambda: {}, storage_probe=lambda: 1.0,
            clock=FakeClock(), sleeper=lambda seconds: None,
        )
        self.assertIn("RSS", monitored.reason)
        self.assertIn("kill", worker.events)
        self.assertFalse(worker.alive)

    def test_pilot_preflight_failure_omits_hog_without_starting_worker(self):
        records = [SimpleNamespace(path=f"unused-{i}", label="Plastic") for i in range(500)]
        with patch.object(runner, "check_disk_space", return_value={"C_free_gb": 10, "D_free_gb": 100}), \
             patch.object(runner, "memory_status", return_value=(2.5, 0.2)), \
             patch.object(runner, "phase42_disk_usage_mb", return_value=0.0), \
             patch.object(runner.mp, "get_context") as get_context:
            outcome = runner.run_hog_pilot(records)
        self.assertEqual(outcome.status, "omitted")
        self.assertIn("3 GB", outcome.reason)
        self.assertIsNone(outcome.projected_fit_seconds)
        self.assertFalse(outcome.fit_started)
        self.assertFalse(outcome.worker_started)
        get_context.assert_not_called()

    def test_disk_probe_failure_records_omission_after_worker_cleanup(self):
        records = [SimpleNamespace(path=f"unused-{i}", label="Plastic") for i in range(500)]
        worker = FakeWorker()
        receiver = FakeConnection()
        context = FakeProcessContext(worker, receiver)
        disk_responses = iter((
            {"C_free_gb": 10, "D_free_gb": 100},
            RuntimeError("disk telemetry unavailable"),
            {"C_free_gb": 10, "D_free_gb": 100},
        ))

        def disk_probe():
            response = next(disk_responses)
            if isinstance(response, Exception):
                raise response
            return response

        with patch.object(runner, "check_disk_space", side_effect=disk_probe), \
             patch.object(runner, "memory_status", return_value=(4.0, 0.2)), \
             patch.object(runner, "process_rss_gb", return_value=0.1), \
             patch.object(runner, "phase42_disk_usage_mb", return_value=0.0), \
             patch.object(runner.mp, "get_context", return_value=context):
            outcome = runner.run_hog_pilot(records)

        self.assertEqual(outcome.status, "omitted")
        self.assertIn("disk-space monitor failed", outcome.reason)
        self.assertTrue(outcome.worker_started)
        self.assertFalse(outcome.fit_started)
        self.assertFalse(outcome.fit_completed)
        self.assertFalse(worker.alive)
        self.assertIn("terminate", worker.events)
        self.assertIn("close", worker.events)
        self.assertTrue(receiver.closed)
        accounting = config.fit_accounting(False, outcome.worker_started,
                                           outcome.fit_started, outcome.fit_completed)
        self.assertEqual(accounting["pilot_fit_attempts"], 0)
        self.assertEqual(accounting["total_fit_attempts_including_pilot"], 417)

    def test_worker_exception_is_recorded_and_fit_attempt_is_counted(self):
        records = [SimpleNamespace(path=f"unused-{i}", label="Plastic") for i in range(500)]
        worker = FakeWorker()
        receiver = MessageConnection([
            {"event": "fit_started"},
            {"event": "result", "ok": False,
             "error": "ValueError: synthetic fit failure", "fit_started": True,
             "fit_completed": False},
        ])
        context = FakeProcessContext(worker, receiver)
        with patch.object(runner, "check_disk_space", return_value={"C_free_gb": 10, "D_free_gb": 100}), \
             patch.object(runner, "memory_status", return_value=(4.0, 0.2)), \
             patch.object(runner, "process_rss_gb", return_value=0.1), \
             patch.object(runner, "phase42_disk_usage_mb", return_value=0.0), \
             patch.object(runner.mp, "get_context", return_value=context):
            outcome = runner.run_hog_pilot(records)

        self.assertEqual(outcome.status, "omitted")
        self.assertIn("pilot worker exception", outcome.reason)
        self.assertIn("synthetic fit failure", outcome.reason)
        self.assertTrue(outcome.worker_started)
        self.assertTrue(outcome.fit_started)
        self.assertFalse(outcome.fit_completed)
        self.assertFalse(worker.alive)
        self.assertIn("close", worker.events)
        accounting = config.fit_accounting(False, outcome.worker_started,
                                           outcome.fit_started, outcome.fit_completed)
        self.assertEqual(accounting["pilot_fit_attempts"], 1)
        self.assertFalse(accounting["pilot_fit_completed"])
        self.assertEqual(accounting["total_fit_attempts_including_pilot"], 418)

    def test_nonzero_worker_exit_is_recorded_after_reaping(self):
        records = [SimpleNamespace(path=f"unused-{i}", label="Plastic") for i in range(500)]
        worker = FakeWorker(exit_code=7, exits_on_start=True)
        receiver = MessageConnection([{"event": "fit_started"},
                                      {"event": "fit_completed", "fit_seconds": 2.5}])
        context = FakeProcessContext(worker, receiver)
        with patch.object(runner, "check_disk_space", return_value={"C_free_gb": 10, "D_free_gb": 100}), \
             patch.object(runner, "memory_status", return_value=(4.0, 0.2)), \
             patch.object(runner, "phase42_disk_usage_mb", return_value=0.0), \
             patch.object(runner.mp, "get_context", return_value=context):
            outcome = runner.run_hog_pilot(records)

        self.assertEqual(outcome.status, "omitted")
        self.assertIn("exit code 7", outcome.reason)
        self.assertTrue(outcome.worker_started)
        self.assertTrue(outcome.fit_started)
        self.assertTrue(outcome.fit_completed)
        self.assertIn("close", worker.events)
        accounting = config.fit_accounting(False, outcome.worker_started,
                                           outcome.fit_started, outcome.fit_completed)
        self.assertEqual(accounting["total_fit_attempts_including_pilot"], 418)
        self.assertTrue(accounting["pilot_fit_completed"])

    def test_cleanup_failure_aborts_instead_of_returning_omission(self):
        worker = FakeWorker(ignore_terminate=True, ignore_kill=True)
        connection = FakeConnection()
        with self.assertRaisesRegex(RuntimeError, "could not be terminated"):
            runner.monitor_pilot_worker(
                worker, connection, deadline_seconds=10, memory_probe=lambda: 1.0,
                rss_probe=lambda pid: 0.1, disk_probe=lambda: {},
                storage_probe=lambda: 0.0, clock=FakeClock(), sleeper=lambda seconds: None)
        self.assertTrue(worker.alive)
        self.assertTrue(connection.closed)

    def test_environment_metadata_collects_reproducibility_fields(self):
        environment = runner.collect_environment_metadata("omitted", "synthetic pilot issue")
        self.assertEqual(environment["protocol_version"], runner.PHASE42_PROTOCOL_VERSION)
        self.assertEqual(environment["random_seed"], config.SEED)
        self.assertEqual(environment["packages"]["numpy"], np.__version__)
        self.assertIn("scikit_learn", environment["packages"])
        self.assertIn("scipy", environment["packages"])
        self.assertIn("pillow", environment["packages"])
        self.assertIn("system", environment["os"])
        self.assertIn("processor", environment["cpu"])
        self.assertIn("logical_cpu_count", environment["cpu"])
        self.assertIn("OMP_NUM_THREADS",
                      environment["configured_numerical_library_thread_limits"])
        self.assertEqual(environment["pilot_status"], "omitted")
        self.assertEqual(environment["pilot_reason"], "synthetic pilot issue")

    def test_missing_environment_metadata_is_represented_gracefully(self):
        with patch.object(runner, "_installed_ram_bytes", return_value=None), \
             patch.object(runner, "_package_version", return_value=None), \
             patch.object(runner.platform, "processor", return_value=""), \
             patch.object(runner.os, "cpu_count", return_value=None), \
             patch.dict(runner.os.environ, {"PROCESSOR_IDENTIFIER": ""}):
            environment = runner.collect_environment_metadata("omitted", "not available")
        self.assertIsNone(environment["installed_ram_bytes"])
        self.assertIsNone(environment["installed_ram_gib"])
        self.assertIsNone(environment["packages"]["scipy"])
        self.assertIsNone(environment["packages"]["pillow"])
        self.assertIsNone(environment["cpu"]["processor"])
        self.assertIsNone(environment["cpu"]["logical_cpu_count"])

    def test_output_paths_are_confined(self):
        self.assertTrue(runner.output_path(runner.RESULTS_DIR, "safe.json").is_relative_to(runner.RESULTS_DIR))
        with self.assertRaises(ValueError):
            runner.output_path(runner.RESULTS_DIR, "..\\phase3\\baseline.csv")
        with self.assertRaises(ValueError):
            runner.output_path(runner.ROOT / "results" / "phase3", "bad.csv")

    def test_synthetic_metrics_and_report_include_oof_per_class_and_timings(self):
        calculated = runner._metrics(
            np.array(["Plastic", "Plastic", "Metal", "Metal"]),
            np.array(["Plastic", "Metal", "Metal", "Metal"]),
            ("Plastic", "Metal"),
        )
        self.assertEqual(calculated["accuracy"], 0.75)
        self.assertEqual(calculated["per_class"]["Plastic"]["support"], 2)
        metadata = {
            "candidate_count": 54,
            "pilot_status": "omitted",
            "pilot_reason": "synthetic disk monitor failure",
            "pilot_worker_started": True,
            "pilot_fit_started": True,
            "pilot_fit_completed": False,
            "fit_accounting": {"inner_cv_fits": 486, "outer_refits": 15,
                               "nested_cv_fits": 501, "pilot_fit_attempts": 1,
                               "total_fit_attempts_including_pilot": 502},
            "hog_decision": "pilot passed",
            "selection_procedure": "Synthetic predeclared nested selection protocol.",
            "global_selection_outer_mean_std": {"macro_f1": {"mean": 0.7, "std": 0.02}},
            "global_selection_pooled_oof_metrics": {
                "accuracy": 0.75, "macro_precision": 0.74, "macro_recall": 0.73,
                "macro_f1": 0.72, "weighted_f1": 0.75,
                "per_class": {"Plastic": {"precision": 0.7, "recall": 0.6,
                                             "f1": 0.65, "support": 10}},
            },
            "outer_selected_timing_summary": {
                "fit": {"mean_seconds": 1.2, "std_seconds": 0.1, "observations": 3},
                "prediction": {"mean_seconds": 0.2, "std_seconds": 0.02, "observations": 3},
            },
            "outer_group_timing_summary": {
                "fit": {"mean_seconds": 1.5, "std_seconds": 0.2, "observations": 15},
                "prediction": {"mean_seconds": 0.3, "std_seconds": 0.03, "observations": 15},
            },
            "inner_candidate_timing_summary": {
                "candidate-a": {
                    "fit": {"mean_seconds": 0.4, "std_seconds": 0.05, "observations": 9},
                    "prediction": {"mean_seconds": 0.1, "std_seconds": 0.01, "observations": 9},
                },
            },
            "limitations": ["OOF values describe fold-specific selection."],
            "environment": {
                "protocol_version": "4.2.2", "random_seed": 42,
                "os": {"system": "Windows", "release": "11", "version": "mock"},
                "python_version": "3.15.0",
                "packages": {"numpy": "2.x", "scikit_learn": "1.x",
                             "scipy": "1.x", "pillow": "11.x"},
                "cpu": {"processor": "Synthetic CPU", "logical_cpu_count": 8},
                "installed_ram_gib": 16.0,
                "configured_numerical_library_thread_limits": {"OMP_NUM_THREADS": "1"},
                "pilot_status": "omitted", "pilot_reason": "synthetic disk monitor failure",
            },
        }
        report = runner.build_phase42_report(metadata)
        self.assertIn("Métriques OOF regroupées", report)
        self.assertIn("Résultats OOF par classe", report)
        self.assertIn("Plastic", report)
        self.assertIn("Temps des réajustements externes", report)
        self.assertIn("cinq fits de finalistes", report)
        self.assertIn("Temps CV interne des candidats", report)
        self.assertIn("501 (486 internes + 15 réajustements externes)", report)
        self.assertIn("1.2000", report)
        self.assertIn("Environnement d'exécution", report)
        self.assertIn("scikit-learn 1.x", report)
        self.assertIn("Synthetic CPU", report)
        self.assertIn("RAM installée: 16.0 GiB", report)
        self.assertIn("synthetic disk monitor failure", report)


if __name__ == "__main__":
    unittest.main()
