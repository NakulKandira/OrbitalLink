"""Lightweight integrity tests for the data generator and mission split."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from generate_data import generate_dataset
from train import split_by_mission
from config import MODEL_FEATURES


class PipelineIntegrityTests(unittest.TestCase):
    def test_generator_creates_required_targets_and_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.csv"
            frame = generate_dataset(n_missions=5, rows_per_mission=80, seed=7, output_path=path)
            self.assertTrue(path.exists())
            self.assertEqual(len(frame), 400)
            self.assertTrue(set(MODEL_FEATURES).issubset(frame.columns))
            self.assertTrue({"end_to_end_latency_ms", "late_delivery", "communication_fault"}.issubset(frame.columns))
            self.assertTrue((frame["end_to_end_latency_ms"] > 0).all())

    def test_mission_split_has_no_overlap(self):
        frame = pd.DataFrame({
            "mission_id": [f"MISSION_{i:02d}" for i in range(1, 6) for _ in range(4)],
            "value": range(20),
        })
        train, validation, test, info = split_by_mission(frame)
        train_ids = set(train.mission_id)
        validation_ids = set(validation.mission_id)
        test_ids = set(test.mission_id)
        self.assertFalse(train_ids & validation_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(validation_ids & test_ids)
        self.assertEqual(len(info["test_missions"]), 1)

    def test_targets_are_not_model_inputs(self):
        forbidden = {"end_to_end_latency_ms", "late_delivery", "communication_fault", "fault_type", "actual_retransmissions"}
        self.assertFalse(forbidden.intersection(MODEL_FEATURES))


if __name__ == "__main__":
    unittest.main()
