import unittest
from pathlib import Path
import pandas as pd

from evaluate import (
    build_realistic_noisy_benchmark,
    evaluate_nlp_ablation,
    evaluate_predictions,
    run_nlp_ablation_benchmark,
    run_realistic_noisy_benchmark,
)


ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = ROOT / "data" / "sample_events.csv"
TRUTH_CSV = ROOT / "data" / "ground_truth.csv"


class TestEvaluate(unittest.TestCase):
    def test_sample_events_against_ground_truth(self):
        events_df = pd.read_csv(SAMPLE_CSV)
        truth_df = pd.read_csv(TRUTH_CSV)

        summary = evaluate_predictions(events_df, truth_df)

        self.assertEqual(summary["total_evaluated"], 20)
        self.assertEqual(summary["precision"], 1.0)
        self.assertEqual(summary["recall"], 1.0)
        self.assertEqual(summary["f1"], 1.0)
        self.assertEqual(summary["exact_accuracy"], 1.0)
        self.assertIn("per_class_metrics", summary)
        self.assertEqual(summary["per_class_metrics"]["ordering_test"]["f1"], 1.0)
        self.assertTrue(summary["mismatches"].empty)

    def test_nlp_ablation_demonstrates_recall_gain_on_paraphrases(self):
        ablation = run_nlp_ablation_benchmark()
        without_nlp = ablation["without_nlp"]
        with_nlp = ablation["with_nlp"]

        self.assertEqual(without_nlp["recall"], 0.0)
        self.assertEqual(with_nlp["recall"], 1.0)
        self.assertEqual(with_nlp["precision"], 1.0)
        self.assertEqual(with_nlp["exact_accuracy"], 1.0)
        self.assertGreater(ablation["f1_delta"], 0.9)

    def test_realistic_noisy_benchmark_shows_non_trivial_tradeoffs_and_nlp_gain(self):
        events_df, truth_df = build_realistic_noisy_benchmark(num_events=2000, seed=42)
        self.assertEqual(len(events_df), 2000)

        summary = run_realistic_noisy_benchmark(num_events=2000, seed=42, enable_nlp=True)
        self.assertEqual(summary["total_evaluated"], 2000)
        self.assertGreater(summary["fp"], 0)
        self.assertGreater(summary["fn"], 0)
        self.assertGreater(summary["precision"], 0.80)
        self.assertGreater(summary["recall"], 0.80)
        self.assertGreater(summary["events_per_second"], 100.0)

        ablation = evaluate_nlp_ablation(events_df, truth_df)
        self.assertGreater(ablation["recall_delta"], 0.0)
        self.assertGreater(ablation["f1_delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
