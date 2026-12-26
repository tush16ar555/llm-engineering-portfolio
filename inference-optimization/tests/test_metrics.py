import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import metrics
import workload


class Metrics(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertEqual(metrics.percentile([4, 1, 3, 2], 50), 2.5)
        self.assertEqual(metrics.percentile([7], 95), 7)
        self.assertAlmostEqual(metrics.percentile([0, 10], 95), 9.5)

    def test_summarize(self):
        reqs = [{"start": 0, "first": 1, "end": 3, "output_tokens": 5},
                {"start": 0, "first": 2, "end": 4, "output_tokens": 5}]
        s = metrics.summarize(reqs, wall_s=4)
        self.assertEqual(s["output_tok_s"], 2.5)
        self.assertEqual(s["ttft_p50_s"], 1.5)
        self.assertEqual(s["tpot_p50_ms"], 500)
        self.assertEqual(s["req_per_min"], 30)

    def test_mcnemar(self):
        self.assertEqual(metrics.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(metrics.mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(metrics.mcnemar_exact(0, 6), 2 / 64)
        self.assertEqual(metrics.mcnemar_exact(3, 9), metrics.mcnemar_exact(9, 3))


class Workload(unittest.TestCase):
    def test_questions_are_distinct_and_repeatable(self):
        q = workload.questions(60, seed=1)
        self.assertEqual(len(set(q)), 60)
        self.assertEqual(q, workload.questions(60, seed=1))
        self.assertNotEqual(q, workload.questions(60, seed=2))

    def test_too_many_questions_is_an_error(self):
        with self.assertRaises(ValueError):
            workload.questions(1000)


if __name__ == "__main__":
    unittest.main()
