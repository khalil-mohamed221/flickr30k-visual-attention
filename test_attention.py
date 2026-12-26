from math import log
import unittest
from attention_demo import softmax, sample_region, gradient, finite_difference


class AttentionTest(unittest.TestCase):
    def test_fixed_sample_is_not_argmax(self):
        self.assertEqual(sample_region([0.60, 0.25, 0.15], 0.70), 1)
        self.assertEqual(sample_region([0.5, 0.5], 0.5), 1)
        with self.assertRaises(ValueError):
            sample_region([0.5, 0.5], 1.0)

    def test_gradient(self):
        logits = [-1.5, 0.7, 2.9]
        for action in range(3):
            for adv in [-1, 0, 0.4, 1.5]:
                analytic = gradient(logits, action, adv)
                numerical = finite_difference(logits, action, adv)
                for x, y in zip(analytic, numerical):
                    self.assertAlmostEqual(x, y, places=7)

    def test_positive_advantage(self):
        x = [log(p) for p in (0.6, 0.25, 0.15)]
        def updated(action):
            return softmax([z - 0.5*g for z, g in zip(x, gradient(x, action, 1))])
        self.assertGreater(updated(1)[1], 0.25)
        self.assertLess(updated(0)[1], 0.25)


if __name__ == "__main__":
    unittest.main()
