import unittest
import numpy as np
from validation import scenario, metrics


class ValidationTests(unittest.TestCase):
    def test_cost(self):
        result = scenario([0,1], [.1,.9], [20,1000])
        self.assertEqual(result['hypothetical_net'], 25)

    def test_threshold(self):
        y, p = [0,1], np.array([.1,.3])
        self.assertEqual(metrics(y,p)['recall'], 0)
        self.assertEqual(metrics(y,p,.2)['f1'], 1)

    def test_invalid_recovery(self):
        with self.assertRaises(ValueError):
            scenario([1],[.9],[100],recovery=2)
