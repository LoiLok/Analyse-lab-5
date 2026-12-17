import unittest
import numpy as np
from clustering import kmeans, kmedoids
from data import add_noise


class ClusteringTests(unittest.TestCase):
    def test_separated_groups(self):
        X = np.array([[0., 0.], [0., 1.], [10., 10.], [10., 11.]])
        for algorithm in (kmeans, kmedoids):
            result = algorithm(X, 2)
            self.assertEqual(len(set(result.labels[:2])), 1)
            self.assertNotEqual(result.labels[0], result.labels[2])
            self.assertGreaterEqual(result.error, 0)

    def test_medoids_are_observations(self):
        X = np.array([[0.], [1.], [5.], [6.]])
        result = kmedoids(X, 2)
        for center in result.centers:
            self.assertTrue(any(np.array_equal(center, row) for row in X))

    def test_noise_is_reproducible(self):
        X = np.zeros((100, 3))
        a, mask = add_noise(X, .10, 42)
        b, smaller = add_noise(X, .03, 42)
        self.assertEqual(mask.sum(), 10)
        self.assertTrue(np.all(mask[smaller]))
        np.testing.assert_array_equal(a[smaller], b[smaller])
        self.assertFalse(X.any())

    def test_invalid_k(self):
        for algorithm in (kmeans, kmedoids):
            with self.assertRaises(ValueError):
                algorithm(np.zeros((3, 2)), 2)


if __name__ == "__main__":
    unittest.main()
