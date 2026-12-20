import unittest
from activity_recognition.features import make_windows, extract_features

class FeatureTests(unittest.TestCase):
    def test_window_count(self):
        samples = [[float(i)] * 6 for i in range(100)]
        self.assertEqual(len(make_windows(samples, 50, 25)), 3)

    def test_feature_shape(self):
        window = [[1.0] * 6 for _ in range(50)]
        features = extract_features(window)
        self.assertEqual(len(features), 24)
        self.assertEqual(features[0], 1.0)
        self.assertEqual(features[1], 0.0)

    def test_invalid_sensor_shape(self):
        with self.assertRaises(ValueError):
            make_windows([[1, 2, 3]])

if __name__ == "__main__":
    unittest.main()
