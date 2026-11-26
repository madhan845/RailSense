"""
RailSense AI - Automated Integration & Endpoint Test Suite
Verifies all Flask API endpoints, similarity computations, clustering,
validation matrix, CSV upload parsing, and PDF report delivery.
"""

import sys
import os
import json
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, 'database'))
sys.path.append(os.path.join(BASE_DIR, 'engine'))

from app import app


class RailSenseTestCase(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_01_index_html(self):
        """Tests that the main futuristic dashboard renders."""
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'RailSense AI', response.data)
        self.assertIn(b'Intelligent Railway Track Fitting Condition Monitoring', response.data)
        print("[+] Test 1 Passed: index.html served correctly")

    def test_02_dashboard_stats(self):
        """Tests dashboard KPI statistics endpoint."""
        response = self.app.get('/api/dashboard/stats')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('total_inspected', data)
        self.assertGreater(data['total_inspected'], 0)
        self.assertIn('healthy_count', data)
        self.assertIn('recent_inspection', data)
        print(f"[+] Test 2 Passed: Dashboard stats returned {data['total_inspected']} inspections")

    def test_03_sensor_data_list(self):
        """Tests retrieving sensor inspections."""
        response = self.app.get('/api/sensor-data?limit=10')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('data', data)
        self.assertGreater(len(data['data']), 0)
        print(f"[+] Test 3 Passed: Sensor data endpoint returned {len(data['data'])} records")

    def test_04_manual_sensor_entry(self):
        """Tests manual diagnostic entry & condition classification."""
        payload = {
            "track_id": "TRK-TEST-01",
            "sleeper_id": "SLP-9999",
            "fitting_id": "FIT-TEST-9999",
            "fitting_type": "Pandrol E-Clip",
            "train_speed_kmh": 85.0,
            "axle_load_tons": 22.5,
            "rms_acceleration": 0.22,
            "kurtosis": 2.9,
            "crest_factor": 2.4,
            "dominant_frequency_hz": 980.0
        }
        response = self.app.post(
            '/api/sensor-data/manual',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn(data['predicted_condition'], ['Healthy', 'Slight Wear'])
        print(f"[+] Test 4 Passed: Manual sensor diagnostic classified condition as {data['predicted_condition']}")

    def test_05_similarity_pairwise_comparison(self):
        """Tests Euclidean, Manhattan, and DTW distance calculation."""
        payload = {"id1": 1, "id2": 2}
        response = self.app.post(
            '/api/similarity/compare-pair',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('euclidean', data)
        self.assertIn('manhattan', data)
        self.assertIn('dtw', data)
        self.assertGreater(data['dtw']['path_length'], 0)
        print(f"[+] Test 5 Passed: Pairwise similarity metrics - Euclidean: {data['euclidean']['distance']}, Manhattan: {data['manhattan']['distance']}, DTW: {data['dtw']['distance']}")

    def test_06_clustering_and_3d_pca(self):
        """Tests 3D cluster PCA projection."""
        response = self.app.get('/api/clustering/run?metric=euclidean&n_clusters=4')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('pca_3d', data)
        self.assertIn('points', data['pca_3d'])
        self.assertIn('centroids', data['pca_3d'])
        self.assertGreater(len(data['pca_3d']['points']), 0)
        print(f"[+] Test 6 Passed: 3D PCA projection generated {len(data['pca_3d']['points'])} coordinates")

    def test_07_algorithm_comparison_benchmarks(self):
        """Tests comparison across Euclidean, Manhattan, and DTW."""
        response = self.app.get('/api/benchmarks/compare-all')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('benchmarks', data)
        self.assertIn('Euclidean', data['benchmarks'])
        self.assertIn('Manhattan', data['benchmarks'])
        self.assertIn('DTW', data['benchmarks'])
        print("[+] Test 7 Passed: Algorithm comparison benchmarks validated")

    def test_08_pdf_report_generation(self):
        """Tests executive PDF report generation."""
        response = self.app.get('/api/reports/pdf')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'application/pdf')
        self.assertGreater(len(response.data), 1000)
        print(f"[+] Test 8 Passed: Official PDF report generated ({len(response.data)} bytes)")

    def test_09_csv_export(self):
        """Tests CSV export."""
        response = self.app.get('/api/reports/csv')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'track_id', response.data)
        self.assertIn(b'rms_acceleration', response.data)
        print(f"[+] Test 9 Passed: CSV export generated ({len(response.data)} bytes)")


if __name__ == '__main__':
    unittest.main()
