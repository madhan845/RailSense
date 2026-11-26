"""
RailSense AI - SQLite Database Interface
Manages database schema, data ingestion, query operations, and maintenance log storage.
"""

import sqlite3
import os
import json
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'railsense.db')


def get_db_connection():
    """Returns a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes database schema if tables do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Table 1: Sensor Inspections (Vibration Signatures & Extracted Features)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS sensor_inspections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        track_id TEXT NOT NULL,
        sleeper_id TEXT NOT NULL,
        fitting_id TEXT NOT NULL,
        fitting_type TEXT NOT NULL,
        inspection_date TEXT NOT NULL,
        sampling_rate INTEGER DEFAULT 1000,
        train_speed_kmh REAL DEFAULT 80.0,
        axle_load_tons REAL DEFAULT 22.5,
        condition_ground_truth TEXT NOT NULL,
        rms_acceleration REAL,
        peak_acceleration REAL,
        crest_factor REAL,
        kurtosis REAL,
        skewness REAL,
        shape_factor REAL,
        impulse_factor REAL,
        dominant_frequency_hz REAL,
        spectral_entropy REAL,
        fastener_loosening_index REAL,
        wear_signature_index REAL,
        raw_signal_json TEXT,
        predicted_condition TEXT,
        anomaly_score REAL,
        maintenance_urgency TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    # Table 2: Maintenance Logs (Inspector Verification & Work Orders)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS maintenance_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        inspection_id INTEGER,
        track_id TEXT NOT NULL,
        sleeper_id TEXT NOT NULL,
        fitting_id TEXT NOT NULL,
        log_date TEXT NOT NULL,
        inspector_name TEXT NOT NULL,
        clamping_torque_nm REAL,
        toe_load_kn REAL,
        pad_thickness_mm REAL,
        visual_rating TEXT NOT NULL,
        maintenance_action_taken TEXT,
        status TEXT DEFAULT 'Verified',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(inspection_id) REFERENCES sensor_inspections(id)
    )
    ''')

    # Table 3: Similarity Benchmarks (Algorithm Comparison Historical Results)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS similarity_benchmarks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        algorithm TEXT NOT NULL,
        num_samples INTEGER,
        silhouette_score REAL,
        davies_bouldin_index REAL,
        calinski_harabasz_score REAL,
        ground_truth_accuracy REAL,
        adjusted_rand_index REAL,
        execution_time_ms REAL,
        noise_robustness_score REAL,
        evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    # Table 4: System Settings & Configurations
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS system_settings (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    conn.commit()
    conn.close()


def insert_inspection(record: Dict[str, Any]) -> int:
    """Inserts a single sensor inspection record."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
    INSERT INTO sensor_inspections (
        track_id, sleeper_id, fitting_id, fitting_type, inspection_date,
        sampling_rate, train_speed_kmh, axle_load_tons, condition_ground_truth,
        rms_acceleration, peak_acceleration, crest_factor, kurtosis, skewness,
        shape_factor, impulse_factor, dominant_frequency_hz, spectral_entropy,
        fastener_loosening_index, wear_signature_index, raw_signal_json,
        predicted_condition, anomaly_score, maintenance_urgency
    ) VALUES (
        :track_id, :sleeper_id, :fitting_id, :fitting_type, :inspection_date,
        :sampling_rate, :train_speed_kmh, :axle_load_tons, :condition_ground_truth,
        :rms_acceleration, :peak_acceleration, :crest_factor, :kurtosis, :skewness,
        :shape_factor, :impulse_factor, :dominant_frequency_hz, :spectral_entropy,
        :fastener_loosening_index, :wear_signature_index, :raw_signal_json,
        :predicted_condition, :anomaly_score, :maintenance_urgency
    )
    ''', record)
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()
    return new_id


def get_all_inspections(limit: int = 500) -> List[Dict[str, Any]]:
    """Retrieves sensor inspection records."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM sensor_inspections ORDER BY id DESC LIMIT ?', (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_inspection_by_id(inspection_id: int) -> Optional[Dict[str, Any]]:
    """Retrieves a single inspection record by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM sensor_inspections WHERE id = ?', (inspection_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_maintenance_logs(limit: int = 500) -> List[Dict[str, Any]]:
    """Retrieves maintenance log records."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM maintenance_logs ORDER BY id DESC LIMIT ?', (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def save_benchmark_result(benchmark: Dict[str, Any]):
    """Saves an algorithm comparison benchmark run."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
    INSERT INTO similarity_benchmarks (
        algorithm, num_samples, silhouette_score, davies_bouldin_index,
        calinski_harabasz_score, ground_truth_accuracy, adjusted_rand_index,
        execution_time_ms, noise_robustness_score
    ) VALUES (
        :algorithm, :num_samples, :silhouette_score, :davies_bouldin_index,
        :calinski_harabasz_score, :ground_truth_accuracy, :adjusted_rand_index,
        :execution_time_ms, :noise_robustness_score
    )
    ''', benchmark)
    conn.commit()
    conn.close()


def get_latest_benchmarks() -> List[Dict[str, Any]]:
    """Retrieves latest algorithm benchmark comparisons."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
    SELECT * FROM similarity_benchmarks 
    GROUP BY algorithm 
    HAVING id = MAX(id)
    ORDER BY algorithm ASC
    ''')
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows
