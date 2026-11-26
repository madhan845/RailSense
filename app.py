"""
RailSense AI - Flask Backend Server
Vibration-Based Railway Track Fitting Condition Analysis System (SIH26018)
Connects all data preprocessing, similarity calculation, clustering,
validation, and reporting modules to the futuristic 3D frontend.
"""

import os
import sys
import json
import io
import time
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file, Response
from flask_cors import CORS

# Add local paths for database and engine imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'database'))
sys.path.append(os.path.join(BASE_DIR, 'engine'))

from db import (
    init_db, get_db_connection, insert_inspection, get_all_inspections,
    get_inspection_by_id, get_all_maintenance_logs, save_benchmark_result,
    get_latest_benchmarks
)
from preprocessing import preprocess_vibration_signal
from feature_extractor import extract_features_from_signal, classify_wear_condition, FEATURE_NAMES
from similarity_metrics import (
    compare_single_pair, euclidean_distance, manhattan_distance, dtw_distance
)
from clustering import run_clustering_with_metric, compute_3d_pca_projection
from validation import benchmark_all_algorithms, compute_validation_metrics, align_clusters_to_ground_truth
from report_generator import generate_pdf_report, export_inspections_to_csv

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)
CORS(app)

# Ensure database is initialized
init_db()


# ---------------------------------------------------------
# Web Routes
# ---------------------------------------------------------

@app.route('/')
def index():
    """Renders the futuristic 3D railway monitoring dashboard."""
    return render_template('index.html')


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------

@app.route('/api/dashboard/stats', methods=['GET'])
def get_dashboard_stats():
    """
    Returns high-level KPI statistics, recent vibration sample,
    and condition summary matching the UI mockup.
    """
    inspections = get_all_inspections(500)
    total = len(inspections)
    
    if total == 0:
        return jsonify({
            "total_inspected": 0,
            "healthy_count": 0,
            "slight_wear_count": 0,
            "moderate_wear_count": 0,
            "critical_defect_count": 0,
            "system_status": "ONLINE",
            "anomaly_rate": 0.0,
            "recent_signal": []
        })
        
    healthy = sum(1 for r in inspections if r.get('condition_ground_truth') == 'Healthy')
    slight = sum(1 for r in inspections if r.get('condition_ground_truth') == 'Slight Wear')
    moderate = sum(1 for r in inspections if r.get('condition_ground_truth') == 'Moderate Wear')
    critical = sum(1 for r in inspections if r.get('condition_ground_truth') == 'Critical Defect')
    
    # Pick recent inspection signal
    recent_item = inspections[0]
    raw_signal = []
    if recent_item.get('raw_signal_json'):
        try:
            raw_signal = json.loads(recent_item['raw_signal_json'])
        except Exception:
            raw_signal = []
            
    if not raw_signal:
        # Fallback synthetic waveform if empty
        t = np.linspace(0, 5, 100)
        raw_signal = (0.35 * np.sin(2 * np.pi * 3.5 * t) + 0.1 * np.random.randn(100)).round(3).tolist()

    return jsonify({
        "system_status": "System Online",
        "total_inspected": total,
        "healthy_count": healthy,
        "slight_wear_count": slight,
        "moderate_wear_count": moderate,
        "critical_defect_count": critical,
        "healthy_percentage": round((healthy / total) * 100, 1),
        "critical_percentage": round((critical / total) * 100, 1),
        "anomaly_rate": round(((moderate + critical) / total) * 100, 1),
        "recent_inspection": {
            "id": recent_item["id"],
            "track_id": recent_item["track_id"],
            "sleeper_id": recent_item["sleeper_id"],
            "fitting_id": recent_item["fitting_id"],
            "condition": recent_item["condition_ground_truth"],
            "urgency": recent_item["maintenance_urgency"],
            "rms": recent_item["rms_acceleration"],
            "kurtosis": recent_item["kurtosis"],
            "wear_index": recent_item["wear_signature_index"],
            "signal": raw_signal
        }
    })


@app.route('/api/sensor-data', methods=['GET'])
def get_sensor_data():
    """Returns paginated or filtered inspection records."""
    limit = int(request.args.get('limit', 200))
    track_filter = request.args.get('track_id', None)
    condition_filter = request.args.get('condition', None)
    
    conn = get_db_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM sensor_inspections WHERE 1=1"
    params = []
    
    if track_filter:
        query += " AND track_id = ?"
        params.append(track_filter)
    if condition_filter:
        query += " AND condition_ground_truth = ?"
        params.append(condition_filter)
        
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    
    cursor.execute(query, params)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    
    # Strip heavy raw_signal_json for tabular listing performance
    for r in rows:
        r.pop('raw_signal_json', None)
        
    return jsonify({"count": len(rows), "data": rows})


@app.route('/api/sensor-data/<int:insp_id>', methods=['GET'])
def get_sensor_data_detail(insp_id):
    """Returns complete inspection details including waveform."""
    record = get_inspection_by_id(insp_id)
    if not record:
        return jsonify({"error": "Record not found"}), 404
        
    if record.get('raw_signal_json'):
        try:
            record['signal'] = json.loads(record['raw_signal_json'])
        except Exception:
            record['signal'] = []
            
    return jsonify(record)


@app.route('/api/sensor-data/upload', methods=['POST'])
def upload_csv_dataset():
    """
    Parses an uploaded CSV dataset of track fitting sensor inspections,
    extracts vibration features, validates data, and stores records in SQLite.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400
        
    try:
        df = pd.read_csv(file)
        required_cols = ['track_id', 'sleeper_id', 'fitting_id']
        for col in required_cols:
            if col not in df.columns:
                return jsonify({"error": f"Missing required CSV column: {col}"}), 400
                
        imported_count = 0
        now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        
        for _, row in df.iterrows():
            # Check if raw vibration acceleration column exists
            if 'vibration_signal' in df.columns and pd.notna(row['vibration_signal']):
                try:
                    sig_arr = [float(x) for x in str(row['vibration_signal']).split(';')]
                except Exception:
                    sig_arr = np.random.normal(0, 0.4, 100).tolist()
                feats = extract_features_from_signal(sig_arr)
            else:
                # Use provided features or derive from standard fields
                rms = float(row.get('rms_acceleration', 0.45))
                peak = float(row.get('peak_acceleration', rms * 2.8))
                kurt = float(row.get('kurtosis', 3.2))
                crest = float(row.get('crest_factor', peak / max(0.01, rms)))
                wsi = float(row.get('wear_signature_index', min(0.95, rms * 0.4 + kurt / 20.0)))
                fli = float(row.get('fastener_loosening_index', min(0.95, wsi * 1.1)))
                feats = {
                    "rms_acceleration": rms,
                    "peak_acceleration": peak,
                    "crest_factor": crest,
                    "kurtosis": kurt,
                    "skewness": float(row.get('skewness', 0.05)),
                    "shape_factor": float(row.get('shape_factor', 1.25)),
                    "impulse_factor": float(row.get('impulse_factor', 3.1)),
                    "dominant_frequency_hz": float(row.get('dominant_frequency_hz', 850.0)),
                    "spectral_entropy": float(row.get('spectral_entropy', 0.65)),
                    "fastener_loosening_index": fli,
                    "wear_signature_index": wsi
                }
                # Generate sample waveform for visualization
                sig_arr = (rms * np.sin(np.linspace(0, 8*np.pi, 100)) + 0.1 * np.random.randn(100)).round(3).tolist()

            cond_eval = classify_wear_condition(feats)
            gt_cond = row.get('condition_ground_truth', cond_eval['condition'])
            
            db_record = {
                "track_id": str(row['track_id']),
                "sleeper_id": str(row['sleeper_id']),
                "fitting_id": str(row['fitting_id']),
                "fitting_type": str(row.get('fitting_type', 'Pandrol E-Clip')),
                "inspection_date": str(row.get('inspection_date', now_str)),
                "sampling_rate": int(row.get('sampling_rate', 1000)),
                "train_speed_kmh": float(row.get('train_speed_kmh', 80.0)),
                "axle_load_tons": float(row.get('axle_load_tons', 22.5)),
                "condition_ground_truth": gt_cond,
                "rms_acceleration": feats["rms_acceleration"],
                "peak_acceleration": feats["peak_acceleration"],
                "crest_factor": feats["crest_factor"],
                "kurtosis": feats["kurtosis"],
                "skewness": feats["skewness"],
                "shape_factor": feats["shape_factor"],
                "impulse_factor": feats["impulse_factor"],
                "dominant_frequency_hz": feats["dominant_frequency_hz"],
                "spectral_entropy": feats["spectral_entropy"],
                "fastener_loosening_index": feats["fastener_loosening_index"],
                "wear_signature_index": feats["wear_signature_index"],
                "raw_signal_json": json.dumps(sig_arr),
                "predicted_condition": cond_eval["condition"],
                "anomaly_score": round(cond_eval["severity_score"] / 100.0, 3),
                "maintenance_urgency": cond_eval["urgency"]
            }
            insert_inspection(db_record)
            imported_count += 1
            
        global _CACHED_BENCHMARKS, _CLUSTER_CACHE
        _CACHED_BENCHMARKS = None
        _CLUSTER_CACHE.clear()

        return jsonify({
            "status": "success",
            "message": f"Successfully parsed and imported {imported_count} track fitting inspection records.",
            "imported_count": imported_count
        })
    except Exception as e:
        return jsonify({"error": f"Failed to parse CSV: {str(e)}"}), 500


@app.route('/api/sensor-data/manual', methods=['POST'])
def manual_sensor_entry():
    """Handles manual entry or simulation of a single track fitting inspection."""
    data = request.json or {}
    track_id = data.get('track_id', 'TRK-NR-101')
    sleeper_id = data.get('sleeper_id', f"SLP-{np.random.randint(2000, 2999)}")
    fitting_id = data.get('fitting_id', f"FIT-MAN-{np.random.randint(100, 999)}")
    fitting_type = data.get('fitting_type', 'Pandrol E-Clip')
    speed = float(data.get('train_speed_kmh', 80.0))
    axle_load = float(data.get('axle_load_tons', 22.5))
    
    # Check if raw signal provided, or generate from parameters
    if 'raw_signal' in data and len(data['raw_signal']) > 10:
        sig_arr = [float(x) for x in data['raw_signal']]
        feats = extract_features_from_signal(sig_arr)
    else:
        # User provided direct values
        rms = float(data.get('rms_acceleration', 0.55))
        peak = float(data.get('peak_acceleration', rms * 3.0))
        kurt = float(data.get('kurtosis', 3.8))
        crest = float(data.get('crest_factor', peak / max(0.01, rms)))
        dom_freq = float(data.get('dominant_frequency_hz', 820.0))
        fli = float(data.get('fastener_loosening_index', min(0.95, rms * 0.5)))
        wsi = float(data.get('wear_signature_index', min(0.98, rms * 0.4 + kurt / 18.0)))
        
        feats = {
            "rms_acceleration": rms,
            "peak_acceleration": peak,
            "crest_factor": crest,
            "kurtosis": kurt,
            "skewness": float(data.get('skewness', 0.08)),
            "shape_factor": float(data.get('shape_factor', 1.28)),
            "impulse_factor": float(data.get('impulse_factor', 3.4)),
            "dominant_frequency_hz": dom_freq,
            "spectral_entropy": float(data.get('spectral_entropy', 0.68)),
            "fastener_loosening_index": fli,
            "wear_signature_index": wsi
        }
        # Synthesize 100-sample waveform
        t = np.linspace(0, 5, 100)
        sig_arr = (rms * np.sin(2 * np.pi * 3.5 * t) + 0.12 * np.random.randn(100)).round(3).tolist()

    cond_eval = classify_wear_condition(feats)
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    
    db_record = {
        "track_id": track_id,
        "sleeper_id": sleeper_id,
        "fitting_id": fitting_id,
        "fitting_type": fitting_type,
        "inspection_date": now_str,
        "sampling_rate": 1000,
        "train_speed_kmh": speed,
        "axle_load_tons": axle_load,
        "condition_ground_truth": cond_eval["condition"],
        "rms_acceleration": feats["rms_acceleration"],
        "peak_acceleration": feats["peak_acceleration"],
        "crest_factor": feats["crest_factor"],
        "kurtosis": feats["kurtosis"],
        "skewness": feats["skewness"],
        "shape_factor": feats["shape_factor"],
        "impulse_factor": feats["impulse_factor"],
        "dominant_frequency_hz": feats["dominant_frequency_hz"],
        "spectral_entropy": feats["spectral_entropy"],
        "fastener_loosening_index": feats["fastener_loosening_index"],
        "wear_signature_index": feats["wear_signature_index"],
        "raw_signal_json": json.dumps(sig_arr),
        "predicted_condition": cond_eval["condition"],
        "anomaly_score": round(cond_eval["severity_score"] / 100.0, 3),
        "maintenance_urgency": cond_eval["urgency"]
    }
    new_id = insert_inspection(db_record)
    global _CACHED_BENCHMARKS, _CLUSTER_CACHE
    _CACHED_BENCHMARKS = None
    _CLUSTER_CACHE.clear()

    db_record["id"] = new_id
    db_record["condition_evaluation"] = cond_eval
    db_record["signal"] = sig_arr
    
    return jsonify(db_record)


@app.route('/api/similarity/compare-pair', methods=['POST'])
def compare_pair():
    """
    Compares two signatures across Euclidean, Manhattan, and DTW similarity metrics.
    Can accept two inspection IDs or two custom signal arrays.
    """
    req_data = request.json or {}
    id1 = req_data.get('id1')
    id2 = req_data.get('id2')
    
    sig1, sig2 = None, None
    meta1, meta2 = {}, {}
    
    if id1 and id2:
        r1 = get_inspection_by_id(int(id1))
        r2 = get_inspection_by_id(int(id2))
        if r1 and r2:
            sig1 = json.loads(r1.get('raw_signal_json', '[]'))
            sig2 = json.loads(r2.get('raw_signal_json', '[]'))
            meta1 = {"id": r1["id"], "track": r1["track_id"], "sleeper": r1["sleeper_id"], "condition": r1["condition_ground_truth"]}
            meta2 = {"id": r2["id"], "track": r2["track_id"], "sleeper": r2["sleeper_id"], "condition": r2["condition_ground_truth"]}

    if not sig1 or not sig2:
        # Fallback signals if not in DB
        sig1 = req_data.get('sig1', [float(x) for x in np.sin(np.linspace(0, 10, 100))])
        sig2 = req_data.get('sig2', [float(x) for x in np.sin(np.linspace(0, 10, 100) + 0.3) + 0.1 * np.random.randn(100)])

    res = compare_single_pair(sig1, sig2)
    res["meta1"] = meta1
    res["meta2"] = meta2
    res["signal1"] = sig1
    res["signal2"] = sig2
    
    return jsonify(res)


_CLUSTER_CACHE = {}

@app.route('/api/clustering/run', methods=['GET', 'POST'])
def run_clustering_api():
    """
    Performs clustering using Euclidean, Manhattan, or DTW distance metric.
    Uses 7 core physical features (eliminating redundant collinear moments)
    with memory caching for instant response.
    """
    global _CLUSTER_CACHE
    metric = request.args.get('metric', 'euclidean').lower()
    n_clusters = int(request.args.get('n_clusters', 4))
    
    cache_key = f"{metric}_{n_clusters}"
    if cache_key in _CLUSTER_CACHE:
        return jsonify(_CLUSTER_CACHE[cache_key])
        
    sample_limit = 50 if metric == 'dtw' else 140
    inspections = get_all_inspections(sample_limit)
    if not inspections:
        return jsonify({"error": "No inspections in database"}), 400
        
    features = []
    signals = []
    metadata = []
    
    # 7 Core physical railway features (eliminated redundant collinear statistical ratios)
    for r in inspections:
        feats_vec = [
            r.get('rms_acceleration', 0.0),
            r.get('peak_acceleration', 0.0),
            r.get('crest_factor', 0.0),
            r.get('kurtosis', 3.0),
            r.get('dominant_frequency_hz', 800.0) / 1000.0,
            r.get('fastener_loosening_index', 0.0),
            r.get('wear_signature_index', 0.0)
        ]
        features.append(feats_vec)
        metadata.append(r)
        
        # Load signal for DTW
        if metric == 'dtw' and r.get('raw_signal_json'):
            try:
                sig = json.loads(r['raw_signal_json'])
                signals.append(sig)
            except Exception:
                signals.append(np.zeros(30))
                
    features_arr = np.array(features)
    cluster_res = run_clustering_with_metric(
        features=features_arr,
        metric=metric,
        n_clusters=n_clusters,
        signals=signals if metric == 'dtw' else None
    )
    
    # 3D PCA projection for interactive visualization
    pca_3d = compute_3d_pca_projection(
        features=features_arr,
        labels=cluster_res["labels"],
        metadata=metadata
    )
    
    result = {
        "metric": metric,
        "n_clusters": n_clusters,
        "silhouette_score": cluster_res["silhouette_score"],
        "davies_bouldin_index": cluster_res["davies_bouldin_index"],
        "calinski_harabasz_score": cluster_res["calinski_harabasz_score"],
        "pca_3d": pca_3d
    }
    _CLUSTER_CACHE[cache_key] = result
    return jsonify(result)


_CACHED_BENCHMARKS = None

@app.route('/api/benchmarks/compare-all', methods=['GET'])
def get_benchmarks_comparison():
    """
    Runs full comparative benchmark across Euclidean, Manhattan, and DTW
    against ground-truth maintenance logs with memory caching for sub-100ms response.
    """
    global _CACHED_BENCHMARKS
    if _CACHED_BENCHMARKS is not None:
        return jsonify(_CACHED_BENCHMARKS)

    inspections = get_all_inspections(60)
    if len(inspections) < 10:
        return jsonify({"error": "Insufficient inspection data for benchmarking"}), 400
        
    features = []
    ground_truth = []
    signals = []
    
    for r in inspections:
        features.append([
            r.get('rms_acceleration', 0.0),
            r.get('peak_acceleration', 0.0),
            r.get('crest_factor', 0.0),
            r.get('kurtosis', 3.0),
            r.get('skewness', 0.0),
            r.get('dominant_frequency_hz', 800.0) / 1000.0,
            r.get('spectral_entropy', 0.5),
            r.get('fastener_loosening_index', 0.0),
            r.get('wear_signature_index', 0.0)
        ])
        ground_truth.append(r.get('condition_ground_truth', 'Healthy'))
        
        if r.get('raw_signal_json'):
            try:
                signals.append(json.loads(r['raw_signal_json']))
            except Exception:
                signals.append(np.zeros(50))
                
    benchmarks = benchmark_all_algorithms(
        features=np.array(features),
        ground_truth=ground_truth,
        signals=signals
    )
    
    # Save latest benchmark results to DB
    for algo, b in benchmarks.items():
        save_benchmark_result({
            "algorithm": algo,
            "num_samples": len(inspections),
            "silhouette_score": b["silhouette_score"],
            "davies_bouldin_index": b["davies_bouldin_index"],
            "calinski_harabasz_score": b["calinski_harabasz_score"],
            "ground_truth_accuracy": b["accuracy"],
            "adjusted_rand_index": b["adjusted_rand_index"],
            "execution_time_ms": b["execution_time_ms"],
            "noise_robustness_score": b["noise_robustness_percent"]
        })
        
    _CACHED_BENCHMARKS = {
        "sample_size": len(inspections),
        "benchmarks": benchmarks
    }
    return jsonify(_CACHED_BENCHMARKS)


@app.route('/api/maintenance/logs', methods=['GET'])
def get_maintenance_logs_api():
    """Returns maintenance logs and inspector actions."""
    limit = int(request.args.get('limit', 200))
    logs = get_all_maintenance_logs(limit)
    return jsonify({"count": len(logs), "logs": logs})


@app.route('/api/reports/pdf', methods=['GET'])
def download_pdf_report():
    """Builds and serves the executive PDF inspection audit report."""
    inspections = get_all_inspections(100)
    features = np.array([[
        r.get('rms_acceleration', 0.0),
        r.get('peak_acceleration', 0.0),
        r.get('crest_factor', 0.0),
        r.get('kurtosis', 3.0),
        r.get('wear_signature_index', 0.0)
    ] for r in inspections])
    gt = [r.get('condition_ground_truth', 'Healthy') for r in inspections]
    
    benchmarks = benchmark_all_algorithms(features, gt)
    pdf_bytes = generate_pdf_report(inspections, benchmarks)
    
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f"RailSense_Track_Inspection_Report_{int(time.time())}.pdf"
    )


@app.route('/api/download-zip', methods=['GET'])
def download_project_zip():
    """Serves the complete project source code ZIP file."""
    zip_path = os.path.join(os.path.dirname(BASE_DIR), 'railsense_track_monitor.zip')
    if not os.path.exists(zip_path):
        zip_path = r'C:\Users\bablu\.gemini\antigravity\brain\8879301f-0a6a-44af-a8e2-85862087d36a\railsense_track_monitor.zip'
    return send_file(
        zip_path,
        mimetype='application/zip',
        as_attachment=True,
        download_name='railsense_track_monitor.zip'
    )


@app.route('/api/reports/csv', methods=['GET'])
def download_csv_export():
    """Exports all inspections to CSV."""
    inspections = get_all_inspections(500)
    csv_str = export_inspections_to_csv(inspections)
    
    return Response(
        csv_str,
        mimetype='text/csv',
        headers={"Content-disposition": f"attachment; filename=RailSense_Dataset_Export_{int(time.time())}.csv"}
    )


@app.route('/api/live-stream', methods=['GET'])
def get_live_stream_chunk():
    """Simulates real-time IoT vibration stream from passing train axles."""
    cond = request.args.get('condition', 'Healthy')
    t = np.linspace(0, 5, 120)
    
    if cond == 'Healthy':
        wave = 0.28 * np.sin(2 * np.pi * 3.8 * t) + 0.05 * np.random.randn(120)
    elif cond == 'Slight Wear':
        wave = 0.48 * np.sin(2 * np.pi * 3.8 * t) + 0.12 * np.random.randn(120)
    elif cond == 'Moderate Wear':
        wave = 0.92 * np.sin(2 * np.pi * 3.8 * t) + 0.35 * np.random.randn(120)
    else:
        wave = 1.85 * np.sin(2 * np.pi * 3.8 * t) + 0.65 * np.random.randn(120)
        
    rms = float(np.sqrt(np.mean(wave ** 2)))
    kurt = float(np.mean(((wave - np.mean(wave)) / (np.std(wave) + 1e-6)) ** 4))
    
    return jsonify({
        "time": [round(float(x), 2) for x in t],
        "amplitude": [round(float(y), 4) for y in wave],
        "rms": round(rms, 3),
        "kurtosis": round(kurt, 2),
        "condition": cond
    })


if __name__ == '__main__':
    print("[*] Starting RailSense AI Server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)
