"""
RailSense AI - Realistic Vibration Data & Maintenance Log Generator
Generates physics-grounded railway track fitting inspection datasets,
calculates mathematical ground-truth features, and seeds SQLite database & CSV files.
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

from db import init_db, insert_inspection, get_db_connection, DB_PATH

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# Fixed seed for reproducible, mathematically rigorous dataset
np.random.seed(42)
random.seed(42)

TRACK_SECTIONS = [
    {"track_id": "TRK-NR-101", "name": "Delhi-Ambala Main Line (Km 42-45)", "fastener": "Pandrol E-Clip"},
    {"track_id": "TRK-WR-204", "name": "Mumbai-Surat Fast Corridor (Km 118-121)", "fastener": "Vossloh SKL-14"},
    {"track_id": "TRK-SR-308", "name": "Chennai-Bengaluru High-Density Line (Km 88-91)", "fastener": "Fastclip FC-1504"},
    {"track_id": "TRK-ECR-412", "name": "Kolkata-Dhanbad Heavy Haul Route (Km 215-218)", "fastener": "Nabla RN System"}
]

CONDITIONS = ["Healthy", "Slight Wear", "Moderate Wear", "Critical Defect"]

INSPECTORS = [
    "Er. Rajesh Verma (Senior Section Engineer/P-Way)",
    "Insp. S. K. Nambiar (Track Specialist/RDSO)",
    "Er. Sunita Mukherjee (SSE/Permanent Way)",
    "Insp. Amitav Das (Chief Track Inspector)"
]


def generate_vibration_waveform(condition: str, sample_rate: int = 1000, duration: float = 0.5, speed_kmh: float = 80.0):
    """
    Generates physics-accurate rail track vibration time-series.
    Models wheel axle pass pulses, track resonance, fastener chatter, and impact shockwaves.
    """
    n_pts = int(sample_rate * duration)
    t = np.linspace(0, duration, n_pts, endpoint=False)
    
    # Fundamental wheel axle pass frequency (proportional to speed)
    # At 80 km/h (22.2 m/s), sleeper spacing ~ 0.60m -> sleeper passing freq ~ 37 Hz
    sleeper_freq = (speed_kmh / 3.6) / 0.60
    
    # Baseline acoustic / wheel rumble
    base_signal = 0.12 * np.sin(2 * np.pi * sleeper_freq * t) + 0.06 * np.sin(2 * np.pi * sleeper_freq * 2 * t)
    
    if condition == "Healthy":
        # Tight fastener, high natural frequency (950-1100 Hz), high damping, low amplitude
        res_freq = np.random.uniform(950, 1100)
        decay = np.exp(-t * 28.0)
        impact = 0.35 * np.sin(2 * np.pi * res_freq * t) * decay
        noise = np.random.normal(0, 0.04, n_pts)
        signal = base_signal + impact + noise
        
    elif condition == "Slight Wear":
        # Slight loss of clamping force, natural freq drops (700-880 Hz), slightly higher RMS
        res_freq = np.random.uniform(700, 880)
        decay = np.exp(-t * 20.0)
        impact = 0.55 * np.sin(2 * np.pi * res_freq * t) * decay
        sub_harmonic = 0.20 * np.sin(2 * np.pi * (res_freq / 2) * t) * np.exp(-t * 14.0)
        noise = np.random.normal(0, 0.08, n_pts)
        signal = base_signal + impact + sub_harmonic + noise
        
    elif condition == "Moderate Wear":
        # Loose fastener rattles; impact chatter peaks at wheel arrival
        res_freq = np.random.uniform(450, 680)
        decay = np.exp(-t * 12.0)
        impact = 0.95 * np.sin(2 * np.pi * res_freq * t) * decay
        
        # Intermittent chatter / rattle pulses
        chatter = np.zeros(n_pts)
        for pulse_loc in [0.08, 0.22, 0.36]:
            idx = int(pulse_loc * sample_rate)
            if idx < n_pts:
                span = min(50, n_pts - idx)
                chatter[idx:idx+span] += np.random.normal(0, 0.65, span) * np.exp(-np.linspace(0, 3, span))
                
        noise = np.random.normal(0, 0.14, n_pts)
        signal = base_signal * 1.5 + impact + chatter + noise
        
    else:  # Critical Defect
        # Missing clip or fractured bolt; rail lifting and slamming down onto tie plate
        res_freq = np.random.uniform(280, 440)
        decay = np.exp(-t * 7.0)
        impact = 1.90 * np.sin(2 * np.pi * res_freq * t) * decay
        
        # Violent impact shock transients
        shock = np.zeros(n_pts)
        for shock_t in [0.05, 0.18, 0.32, 0.44]:
            idx = int(shock_t * sample_rate)
            if idx < n_pts:
                span = min(75, n_pts - idx)
                shock[idx:idx+span] += np.random.normal(0, 1.4, span) * np.exp(-np.linspace(0, 4, span))
                
        noise = np.random.normal(0, 0.25, n_pts)
        signal = base_signal * 2.0 + impact + shock + noise

    return t, signal


def compute_vibration_features(signal: np.ndarray, sample_rate: int = 1000):
    """
    Computes rigorous time-domain, frequency-domain, and track-fitting wear features.
    """
    N = len(signal)
    abs_signal = np.abs(signal)
    
    # 1. RMS (Root Mean Square) Acceleration (g)
    rms = float(np.sqrt(np.mean(signal ** 2)))
    
    # 2. Peak Acceleration (g)
    peak = float(np.max(abs_signal))
    
    # 3. Crest Factor (Peak / RMS)
    crest_factor = float(peak / (rms + 1e-8))
    
    # 4. Kurtosis (Measure of impact spikes in signal distribution)
    mean_sig = np.mean(signal)
    std_sig = np.std(signal) + 1e-8
    kurtosis_val = float(np.mean(((signal - mean_sig) / std_sig) ** 4))
    
    # 5. Skewness
    skewness_val = float(np.mean(((signal - mean_sig) / std_sig) ** 3))
    
    # 6. Shape Factor (RMS / Mean Absolute Value)
    shape_factor = float(rms / (np.mean(abs_signal) + 1e-8))
    
    # 7. Impulse Factor (Peak / Mean Absolute Value)
    impulse_factor = float(peak / (np.mean(abs_signal) + 1e-8))
    
    # 8. FFT Dominant Frequency (Hz)
    fft_vals = np.abs(np.fft.rfft(signal))
    fft_freqs = np.fft.rfftfreq(N, 1.0 / sample_rate)
    dominant_idx = np.argmax(fft_vals[1:]) + 1  # Skip DC offset
    dominant_freq = float(fft_freqs[dominant_idx])
    
    # 9. Spectral Entropy
    power_spec = (fft_vals ** 2) / (np.sum(fft_vals ** 2) + 1e-8)
    power_spec = power_spec[power_spec > 1e-12]
    spectral_entropy = float(-np.sum(power_spec * np.log2(power_spec)) / np.log2(len(power_spec) + 1))
    
    # 10. Fastener Loosening Index (FLI)
    # Ratio of low/mid-frequency rattle energy (100-500 Hz) to high-frequency clamping resonance (800-1200 Hz)
    band_rattle = np.sum(fft_vals[(fft_freqs >= 100) & (fft_freqs <= 500)])
    band_clamp = np.sum(fft_vals[(fft_freqs >= 800) & (fft_freqs <= 1200)]) + 1e-6
    fli_raw = band_rattle / (band_clamp + band_rattle)
    fastener_loosening_index = float(np.clip(fli_raw * 1.25, 0.05, 0.98))
    
    # 11. Wear Signature Index (WSI)
    # Composite metric combining Crest Factor, Kurtosis, and RMS energy
    wsi = float(np.clip((rms * 0.35 + (kurtosis_val / 12.0) * 0.35 + (crest_factor / 10.0) * 0.30), 0.05, 0.99))
    
    return {
        "rms_acceleration": round(rms, 4),
        "peak_acceleration": round(peak, 4),
        "crest_factor": round(crest_factor, 3),
        "kurtosis": round(kurtosis_val, 3),
        "skewness": round(skewness_val, 3),
        "shape_factor": round(shape_factor, 3),
        "impulse_factor": round(impulse_factor, 3),
        "dominant_frequency_hz": round(dominant_freq, 1),
        "spectral_entropy": round(spectral_entropy, 4),
        "fastener_loosening_index": round(fastener_loosening_index, 3),
        "wear_signature_index": round(wsi, 3)
    }


def seed_database_and_csv(num_samples: int = 140):
    """
    Seeds SQLite database with inspection records, maintenance logs, and creates CSV files.
    """
    print(f"[*] Initializing SQLite database schema at {DB_PATH}...")
    init_db()
    
    conn = get_db_connection()
    cursor = conn.cursor()
    # Clear existing records for fresh deterministic seed
    cursor.execute("DELETE FROM sensor_inspections")
    cursor.execute("DELETE FROM maintenance_logs")
    cursor.execute("DELETE FROM similarity_benchmarks")
    conn.commit()
    conn.close()
    
    inspections_data = []
    maintenance_data = []
    
    base_date = datetime(2026, 10, 1, 9, 30)
    
    # Distribution of conditions: 40% Healthy, 25% Slight Wear, 20% Moderate Wear, 15% Critical Defect
    condition_weights = [0.40, 0.25, 0.20, 0.15]
    
    print(f"[*] Generating {num_samples} physics-based vibration signatures & inspection logs...")
    
    for i in range(1, num_samples + 1):
        track_info = random.choice(TRACK_SECTIONS)
        condition = np.random.choice(CONDITIONS, p=condition_weights)
        
        sleeper_num = random.randint(1001, 1999)
        sleeper_id = f"SLP-{sleeper_num}"
        fitting_id = f"FIT-{track_info['fastener'][:3].upper()}-{sleeper_num}"
        
        inspection_time = base_date + timedelta(days=random.randint(0, 50), hours=random.randint(6, 18), minutes=random.randint(0, 59))
        date_str = inspection_time.strftime("%Y-%m-%d %H:%M:%S")
        
        speed = round(random.uniform(65.0, 110.0), 1)
        axle_load = round(random.uniform(18.5, 25.0), 1)
        
        # Generate vibration waveform
        t, waveform = generate_vibration_waveform(condition, sample_rate=1000, duration=0.5, speed_kmh=speed)
        
        # Calculate features
        features = compute_vibration_features(waveform, sample_rate=1000)
        
        # Downsampled signal for lightweight JSON storage and frontend rendering (100 points)
        downsampled_signal = [round(float(v), 4) for v in waveform[::5]]
        
        # Predicted condition and anomaly score based on wear index & FLI
        wsi = features["wear_signature_index"]
        fli = features["fastener_loosening_index"]
        
        if condition == "Healthy":
            urgency = "Normal"
            pred_cond = "Healthy"
            anomaly_score = round(float(wsi * 0.25 + fli * 0.2), 3)
            torque_nm = round(random.uniform(165.0, 195.0), 1)
            toe_load = round(random.uniform(17.5, 21.0), 1)
            pad_thick = round(random.uniform(8.5, 9.5), 1)
            visual_rating = "Grade 1 - Sound"
            action_taken = "Routine inspection passed; clamping torque within standard nominal limits."
        elif condition == "Slight Wear":
            urgency = "Schedule Next Cycle"
            pred_cond = "Slight Wear"
            anomaly_score = round(float(0.30 + wsi * 0.35 + fli * 0.2), 3)
            torque_nm = round(random.uniform(120.0, 150.0), 1)
            toe_load = round(random.uniform(12.0, 15.5), 1)
            pad_thick = round(random.uniform(6.8, 8.2), 1)
            visual_rating = "Grade 2 - Minor Wear"
            action_taken = "Surface wear noted on elastic clip toe; retightened to specified torque."
        elif condition == "Moderate Wear":
            urgency = "Replace Within 24-48h"
            pred_cond = "Moderate Wear"
            anomaly_score = round(float(0.60 + wsi * 0.25 + fli * 0.15), 3)
            torque_nm = round(random.uniform(60.0, 95.0), 1)
            toe_load = round(random.uniform(6.0, 9.8), 1)
            pad_thick = round(random.uniform(4.5, 6.2), 1)
            visual_rating = "Grade 3 - Loose"
            action_taken = "Excessive play detected in rail seat; grooved rubber pad worn; scheduled clip & pad replacement."
        else:  # Critical Defect
            urgency = "Immediate Speed Restriction & Replacement"
            pred_cond = "Critical Defect"
            anomaly_score = round(float(0.85 + wsi * 0.12), 3)
            torque_nm = round(random.uniform(15.0, 38.0), 1)
            toe_load = round(random.uniform(1.2, 3.8), 1)
            pad_thick = round(random.uniform(2.1, 3.8), 1)
            visual_rating = "Grade 4 - Fractured/Missing"
            action_taken = "CRITICAL ALERT: Fastener fractured/displaced; 30 km/h caution order issued; emergency repair team dispatched."

        # Insert to DB
        db_record = {
            "track_id": track_info["track_id"],
            "sleeper_id": sleeper_id,
            "fitting_id": fitting_id,
            "fitting_type": track_info["fastener"],
            "inspection_date": date_str,
            "sampling_rate": 1000,
            "train_speed_kmh": speed,
            "axle_load_tons": axle_load,
            "condition_ground_truth": condition,
            "rms_acceleration": features["rms_acceleration"],
            "peak_acceleration": features["peak_acceleration"],
            "crest_factor": features["crest_factor"],
            "kurtosis": features["kurtosis"],
            "skewness": features["skewness"],
            "shape_factor": features["shape_factor"],
            "impulse_factor": features["impulse_factor"],
            "dominant_frequency_hz": features["dominant_frequency_hz"],
            "spectral_entropy": features["spectral_entropy"],
            "fastener_loosening_index": features["fastener_loosening_index"],
            "wear_signature_index": features["wear_signature_index"],
            "raw_signal_json": json.dumps(downsampled_signal),
            "predicted_condition": pred_cond,
            "anomaly_score": anomaly_score,
            "maintenance_urgency": urgency
        }
        
        insp_id = insert_inspection(db_record)
        
        # Build maintenance log
        m_log = {
            "inspection_id": insp_id,
            "track_id": track_info["track_id"],
            "sleeper_id": sleeper_id,
            "fitting_id": fitting_id,
            "log_date": date_str,
            "inspector_name": random.choice(INSPECTORS),
            "clamping_torque_nm": torque_nm,
            "toe_load_kn": toe_load,
            "pad_thickness_mm": pad_thick,
            "visual_rating": visual_rating,
            "maintenance_action_taken": action_taken,
            "status": "Verified"
        }
        
        conn = get_db_connection()
        c = conn.cursor()
        c.execute('''
        INSERT INTO maintenance_logs (
            inspection_id, track_id, sleeper_id, fitting_id, log_date,
            inspector_name, clamping_torque_nm, toe_load_kn, pad_thickness_mm,
            visual_rating, maintenance_action_taken, status
        ) VALUES (
            :inspection_id, :track_id, :sleeper_id, :fitting_id, :log_date,
            :inspector_name, :clamping_torque_nm, :toe_load_kn, :pad_thickness_mm,
            :visual_rating, :maintenance_action_taken, :status
        )
        ''', m_log)
        conn.commit()
        conn.close()
        
        inspections_data.append(db_record)
        maintenance_data.append(m_log)

    # Save to CSV files for user download and export
    df_inspections = pd.DataFrame(inspections_data)
    # Exclude bulky raw json from main CSV for readability, provide waveform summary
    df_csv_export = df_inspections.drop(columns=["raw_signal_json"])
    csv_inspections_path = os.path.join(DATA_DIR, 'track_vibration_signatures.csv')
    df_csv_export.to_csv(csv_inspections_path, index=False)
    print(f"[+] Saved {len(df_csv_export)} inspections to {csv_inspections_path}")

    df_maintenance = pd.DataFrame(maintenance_data)
    csv_maint_path = os.path.join(DATA_DIR, 'maintenance_logs.csv')
    df_maintenance.to_csv(csv_maint_path, index=False)
    print(f"[+] Saved {len(df_maintenance)} maintenance logs to {csv_maint_path}")

    # Generate canonical baseline templates for each condition
    templates = []
    for cond in CONDITIONS:
        t, wave = generate_vibration_waveform(cond, sample_rate=1000, duration=0.5, speed_kmh=80.0)
        feats = compute_vibration_features(wave, sample_rate=1000)
        feats["condition"] = cond
        feats["description"] = f"Reference standard profile for track fitting {cond}"
        feats["signature_points"] = json.dumps([round(float(v), 4) for v in wave[::5]])
        templates.append(feats)
        
    df_templates = pd.DataFrame(templates)
    templates_path = os.path.join(DATA_DIR, 'baseline_templates.csv')
    df_templates.to_csv(templates_path, index=False)
    print(f"[+] Saved baseline condition templates to {templates_path}")
    print("[*] Database and CSV seeding completed successfully!")


if __name__ == "__main__":
    seed_database_and_csv()
