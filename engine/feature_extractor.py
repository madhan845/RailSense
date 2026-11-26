"""
RailSense AI - Feature Extraction Module
Extracts 14 statistical, frequency, and wear-signature domain features
from track-fitting inspection sensor vibration data.
"""

import numpy as np
from typing import Dict, Any, List
from scipy import signal as sp_signal

FEATURE_NAMES = [
    "rms_acceleration",
    "peak_acceleration",
    "crest_factor",
    "kurtosis",
    "skewness",
    "shape_factor",
    "impulse_factor",
    "dominant_frequency_hz",
    "spectral_entropy",
    "fastener_loosening_index",
    "wear_signature_index"
]


def extract_features_from_signal(sig: np.ndarray, fs: float = 1000.0) -> Dict[str, float]:
    """
    Computes rigorous time-domain, frequency-domain, and track-fitting wear features.
    """
    sig = np.asarray(sig, dtype=float)
    N = len(sig)
    abs_sig = np.abs(sig)
    
    # 1. RMS Acceleration (g or m/s²)
    rms = float(np.sqrt(np.mean(sig ** 2)))
    
    # 2. Peak Acceleration
    peak = float(np.max(abs_sig))
    
    # 3. Peak-to-Peak Amplitude
    p2p = float(np.max(sig) - np.min(sig))
    
    # 4. Crest Factor
    crest_factor = float(peak / (rms + 1e-8))
    
    # 5. Kurtosis (4th standardized moment)
    mean_sig = np.mean(sig)
    std_sig = np.std(sig) + 1e-8
    kurtosis_val = float(np.mean(((sig - mean_sig) / std_sig) ** 4))
    
    # 6. Skewness (3rd standardized moment)
    skewness_val = float(np.mean(((sig - mean_sig) / std_sig) ** 3))
    
    # 7. Shape Factor (RMS / Mean Absolute Value)
    mean_abs = float(np.mean(abs_sig)) + 1e-8
    shape_factor = float(rms / mean_abs)
    
    # 8. Impulse Factor (Peak / Mean Absolute Value)
    impulse_factor = float(peak / mean_abs)
    
    # 9. Margin Factor (Peak / Square of Mean Square-Root)
    mean_sqrt = float(np.mean(np.sqrt(abs_sig))) ** 2 + 1e-8
    margin_factor = float(peak / mean_sqrt)
    
    # 10. FFT & Frequency Spectrum Analysis
    fft_vals = np.abs(np.fft.rfft(sig))
    fft_freqs = np.fft.rfftfreq(N, 1.0 / fs)
    
    # Dominant Peak Frequency
    if len(fft_vals) > 1:
        dominant_idx = np.argmax(fft_vals[1:]) + 1
        dominant_freq = float(fft_freqs[dominant_idx])
    else:
        dominant_freq = 0.0
        
    # Spectral Centroid
    spectral_centroid = float(np.sum(fft_freqs * fft_vals) / (np.sum(fft_vals) + 1e-8))
    
    # 11. Spectral Entropy
    power_spec = (fft_vals ** 2) / (np.sum(fft_vals ** 2) + 1e-8)
    power_spec = power_spec[power_spec > 1e-12]
    spectral_entropy = float(-np.sum(power_spec * np.log2(power_spec)) / (np.log2(len(power_spec) + 1) + 1e-8))
    
    # 12. Frequency Band Energies
    band_low = float(np.sum(fft_vals[(fft_freqs >= 10) & (fft_freqs < 100)]))
    band_mid = float(np.sum(fft_vals[(fft_freqs >= 100) & (fft_freqs <= 500)]))
    band_high = float(np.sum(fft_vals[(fft_freqs > 500) & (fft_freqs <= 1200)]))
    total_energy = band_low + band_mid + band_high + 1e-8
    
    # 13. Fastener Loosening Index (FLI)
    # Ratio of loose impact chatter (100-500 Hz) to rigid clamping resonance (800-1200 Hz)
    band_clamp = np.sum(fft_vals[(fft_freqs >= 800) & (fft_freqs <= 1200)]) + 1e-6
    fli_raw = band_mid / (band_clamp + band_mid)
    fastener_loosening_index = float(np.clip(fli_raw * 1.25, 0.05, 0.98))
    
    # 14. Wear Signature Index (WSI)
    # Normalized composite metric for track fitting degradation
    wsi = float(np.clip((rms * 0.35 + (kurtosis_val / 12.0) * 0.35 + (crest_factor / 10.0) * 0.30), 0.05, 0.99))
    
    return {
        "rms_acceleration": round(rms, 4),
        "peak_acceleration": round(peak, 4),
        "peak_to_peak": round(p2p, 4),
        "crest_factor": round(crest_factor, 3),
        "kurtosis": round(kurtosis_val, 3),
        "skewness": round(skewness_val, 3),
        "shape_factor": round(shape_factor, 3),
        "impulse_factor": round(impulse_factor, 3),
        "margin_factor": round(margin_factor, 3),
        "dominant_frequency_hz": round(dominant_freq, 1),
        "spectral_centroid_hz": round(spectral_centroid, 1),
        "spectral_entropy": round(spectral_entropy, 4),
        "low_band_energy_ratio": round(band_low / total_energy, 4),
        "mid_band_energy_ratio": round(band_mid / total_energy, 4),
        "high_band_energy_ratio": round(band_high / total_energy, 4),
        "fastener_loosening_index": round(fastener_loosening_index, 3),
        "wear_signature_index": round(wsi, 3)
    }


def classify_wear_condition(features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluates condition classification and maintenance protocol based on
    wear signature index, fastener loosening index, and RMS acceleration.
    """
    wsi = features.get("wear_signature_index", 0.0)
    fli = features.get("fastener_loosening_index", 0.0)
    rms = features.get("rms_acceleration", 0.0)
    kurt = features.get("kurtosis", 3.0)
    
    # Comprehensive railway track fitting classification rules
    if wsi >= 0.78 or fli >= 0.80 or rms >= 1.40 or kurt >= 8.5:
        condition = "Critical Defect"
        urgency = "Immediate Speed Restriction & Replacement"
        action = "Issue 30 km/h caution order; dispatch P-Way gang for emergency fastening replacement."
        health_status = "Critical"
        severity_score = min(100.0, 75.0 + wsi * 25.0)
    elif wsi >= 0.52 or fli >= 0.52 or rms >= 0.72 or kurt >= 4.8:
        condition = "Moderate Wear"
        urgency = "Replace Within 24-48h"
        action = "Schedule renewal of elastic rail clip and grooved rubber sole pad within next maintenance block."
        health_status = "Warning"
        severity_score = min(74.9, 50.0 + wsi * 25.0)
    elif wsi >= 0.28 or fli >= 0.25 or rms >= 0.40 or kurt >= 3.4:
        condition = "Slight Wear"
        urgency = "Schedule Next Cycle"
        action = "Check toe load with mechanical torque wrench; retighten clip to standard 180 Nm at next inspection."
        health_status = "Moderate"
        severity_score = min(49.9, 25.0 + wsi * 25.0)
    else:
        condition = "Healthy"
        urgency = "Normal"
        action = "Fastening clip and pad sound; no immediate maintenance intervention required."
        health_status = "Healthy"
        severity_score = max(5.0, wsi * 25.0)
        
    return {
        "condition": condition,
        "health_status": health_status,
        "urgency": urgency,
        "recommended_action": action,
        "severity_score": round(severity_score, 1)
    }
