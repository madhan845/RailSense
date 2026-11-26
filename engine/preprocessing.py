"""
RailSense AI - Signal Preprocessing Module
Implements Butterworth filtering, baseline detrending, windowing, and normalization
for railway track vibration sensor signals.
"""

import numpy as np
from scipy import signal


def detrend_signal(data: np.ndarray) -> np.ndarray:
    """Removes linear trend and zero-centers the vibration acceleration signal."""
    return signal.detrend(data, type='linear')


def butterworth_bandpass_filter(data: np.ndarray, lowcut: float = 10.0, highcut: float = 450.0, 
                                fs: float = 1000.0, order: int = 4) -> np.ndarray:
    """
    Applies a zero-phase Butterworth bandpass filter.
    Standard ISO 10816-3 / RDSO track vibration guidelines isolate structural 
    vibrations from DC drift and ultra-high frequency measurement noise.
    """
    nyq = 0.5 * fs
    low = max(0.001, lowcut / nyq)
    high = min(0.999, highcut / nyq)
    
    if low >= high:
        low = 0.01
        high = 0.95
        
    b, a = signal.butter(order, [low, high], btype='bandpass')
    # Use filtfilt for zero phase distortion
    filtered = signal.filtfilt(b, a, data)
    return filtered


def apply_window(data: np.ndarray, window_type: str = 'hann') -> np.ndarray:
    """Applies a tapering window function to reduce spectral leakage."""
    if window_type == 'hann':
        w = signal.windows.hann(len(data))
    elif window_type == 'hamming':
        w = signal.windows.hamming(len(data))
    elif window_type == 'blackman':
        w = signal.windows.blackman(len(data))
    else:
        w = np.ones(len(data))
    return data * w


def normalize_signal(data: np.ndarray, method: str = 'standard') -> np.ndarray:
    """Normalizes the vibration signal."""
    if method == 'standard':
        std = np.std(data)
        if std == 0:
            return data - np.mean(data)
        return (data - np.mean(data)) / std
    elif method == 'minmax':
        ptp = np.ptp(data)
        if ptp == 0:
            return np.zeros_like(data)
        return 2.0 * (data - np.min(data)) / ptp - 1.0
    elif method == 'energy':
        energy = np.sqrt(np.sum(data ** 2))
        if energy == 0:
            return data
        return data / energy
    return data


def preprocess_vibration_signal(raw_data: np.ndarray, fs: float = 1000.0,
                                lowcut: float = 10.0, highcut: float = 450.0) -> np.ndarray:
    """Complete preprocessing pipeline for raw sensor vibration time-series."""
    data = np.asarray(raw_data, dtype=float)
    # 1. Remove DC drift
    detrended = detrend_signal(data)
    # 2. Bandpass filtering
    filtered = butterworth_bandpass_filter(detrended, lowcut=lowcut, highcut=highcut, fs=fs)
    return filtered
