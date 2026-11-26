"""
RailSense AI - Similarity Metrics Engine
Implements Euclidean, Manhattan, and Dynamic Time Warping (DTW) distance algorithms,
pairwise distance matrix computation, and warping path alignment for railway vibration signatures.
"""

import numpy as np
import time
from typing import Tuple, List, Dict, Any
from scipy.spatial.distance import cdist


def euclidean_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Computes standard Euclidean (L2) distance between two feature vectors."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return float(np.sqrt(np.sum((u - v) ** 2)))


def manhattan_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Computes Manhattan (L1 / Cityblock) distance between two feature vectors."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return float(np.sum(np.abs(u - v)))


def dtw_distance(s1: np.ndarray, s2: np.ndarray, window: int = None) -> Tuple[float, List[Tuple[int, int]], np.ndarray]:
    """
    Computes Dynamic Time Warping (DTW) distance, optimal alignment path,
    and cumulative cost matrix between two time-series vibration signatures.
    
    Supports Sakoe-Chiba band constraint for computational efficiency and phase stability.
    """
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    n, m = len(s1), len(s2)
    
    # Sakoe-Chiba window constraint (default 15% of length)
    if window is None:
        window = max(abs(n - m) + 1, int(0.20 * max(n, m)))
    else:
        window = max(window, abs(n - m))
        
    cost_matrix = np.full((n + 1, m + 1), np.inf)
    cost_matrix[0, 0] = 0.0
    
    # Fill cumulative cost matrix with window constraint
    for i in range(1, n + 1):
        j_start = max(1, i - window)
        j_end = min(m + 1, i + window + 1)
        for j in range(j_start, j_end):
            cost = abs(s1[i - 1] - s2[j - 1])
            cost_matrix[i, j] = cost + min(
                cost_matrix[i - 1, j],      # Insertion
                cost_matrix[i, j - 1],      # Deletion
                cost_matrix[i - 1, j - 1]   # Match
            )
            
    # Backtrack optimal warping path
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        # Look for minimum among three neighbors
        prev_scores = [
            cost_matrix[i - 1, j - 1],  # diagonal
            cost_matrix[i - 1, j],      # up
            cost_matrix[i, j - 1]       # left
        ]
        best_step = np.argmin(prev_scores)
        if best_step == 0:
            i -= 1
            j -= 1
        elif best_step == 1:
            i -= 1
        else:
            j -= 1
            
    path.reverse()
    
    # Normalized DTW distance by path length
    total_cost = cost_matrix[n, m]
    if np.isinf(total_cost):
        # Fallback if window was too tight
        norm_dist = float(np.mean(np.abs(s1[:min(n, m)] - s2[:min(n, m)])))
    else:
        norm_dist = float(total_cost / max(1, len(path)))
        
    return norm_dist, path, cost_matrix[1:, 1:]


def compute_distance_matrix(features: np.ndarray, metric: str = 'euclidean') -> np.ndarray:
    """
    Computes pairwise distance matrix for N feature vectors.
    Supported metrics: 'euclidean', 'cityblock' (manhattan), or 'dtw'.
    """
    features = np.asarray(features, dtype=float)
    if metric == 'euclidean':
        return cdist(features, features, metric='euclidean')
    elif metric in ('manhattan', 'cityblock'):
        return cdist(features, features, metric='cityblock')
    else:
        raise ValueError(f"Unknown vector metric: {metric}")


def compute_dtw_distance_matrix(signals: List[np.ndarray], window_fraction: float = 0.15) -> np.ndarray:
    """
    Computes pairwise DTW distance matrix across multiple vibration signatures.
    Symmetric matrix optimization: computes N*(N-1)/2 pairs.
    Downsamples high-frequency sequences to ~30 points for ultra-fast, robust matrix execution.
    """
    N = len(signals)
    dist_matrix = np.zeros((N, N), dtype=float)
    
    # Pre-downsample for high-speed pairwise processing
    downsampled = []
    for s in signals:
        arr = np.asarray(s, dtype=float)
        if len(arr) > 30:
            step = max(1, len(arr) // 30)
            downsampled.append(arr[::step])
        else:
            downsampled.append(arr)
            
    for i in range(N):
        s_i = downsampled[i]
        w = max(2, int(window_fraction * len(s_i)))
        for j in range(i + 1, N):
            s_j = downsampled[j]
            d, _, _ = dtw_distance(s_i, s_j, window=w)
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
            
    return dist_matrix


def compare_single_pair(s1: np.ndarray, s2: np.ndarray, fs: float = 1000.0) -> Dict[str, Any]:
    """
    Detailed comparison between two vibration signatures across Euclidean,
    Manhattan, and DTW metrics, including execution timings and warping path.
    """
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    
    # Ensure equal length for vector metrics
    min_len = min(len(s1), len(s2))
    s1_vec = s1[:min_len]
    s2_vec = s2[:min_len]
    
    # 1. Euclidean distance
    t0 = time.perf_counter()
    euc_dist = euclidean_distance(s1_vec, s2_vec)
    t_euc = (time.perf_counter() - t0) * 1000.0
    
    # 2. Manhattan distance
    t0 = time.perf_counter()
    man_dist = manhattan_distance(s1_vec, s2_vec)
    t_man = (time.perf_counter() - t0) * 1000.0
    
    # 3. Dynamic Time Warping (DTW)
    t0 = time.perf_counter()
    dtw_dist_val, path, cost_mat = dtw_distance(s1, s2)
    t_dtw = (time.perf_counter() - t0) * 1000.0
    
    # Downsample path for lightweight frontend visualization
    downsampled_path = path[::max(1, len(path) // 50)]
    
    return {
        "euclidean": {
            "distance": round(euc_dist, 4),
            "normalized_distance": round(euc_dist / (np.sqrt(min_len) + 1e-6), 4),
            "execution_time_ms": round(t_euc, 4)
        },
        "manhattan": {
            "distance": round(man_dist, 4),
            "normalized_distance": round(man_dist / min_len, 4),
            "execution_time_ms": round(t_man, 4)
        },
        "dtw": {
            "distance": round(dtw_dist_val, 4),
            "path_length": len(path),
            "execution_time_ms": round(t_dtw, 4),
            "sample_path": [{"i": p[0], "j": p[1]} for p in downsampled_path]
        }
    }
