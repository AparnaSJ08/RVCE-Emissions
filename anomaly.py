import io
import requests
import numpy as np
from sklearn.ensemble import IsolationForest


def download_npy(url: str, timeout: int = 60) -> np.ndarray:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    arr = np.load(io.BytesIO(resp.content))
    # ensure float32 2D
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        # try to flatten to 2D
        arr = arr.reshape((arr.shape[0], -1))
    return arr


def safe_flatten(arr: np.ndarray) -> np.ndarray:
    flat = arr.reshape(-1)
    valid_mask = np.isfinite(flat)
    return flat, valid_mask


def analyze_anomalies_from_url(npy_url: str, contamination: float = 0.05):
    lst_array = download_npy(npy_url)
    return analyze_anomalies(lst_array, contamination=contamination)


def analyze_anomalies(lst_array: np.ndarray, contamination: float = 0.05):
    """
    Input: 2D array (float) with NaNs for invalid pixels.
    Returns: lst_array (unchanged) and anomaly_indices (1D integer indices into flattened array)
    """
    # Replace extreme invalids with NaN, ensure float
    lst = lst_array.astype(np.float32, copy=False)

    flat, valid_mask = safe_flatten(lst)
    if valid_mask.sum() == 0:
        return lst, np.array([], dtype=int)

    flat_valid = flat[valid_mask].reshape(-1, 1)

    # If too few samples for IsolationForest, reduce n_estimators
    n_samples = flat_valid.shape[0]
    n_est = 200 if n_samples > 100 else max(20, int(n_samples/2))

    clf = IsolationForest(contamination=contamination, n_estimators=n_est, random_state=42)
    try:
        clf.fit(flat_valid)
    except Exception:
        # fallback: no anomalies
        return lst, np.array([], dtype=int)

    is_outlier = clf.predict(flat_valid) == -1
    anomaly_positions = np.where(valid_mask)[0][is_outlier]

    return lst, anomaly_positions


def calculate_emission_score(lst_array: np.ndarray, anomaly_indices: np.ndarray):
    flat = lst_array.reshape(-1)
    valid = flat[np.isfinite(flat)]
    if valid.size == 0 or anomaly_indices.size == 0:
        return 0.0

    anomaly_values = flat[anomaly_indices]
    anomaly_values = anomaly_values[np.isfinite(anomaly_values)]
    if anomaly_values.size == 0:
        return 0.0

    temp_range = valid.max() - valid.min()
    if temp_range == 0:
        return 0.0

    mean_temp = valid.mean()
    severity = np.clip((anomaly_values.mean() - mean_temp) / temp_range, 0, 1)
    density = anomaly_values.size / valid.size

    score = (0.7 * severity + 0.3 * density) * 100
    return round(float(score), 2)


def compute_basic_stats(lst_array: np.ndarray):
    flat = lst_array.reshape(-1)
    valid = flat[np.isfinite(flat)]
    if valid.size == 0:
        return {"mean": np.nan, "max": np.nan, "min": np.nan}
    return {"mean": float(np.mean(valid)), "max": float(np.max(valid)), "min": float(np.min(valid))}
