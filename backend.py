from __future__ import annotations

from io import BytesIO
from typing import Any
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException
from scipy.spatial import cKDTree
from sklearn.metrics import silhouette_score
from xlrd import XLRDError  # type: ignore[reportMissingModuleSource]


TIMESTAMP_COLUMN = "Datetime_start"
FEATURES = [
    "PM2.5 (ug/m3)",
    "PM10 (ug/m3)",
    "PM1 (ug/m3)",
    "CO2 (ppm)",
    "Temperature (Celsius)",
    "Temperature (Fahrenheit)",
    "Humidity (%)",
    "AQI US",
    "AQI CN",
]


class DatasetError(ValueError):
    """Raised when an uploaded dataset cannot be used for this analysis."""


def excel_sheet_names(contents: bytes) -> list[str]:
    try:
        with pd.ExcelFile(BytesIO(contents)) as workbook:
            return workbook.sheet_names
    except (
        BadZipFile,
        ImportError,
        InvalidFileException,
        OSError,
        ValueError,
        XLRDError,
    ) as error:
        raise DatasetError(f"Workbook Excel tidak dapat dibaca: {error}") from error


def read_dataset(
    contents: bytes, filename: str, sheet_names: list[str] | None = None
) -> pd.DataFrame:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix not in {"csv", "xlsx", "xls"}:
        raise DatasetError("Format file harus berupa Excel (.xlsx/.xls) atau CSV.")

    try:
        if suffix == "csv":
            frame = pd.read_csv(BytesIO(contents))
        else:
            if not sheet_names:
                raise DatasetError("Pilih setidaknya satu sheet Excel.")
            sheets = [
                pd.read_excel(BytesIO(contents), sheet_name=sheet_name)
                for sheet_name in sheet_names
            ]
            frame = (
                pd.concat(sheets, ignore_index=True) if len(sheets) > 1 else sheets[0]
            )
    except (
        BadZipFile,
        ImportError,
        InvalidFileException,
        OSError,
        ValueError,
        XLRDError,
    ) as error:
        raise DatasetError(f"File dataset tidak dapat dibaca: {error}") from error

    frame.columns = frame.columns.astype(str).str.strip()
    return frame


def preprocess_dataset(raw: pd.DataFrame) -> dict[str, Any]:
    frame = raw.copy()
    frame.columns = frame.columns.astype(str).str.strip()

    missing = [name for name in [TIMESTAMP_COLUMN, *FEATURES] if name not in frame]
    if missing:
        raise DatasetError("Kolom wajib tidak ditemukan: " + ", ".join(missing))

    rows_before = len(frame)
    frame[TIMESTAMP_COLUMN] = pd.to_datetime(
        frame[TIMESTAMP_COLUMN], errors="coerce"
    )
    frame = frame.dropna(subset=[TIMESTAMP_COLUMN])
    rows_with_dates = len(frame)
    frame = frame.sort_values(TIMESTAMP_COLUMN)
    frame = frame.drop_duplicates(subset=[TIMESTAMP_COLUMN], keep="first")
    frame = frame.reset_index(drop=True)
    rows_after_deduplication = len(frame)

    numeric = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    valid_mask = numeric.notna().all(axis=1)
    valid = frame.loc[valid_mask].copy().reset_index(drop=True)
    values = numeric.loc[valid_mask].to_numpy(dtype=np.float64)

    if len(values) == 0:
        raise DatasetError(
            "Tidak ada baris valid setelah timestamp dan sembilan fitur diperiksa."
        )

    mean = np.mean(values, axis=0)
    standard_deviation = np.std(values, axis=0)
    standard_deviation[standard_deviation == 0] = 1.0
    standardized = (values - mean) / standard_deviation

    return {
        "raw": raw,
        "cleaned": frame,
        "valid": valid,
        "values": values,
        "standardized": standardized,
        "mean": mean,
        "standard_deviation": standard_deviation,
        "rows_before": rows_before,
        "rows_with_dates": rows_with_dates,
        "rows_after_deduplication": rows_after_deduplication,
        "rows_valid": len(valid),
    }


def dbscan(data: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps harus berupa angka lebih besar dari 0.")
    if min_samples < 1:
        raise ValueError("min_samples harus bilangan bulat minimal 1.")
    if data.ndim != 2 or len(data) == 0 or not np.isfinite(data).all():
        raise ValueError("Data DBSCAN harus berupa matriks numerik valid.")

    tree = cKDTree(data)
    neighbor_counts = tree.query_ball_point(
        data, eps, p=2, return_length=True
    )
    labels = np.full(len(data), -2, dtype=int)
    cluster = 0

    for index in range(len(data)):
        if labels[index] != -2:
            continue

        if neighbor_counts[index] < min_samples:
            labels[index] = -1
            continue

        labels[index] = cluster
        queue = list(tree.query_ball_point(data[index], eps, p=2))
        queued = set(queue)
        position = 0

        while position < len(queue):
            point = queue[position]
            if labels[point] == -1:
                labels[point] = cluster
            elif labels[point] == -2:
                labels[point] = cluster
                if neighbor_counts[point] >= min_samples:
                    neighbors = tree.query_ball_point(data[point], eps, p=2)
                    for neighbor in neighbors:
                        if neighbor not in queued:
                            queue.append(neighbor)
                            queued.add(neighbor)
            position += 1

        cluster += 1

    return labels


def evaluate_dbscan(
    data: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    cluster_labels = sorted(int(label) for label in np.unique(labels) if label != -1)
    noise_count = int(np.count_nonzero(labels == -1))
    cluster_counts = {
        label: int(np.count_nonzero(labels == label)) for label in cluster_labels
    }
    valid = labels != -1
    valid_labels = labels[valid]
    silhouette: float | None = None

    if len(np.unique(valid_labels)) >= 2 and len(valid_labels) > len(
        np.unique(valid_labels)
    ):
        silhouette = float(
            silhouette_score(
                data[valid],
                valid_labels,
                sample_size=min(3000, int(np.count_nonzero(valid))),
                random_state=42,
            )
        )

    return {
        "cluster_count": len(cluster_labels),
        "noise_count": noise_count,
        "noise_percent": noise_count / len(labels) * 100,
        "cluster_counts": cluster_counts,
        "silhouette": silhouette,
    }


def train_som(
    data: np.ndarray,
    grid_size: int,
    epochs: int = 5,
    learning_rate_initial: float = 0.5,
    random_state: int = 42,
) -> np.ndarray:
    if grid_size < 2:
        raise ValueError("Ukuran grid SOM minimal 2.")
    if len(data) < grid_size * grid_size:
        raise ValueError(
            f"SOM grid {grid_size}x{grid_size} memerlukan minimal "
            f"{grid_size * grid_size} baris valid."
        )

    random = np.random.RandomState(random_state)
    indices = random.choice(
        len(data), size=(grid_size, grid_size), replace=False
    )
    weights = data[indices].copy()
    rows, columns = np.indices((grid_size, grid_size))
    radius_initial = grid_size / 2

    for epoch in range(epochs):
        learning_rate = learning_rate_initial * (1 - epoch / epochs)
        radius = max(0.5, radius_initial * (1 - epoch / epochs))
        for sample_index in random.permutation(len(data)):
            sample = data[sample_index]
            distances = np.sqrt(np.sum((weights - sample) ** 2, axis=2))
            bmu = np.unravel_index(np.argmin(distances), distances.shape)
            grid_distances = np.sqrt(
                (rows - bmu[0]) ** 2 + (columns - bmu[1]) ** 2
            )
            influence = np.exp(-(grid_distances**2) / (2 * radius**2))
            weights += (
                learning_rate
                * influence[:, :, np.newaxis]
                * (sample - weights)
            )

    return weights


def assign_bmus(
    data: np.ndarray, weights: np.ndarray, chunk_size: int = 4096
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid_size = weights.shape[0]
    flat_weights = weights.reshape(-1, weights.shape[-1])
    bmu_indices = np.empty((len(data), 2), dtype=int)
    quantization_errors = np.empty(len(data), dtype=np.float64)
    topographic_errors = np.empty(len(data), dtype=bool)

    for start in range(0, len(data), chunk_size):
        end = min(start + chunk_size, len(data))
        chunk = data[start:end]
        differences = chunk[:, np.newaxis, :] - flat_weights[np.newaxis, :, :]
        squared_distances = np.einsum("bnd,bnd->bn", differences, differences)
        nearest = np.argsort(squared_distances, axis=1)[:, :2]
        first = nearest[:, 0]
        second = nearest[:, 1]
        bmu_indices[start:end, 0] = first // grid_size
        bmu_indices[start:end, 1] = first % grid_size
        quantization_errors[start:end] = np.sqrt(
            squared_distances[np.arange(len(chunk)), first]
        )
        topographic_errors[start:end] = (
            np.abs(first // grid_size - second // grid_size)
            + np.abs(first % grid_size - second % grid_size)
            > 1
        )

    return bmu_indices, quantization_errors, topographic_errors


def u_matrix(weights: np.ndarray) -> np.ndarray:
    grid_size = weights.shape[0]
    matrix = np.zeros((grid_size, grid_size), dtype=np.float64)
    for row in range(grid_size):
        for column in range(grid_size):
            neighbors = []
            if row > 0:
                neighbors.append(np.linalg.norm(weights[row, column] - weights[row - 1, column]))
            if row < grid_size - 1:
                neighbors.append(np.linalg.norm(weights[row, column] - weights[row + 1, column]))
            if column > 0:
                neighbors.append(np.linalg.norm(weights[row, column] - weights[row, column - 1]))
            if column < grid_size - 1:
                neighbors.append(np.linalg.norm(weights[row, column] - weights[row, column + 1]))
            matrix[row, column] = np.mean(neighbors)
    return matrix


def som_metrics(data: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    bmus, qe, topographic_errors = assign_bmus(data, weights)
    threshold_95, threshold_98 = np.percentile(qe, [95, 98])
    hit_map = np.zeros(weights.shape[:2], dtype=int)
    np.add.at(hit_map, (bmus[:, 0], bmus[:, 1]), 1)

    return {
        "weights": weights,
        "bmus": bmus,
        "qe": qe,
        "mean_qe": float(np.mean(qe)),
        "threshold_95": float(threshold_95),
        "threshold_98": float(threshold_98),
        "anomalies_95": int(np.count_nonzero(qe > threshold_95)),
        "anomalies_98": int(np.count_nonzero(qe > threshold_98)),
        "topographic_error": float(np.mean(topographic_errors)),
        "hit_map": hit_map,
        "u_matrix": u_matrix(weights),
    }


def run_som_analysis(data: np.ndarray) -> dict[str, Any]:
    primary_weights = train_som(data, grid_size=5)
    primary = som_metrics(data, primary_weights)
    comparison_weights = train_som(data, grid_size=10)
    comparison = som_metrics(data, comparison_weights)
    return {"primary": primary, "comparison": comparison}


def check_manual_observation(
    standardized_observation: np.ndarray,
    standardized_data: np.ndarray,
    labels: np.ndarray,
    eps: float,
    min_samples: int,
    som_weights: np.ndarray,
    threshold_95: float,
    threshold_98: float,
) -> dict[str, Any]:
    tree = cKDTree(standardized_data)
    neighbor_counts = tree.query_ball_point(
        standardized_data, eps, p=2, return_length=True
    )
    core_indices = np.flatnonzero((neighbor_counts >= min_samples) & (labels != -1))

    if len(core_indices) == 0:
        cluster = -1
    else:
        core_tree = cKDTree(standardized_data[core_indices])
        distance, core_position = core_tree.query(standardized_observation)
        cluster = (
            int(labels[core_indices[core_position]]) if distance <= eps else -1
        )

    bmus, qe_values, _ = assign_bmus(
        standardized_observation.reshape(1, -1), som_weights
    )
    bmu = bmus[0]
    qe = float(qe_values[0])

    return {
        "cluster": cluster,
        "bmu": (int(bmu[0]), int(bmu[1])),
        "qe": qe,
        "threshold_95": threshold_95,
        "threshold_98": threshold_98,
        "status": (
            "Kandidat anomali dengan QE lebih tinggi (melewati P98)"
            if qe > threshold_98
            else "Kandidat anomali (melewati P95)"
            if qe > threshold_95
            else "Tidak melewati ambang P95"
        ),
    }
