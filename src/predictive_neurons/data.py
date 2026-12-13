"""Load Mouse 3 FRP neural activity, stimulus directions, and neuron subsets."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig

# Externally selected 25-neuron subset from JadBio (for comparison only).
JADBIO_NEURONS: tuple[str, ...] = (
    "5721", "5898", "5274", "4380", "2227", "4694", "4475", "5600",
    "2275", "4698", "3411", "4981", "4451", "4903", "5020", "4724",
    "5825", "2600", "4933", "4845", "2332", "5639", "8856", "6059",
    "5705",
)

N_DIRECTIONS = 16
ANGLE_STEP_DEG = 22.5


@dataclass(frozen=True)
class Dataset:
    """Firing-rate matrix and stimulus labels for one neuron population."""

    X: np.ndarray          # (n_segments, n_neurons) float32
    y: np.ndarray          # (n_segments,) int64 in 0..15
    neuron_ids: list[str]  # length n_neurons
    block_ids: np.ndarray  # (n_segments,) int64 in 0..239


def angles_to_classes(angles: np.ndarray) -> np.ndarray:
    """Map stimulus angles in degrees (0..337.5) to class indices 0..15."""
    flat = np.asarray(angles, dtype=np.float64).ravel()
    return (np.floor((flat + ANGLE_STEP_DEG / 2.0) / ANGLE_STEP_DEG).astype(np.int64)) % N_DIRECTIONS


def load_v1_l234_ids(root: Path) -> list[str]:
    """Return sorted neuron IDs for Mouse 3 V1 layers 2, 3, and 4."""
    base = root / "Data" / "neurons" / "exclusion_by_area_layer"
    frames = [
        pd.read_csv(base / f"mouse24617_stimuli_neurons_exclusionV1_L{layer}.csv")
        for layer in ("2", "3", "4")
    ]
    ids = pd.concat(frames, ignore_index=True)["neuronID"].astype(str).unique().tolist()
    return sorted(ids)


def load_rop_ids(root: Path) -> set[str]:
    """Return neuron IDs with reliable orientation preference (Mouse 3)."""
    path = root / "Data" / "neurons" / "reliably_tuned" / "m3_reliably_tuned_neurons.pickle"
    with path.open("rb") as fh:
        raw = pickle.load(fh)
    return {str(n) for n in raw}


def load_dataset(cfg: DataConfig) -> Dataset:
    """Load FRPs, stimulus direction classes, and requested neuron subset."""
    root = Path(cfg.root)
    frp_path = root / "frps" / "mouse3_stimuli_frps.feather"
    angle_path = root / "Data" / "angles" / "monet_m24617_tolias_angle_labels_actual.npy"

    if not frp_path.exists():
        raise FileNotFoundError(
            f"FRP file not found: {frp_path}. Unzip frps/mouse3_stimuli_frps.zip first."
        )
    if not angle_path.exists():
        raise FileNotFoundError(f"Angle labels not found: {angle_path}")

    frps = pd.read_feather(frp_path)
    angles = np.load(angle_path)
    y = angles_to_classes(angles)

    if len(frps) != len(y):
        raise ValueError(f"Length mismatch: FRPs={len(frps)} vs angles={len(y)}")

    n_blocks = len(y) // N_DIRECTIONS
    block_ids = np.repeat(np.arange(n_blocks, dtype=np.int64), N_DIRECTIONS)

    if cfg.population == "v1_l234":
        cols = load_v1_l234_ids(root)
    elif cfg.population == "all":
        cols = list(frps.columns)
    else:
        raise ValueError(f"Unknown population: {cfg.population!r}")

    if cfg.rop_only:
        rop = load_rop_ids(root)
        cols = [c for c in cols if c in rop]

    available = [c for c in cols if c in frps.columns]
    X = frps[available].to_numpy(dtype=np.float32)
    return Dataset(X=X, y=y, neuron_ids=available, block_ids=block_ids)
