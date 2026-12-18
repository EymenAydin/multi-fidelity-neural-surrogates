"""Prepare coordinate-aligned multi-fidelity RANS pairs from AirfoilData."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError, cKDTree


REPOSITORY_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = REPOSITORY_ROOT / "mesh" / "data" / "airfoil" / "processed"
DEFAULT_OUTPUT_PATH = Path("airfrans_matched_pairs.npz")

# Core + extended artifact keys (preserves backward compatibility with pressure-only consumers)
REQUIRED_ARTIFACT_KEYS = (
    "coordinates",
    "low",
    "high",
    "valid",
    "offsets",
    "sample_ids",
    "low_fidelity_ids",
    "high_fidelity_ids",
)
OPTIONAL_METADATA_KEYS = (
    "reynolds",
    "aoa_deg",
    "low_cost",
    "high_cost",
    "low_node_counts",
    "high_node_counts",
    "split",
    "field_names",
    "low_fields",
    "high_fields",
    "is_surface",
)

# Canonical field aliases mapped to paper quantities: (ux, uy, p, taux, tauy)
FIELD_ALIASES = {
    "p": ("p", "pressure"),
    "ux": ("ux", "u_x", "vx", "v_x"),
    "uy": ("uy", "u_y", "vy", "v_y"),
    "taux": ("taux", "tau_x", "wss_x", "wall_shear_stress_x"),
    "tauy": ("tauy", "tau_y", "wss_y", "wall_shear_stress_y"),
}
DEFAULT_FIELDS = ("ux", "uy", "p", "taux", "tauy")


def _parse_bool(value, default=True):
    if value is None or value == "":
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    return default


def _parse_float(row, keys, default=np.nan):
    for key in keys:
        val = row.get(key)
        if val not in (None, ""):
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return float(default)


def filter_setinek_constraints(samples, require_clean=True):
    """Keep clean simulations within Setinek et al.'s Reynolds and AoA range."""
    filtered = []
    for sample in samples:
        try:
            reynolds = float(sample["reynolds"])
            angle_of_attack = float(sample["aoa_deg"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Airfoil metadata must contain numeric reynolds and aoa_deg values") from exc

        if not (2e6 <= reynolds <= 6e6 and -5.0 <= angle_of_attack <= 15.0):
            continue

        if require_clean:
            if "is_clean" in sample and not _parse_bool(sample["is_clean"], default=True):
                continue
            status = sample.get("status")
            if status not in (None, "") and str(status).strip().lower() not in {"ok", "success", "converged"}:
                continue

        filtered.append(sample)
    return filtered


def group_by_conditions(samples):
    """Group fidelity rows by the repository's stable sample identifier."""
    groups = {}
    for sample in samples:
        sample_id = sample.get("sample_id")
        if not sample_id:
            raise ValueError("Airfoil metadata is missing sample_id")
        groups.setdefault(sample_id, []).append(sample)
    return groups


def find_matched_pairs(
    groups,
    low_fidelity_index=None,
    high_fidelity_index=None,
    max_pairs=None,
    seed=42,
):
    """Pair low- and high-fidelity runs within each sample.

    If `low_fidelity_index` or `high_fidelity_index` is None, falls back to the
    coarsest and finest available fidelity indices for that sample.
    """
    pairs = []
    for sample_id in sorted(groups):
        samples = groups[sample_id]
        by_fidelity = {}
        for sample in samples:
            try:
                fidelity_index = int(sample["fidelity_index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Airfoil metadata must contain numeric fidelity_index values") from exc
            if fidelity_index in by_fidelity:
                raise ValueError(f"Duplicate fidelity index {fidelity_index} for sample {sample_id}")
            by_fidelity[fidelity_index] = sample

        if len(by_fidelity) < 2:
            continue

        low_idx = min(by_fidelity) if low_fidelity_index is None else int(low_fidelity_index)
        high_idx = max(by_fidelity) if high_fidelity_index is None else int(high_fidelity_index)
        if low_idx == high_idx or low_idx not in by_fidelity or high_idx not in by_fidelity:
            continue

        pairs.append(
            {
                "sample_id": sample_id,
                "low": by_fidelity[low_idx],
                "high": by_fidelity[high_idx],
            }
        )

    if max_pairs is not None and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(pairs), size=int(max_pairs), replace=False))
        pairs = [pairs[i] for i in chosen]

    return pairs


def _resolve_channel_columns(channels_group, canonical_name):
    """Resolve channel column indices across common naming conventions."""
    available = set(channels_group.keys())
    candidates = FIELD_ALIASES.get(canonical_name, (canonical_name,))
    for name in candidates:
        if name in available:
            return np.asarray(channels_group[name][:], dtype=np.int64).reshape(-1)
    # Handle vector velocity channel 'U' or 'velocity' if separate ux/uy aren't present
    if canonical_name in {"ux", "uy"}:
        for vec_name in ("U", "velocity", "u"):
            if vec_name in available:
                cols = np.asarray(channels_group[vec_name][:], dtype=np.int64).reshape(-1)
                if cols.size >= 2:
                    return cols[:1] if canonical_name == "ux" else cols[1:2]
    raise KeyError(
        f"Could not resolve channel '{canonical_name}' (tried {candidates}; available: {sorted(available)})"
    )


def _read_sample_fields(path, field_names, surface_only=False):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading AirfoilData samples requires h5py") from exc

    with h5py.File(path, "r") as h5_file:
        channels = h5_file["channels"]
        fields_ds = h5_file["data"]["fields"]
        coord_cols = np.asarray(channels["coords"][:], dtype=np.int64).reshape(-1)
        coordinates = np.asarray(fields_ds[:, coord_cols], dtype=np.float64)

        surface_mask = None
        for surf_key in ("is_surface", "surface", "airfoil", "boundary"):
            if surf_key in channels:
                surf_col = np.asarray(channels[surf_key][:], dtype=np.int64).reshape(-1)
                surface_mask = np.asarray(fields_ds[:, surf_col], dtype=np.float64).reshape(-1) > 0.5
                break
        if surface_mask is None:
            surface_mask = np.zeros(coordinates.shape[0], dtype=bool)

        extracted = {}
        for fname in field_names:
            cols = _resolve_channel_columns(channels, fname)
            extracted[fname] = np.asarray(fields_ds[:, cols], dtype=np.float64).reshape(-1)

    if surface_only:
        if not surface_mask.any():
            raise ValueError(f"Surface-only requested, but no surface nodes were flagged in {path}")
        coordinates = coordinates[surface_mask]
        extracted = {k: v[surface_mask] for k, v in extracted.items()}
        surface_mask = surface_mask[surface_mask]

    return {
        "coordinates": coordinates,
        "fields": extracted,
        "is_surface": surface_mask,
    }


def align_sample_fields(pair, field_names, method="nearest"):
    """Interpolate low-fidelity fields onto the high-fidelity mesh coordinates."""
    low = pair["low"]
    high = pair["high"]
    low_coords = np.asarray(low["coordinates"], dtype=np.float64)
    high_coords = np.asarray(high["coordinates"], dtype=np.float64)

    for name, coords in (("low", low_coords), ("high", high_coords)):
        if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
            raise ValueError(f"{name} coordinates must have non-empty shape (N, 2)")
        if not np.isfinite(coords).all():
            raise ValueError(f"{name} coordinates must be finite")

    n_high = high_coords.shape[0]
    n_fields = len(field_names)
    low_matrix = np.empty((low_coords.shape[0], n_fields), dtype=np.float64)
    high_matrix = np.empty((n_high, n_fields), dtype=np.float64)

    for idx, fname in enumerate(field_names):
        lf = np.asarray(low["fields"][fname], dtype=np.float64).reshape(-1)
        hf = np.asarray(high["fields"][fname], dtype=np.float64).reshape(-1)
        if lf.size != low_coords.shape[0] or hf.size != n_high:
            raise ValueError(f"Field '{fname}' length does not match coordinate node count")
        if not np.isfinite(lf).all() or not np.isfinite(hf).all():
            raise ValueError(f"Field '{fname}' contains non-finite values")
        low_matrix[:, idx] = lf
        high_matrix[:, idx] = hf

    if method == "nearest":
        # Matches Setinek et al. (2025) Appendix B nearest-neighbor mesh projection
        tree = cKDTree(low_coords)
        _, nn_indices = tree.query(high_coords, k=1, workers=-1)
        low_aligned = low_matrix[nn_indices]
        valid = np.ones(n_high, dtype=bool)
    elif method == "linear":
        try:
            interpolator = LinearNDInterpolator(low_coords, low_matrix, fill_value=np.nan)
        except QhullError as exc:
            raise ValueError("Low-fidelity coordinates cannot form a 2D interpolation mesh") from exc
        low_aligned = np.asarray(interpolator(high_coords), dtype=np.float64)
        valid = np.isfinite(low_aligned).all(axis=1)
        low_aligned[~valid] = np.nan
    else:
        raise ValueError(f"Unsupported interpolation method '{method}'. Choose 'nearest' or 'linear'.")

    return (
        high_coords.astype(np.float32),
        low_aligned.astype(np.float32),
        high_matrix.astype(np.float32),
        valid,
        np.asarray(high["is_surface"], dtype=bool),
    )


def _validate_artifact(data):
    missing = [key for key in REQUIRED_ARTIFACT_KEYS if key not in data]
    if missing:
        raise ValueError(f"Pair artifact is missing required arrays: {', '.join(missing)}")

    coordinates = np.asarray(data["coordinates"])
    low = np.asarray(data["low"])
    high = np.asarray(data["high"])
    valid = np.asarray(data["valid"])
    offsets = np.asarray(data["offsets"])
    sample_ids = np.asarray(data["sample_ids"])
    low_fidelity_ids = np.asarray(data["low_fidelity_ids"])
    high_fidelity_ids = np.asarray(data["high_fidelity_ids"])

    if offsets.ndim != 1 or not np.issubdtype(offsets.dtype, np.integer):
        raise ValueError("offsets must be a one-dimensional integer array")
    if offsets.size < 2 or offsets[0] != 0 or offsets[-1] != low.size:
        raise ValueError("Pair artifact is empty or has invalid offsets")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Each pair must contain at least one node")
    if coordinates.shape != (low.size, 2) or high.shape != low.shape or valid.shape != low.shape:
        raise ValueError("Coordinates, primary field, and validity mask have inconsistent shapes")

    pair_count = offsets.size - 1
    if any(array.shape != (pair_count,) for array in (sample_ids, low_fidelity_ids, high_fidelity_ids)):
        raise ValueError("Pair metadata must contain one entry per pair")
    if not np.issubdtype(valid.dtype, np.bool_):
        raise ValueError("valid must be a boolean array")
    if not np.isfinite(coordinates).all() or not np.isfinite(high).all():
        raise ValueError("Coordinates and high-fidelity primary field must be finite")
    if not np.isfinite(low[valid]).all() or np.isfinite(low[~valid]).any():
        raise ValueError("Low-fidelity values must be finite exactly where valid is true")
    if any(not valid[start:end].any() for start, end in zip(offsets[:-1], offsets[1:])):
        raise ValueError("Each pair must have at least one coordinate-aligned node")

    if "low_fields" in data and "high_fields" in data:
        low_fields = np.asarray(data["low_fields"])
        high_fields = np.asarray(data["high_fields"])
        if low_fields.shape != high_fields.shape or low_fields.shape[0] != low.size:
            raise ValueError("Multi-field tensors have inconsistent shapes")
        if not np.isfinite(high_fields).all():
            raise ValueError("high_fields must be finite")
        if not np.isfinite(low_fields[valid]).all() or np.isfinite(low_fields[~valid]).any():
            raise ValueError("low_fields must be finite exactly where valid is true")

    return dict(data)


def load_pressure_pairs(path):
    """Load and validate a saved pair artifact without enabling pickle loading."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Pair artifact does not exist: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Pair artifact is empty: {path}")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    return _validate_artifact(data)


def _assign_splits(pair_count, test_size=120, seed=42):
    splits = np.full(pair_count, "train", dtype="<U5")
    if test_size <= 0 or pair_count == 0:
        return splits
    n_test = min(int(test_size), max(1, pair_count // 5) if pair_count <= test_size else int(test_size))
    rng = np.random.default_rng(seed)
    test_idx = rng.choice(pair_count, size=n_test, replace=False)
    splits[test_idx] = "test"
    return splits


def prepare_pairs(
    dataset_dir,
    output_path,
    fields=DEFAULT_FIELDS,
    primary_field="p",
    low_fidelity_index=None,
    high_fidelity_index=None,
    interp_method="nearest",
    max_pairs=None,
    test_size=120,
    require_clean=True,
    surface_only=False,
    seed=42,
):
    dataset_dir = Path(dataset_dir)
    metadata_path = dataset_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"AirfoilData metadata.csv not found: {metadata_path}. "
            "Download the repository dataset with "
            f"`python {REPOSITORY_ROOT / 'mesh' / 'data' / 'download_airfoil.py'}` "
            "or pass its processed directory with --dataset-dir."
        )

    field_names = list(dict.fromkeys([*fields, primary_field]))
    primary_col = field_names.index(primary_field)

    with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
        samples = list(csv.DictReader(metadata_file))
    if not samples:
        raise ValueError(f"AirfoilData metadata.csv is empty: {metadata_path}")

    filtered = filter_setinek_constraints(samples, require_clean=require_clean)
    pairs = find_matched_pairs(
        group_by_conditions(filtered),
        low_fidelity_index=low_fidelity_index,
        high_fidelity_index=high_fidelity_index,
        max_pairs=max_pairs,
        seed=seed,
    )
    if not pairs:
        raise ValueError("No samples with eligible matched fidelity levels were found")

    coordinates_parts = []
    low_fields_parts = []
    high_fields_parts = []
    valid_parts = []
    surface_parts = []
    offsets = [0]

    sample_ids = []
    low_fidelity_ids = []
    high_fidelity_ids = []
    reynolds_list = []
    aoa_list = []
    low_costs = []
    high_costs = []
    low_node_counts = []
    high_node_counts = []

    for pair in pairs:
        low_row = pair["low"]
        high_row = pair["high"]
        low_path = dataset_dir / pair["sample_id"] / f"{low_row['fidelity_id']}.h5"
        high_path = dataset_dir / pair["sample_id"] / f"{high_row['fidelity_id']}.h5"

        low_sample = _read_sample_fields(low_path, field_names, surface_only=surface_only)
        high_sample = _read_sample_fields(high_path, field_names, surface_only=surface_only)
        coords, low_aligned, high_aligned, valid, is_surface = align_sample_fields(
            {"low": low_sample, "high": high_sample},
            field_names=field_names,
            method=interp_method,
        )
        if not valid.any():
            continue

        coordinates_parts.append(coords)
        low_fields_parts.append(low_aligned)
        high_fields_parts.append(high_aligned)
        valid_parts.append(valid)
        surface_parts.append(is_surface)
        offsets.append(offsets[-1] + coords.shape[0])

        sample_ids.append(pair["sample_id"])
        low_fidelity_ids.append(low_row["fidelity_id"])
        high_fidelity_ids.append(high_row["fidelity_id"])
        reynolds_list.append(float(high_row["reynolds"]))
        aoa_list.append(float(high_row["aoa_deg"]))
        low_costs.append(_parse_float(low_row, ("simulation_time", "core_hours", "cost")))
        high_costs.append(_parse_float(high_row, ("simulation_time", "core_hours", "cost")))
        low_node_counts.append(low_sample["coordinates"].shape[0])
        high_node_counts.append(high_sample["coordinates"].shape[0])

    if not sample_ids:
        raise ValueError("No low-fidelity nodes overlapped the high-fidelity meshes")

    low_fields = np.concatenate(low_fields_parts, axis=0)
    high_fields = np.concatenate(high_fields_parts, axis=0)
    splits = _assign_splits(len(sample_ids), test_size=test_size, seed=seed)

    data = {
        # Backward-compatible primary 1D field arrays (defaults to pressure 'p')
        "coordinates": np.concatenate(coordinates_parts, axis=0),
        "low": low_fields[:, primary_col],
        "high": high_fields[:, primary_col],
        "valid": np.concatenate(valid_parts, axis=0),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "sample_ids": np.asarray(sample_ids, dtype=np.str_),
        "low_fidelity_ids": np.asarray(low_fidelity_ids, dtype=np.str_),
        "high_fidelity_ids": np.asarray(high_fidelity_ids, dtype=np.str_),
        # Full multi-field tensors and per-case experimental metadata
        "field_names": np.asarray(field_names, dtype=np.str_),
        "low_fields": low_fields,
        "high_fields": high_fields,
        "is_surface": np.concatenate(surface_parts, axis=0),
        "reynolds": np.asarray(reynolds_list, dtype=np.float32),
        "aoa_deg": np.asarray(aoa_list, dtype=np.float32),
        "low_cost": np.asarray(low_costs, dtype=np.float32),
        "high_cost": np.asarray(high_costs, dtype=np.float32),
        "low_node_counts": np.asarray(low_node_counts, dtype=np.int64),
        "high_node_counts": np.asarray(high_node_counts, dtype=np.int64),
        "split": splits,
    }
    data = _validate_artifact(data)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--fields",
        nargs="+",
        default=list(DEFAULT_FIELDS),
        help="Fields to extract and align (default: ux uy p taux tauy)",
    )
    parser.add_argument(
        "--primary-field",
        default="p",
        help="Field stored in backward-compatible 1D 'low'/'high' arrays (default: p)",
    )
    parser.add_argument(
        "--low-fidelity-index",
        type=int,
        default=None,
        help="Specific low-fidelity mesh index (e.g. 8 or 9); defaults to coarsest available",
    )
    parser.add_argument(
        "--high-fidelity-index",
        type=int,
        default=None,
        help="Specific high-fidelity mesh index (e.g. 10); defaults to finest available",
    )
    parser.add_argument(
        "--interp",
        choices=("nearest", "linear"),
        default="nearest",
        help="Interpolation method from low to high mesh (default: nearest, matching Appendix B)",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional cap on matched pairs (e.g. 611 to match Setinek et al. 2025)",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=120,
        help="Number of pairs assigned to the test split (default: 120)",
    )
    parser.add_argument(
        "--allow-unclean",
        action="store_true",
        help="Include rows where is_clean is False or status != ok",
    )
    parser.add_argument(
        "--surface-only",
        action="store_true",
        help="Extract airfoil surface nodes only (useful for surface pressure / WSS)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = prepare_pairs(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        fields=args.fields,
        primary_field=args.primary_field,
        low_fidelity_index=args.low_fidelity_index,
        high_fidelity_index=args.high_fidelity_index,
        interp_method=args.interp,
        max_pairs=args.max_pairs,
        test_size=args.test_size,
        require_clean=not args.allow_unclean,
        surface_only=args.surface_only,
        seed=args.seed,
    )
    n_train = int(np.sum(data["split"] == "train"))
    n_test = int(np.sum(data["split"] == "test"))
    print(
        f"Saved {data['sample_ids'].size} coordinate-aligned pairs ({n_train} train, {n_test} test; "
        f"{data['low'].size} high-mesh nodes; fields={list(data['field_names'])}) to {args.output}"
    )


if __name__ == "__main__":
    main()
