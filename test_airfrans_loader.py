import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare_airfrans_pairs import (
    align_sample_fields,
    filter_setinek_constraints,
    find_matched_pairs,
    group_by_conditions,
    load_pressure_pairs,
    prepare_pairs,
)


def _write_synthetic_h5(
    path,
    coordinates,
    *,
    use_vector_velocity=False,
    include_surface=True,
    pressure_only=False,
):
    import h5py

    p = coordinates[:, 0] + 2.0 * coordinates[:, 1]
    ux = 10.0 + 0.5 * coordinates[:, 0]
    uy = -1.0 + 0.25 * coordinates[:, 1]
    taux = 0.01 * coordinates[:, 0]
    tauy = -0.02 * coordinates[:, 1]
    is_surface = (np.isclose(coordinates[:, 1], 0.0)).astype(np.float64)

    with h5py.File(path, "w") as h5_file:
        channels = h5_file.create_group("channels")
        if pressure_only:
            fields = np.column_stack((coordinates, p))
            channels.create_dataset("coords", data=[0, 1])
            channels.create_dataset("p", data=[2])
        elif use_vector_velocity:
            cols = [coordinates, np.column_stack((ux, uy)), p, taux, tauy]
            channels.create_dataset("coords", data=[0, 1])
            channels.create_dataset("U", data=[2, 3])
            channels.create_dataset("p", data=[4])
            channels.create_dataset("taux", data=[5])
            channels.create_dataset("tauy", data=[6])
            if include_surface:
                cols.append(is_surface)
                channels.create_dataset("is_surface", data=[7])
            fields = np.column_stack(cols)
        else:
            cols = [coordinates, ux, uy, p, taux, tauy]
            channels.create_dataset("coords", data=[0, 1])
            channels.create_dataset("ux", data=[2])
            channels.create_dataset("uy", data=[3])
            channels.create_dataset("p", data=[4])
            channels.create_dataset("taux", data=[5])
            channels.create_dataset("tauy", data=[6])
            if include_surface:
                cols.append(is_surface)
                channels.create_dataset("is_surface", data=[7])
            fields = np.column_stack(cols)

        h5_file.create_group("data").create_dataset("fields", data=fields)


class AirfransPairLoaderTests(unittest.TestCase):
    def test_aligns_fields_with_linear_and_nearest_interpolation(self):
        low_coordinates = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
        high_coordinates = np.array([[0.25, 0.25], [0.5, 0.25], [2.0, 2.0]], dtype=float)

        low_p = low_coordinates[:, 0] + 2.0 * low_coordinates[:, 1]
        high_p = high_coordinates[:, 0] + 2.0 * high_coordinates[:, 1]
        low_ux = 5.0 * low_coordinates[:, 0]
        high_ux = 5.0 * high_coordinates[:, 0]

        pair = {
            "low": {
                "coordinates": low_coordinates,
                "fields": {"p": low_p, "ux": low_ux},
                "is_surface": np.array([True, True, False]),
            },
            "high": {
                "coordinates": high_coordinates,
                "fields": {"p": high_p, "ux": high_ux},
                "is_surface": np.array([False, False, False]),
            },
        }

        # Linear interpolation masks out-of-hull point [2.0, 2.0] with NaN
        coords_lin, low_lin, high_lin, valid_lin, _ = align_sample_fields(
            pair, field_names=["ux", "p"], method="linear"
        )
        np.testing.assert_array_equal(coords_lin, high_coordinates.astype(np.float32))
        np.testing.assert_array_equal(valid_lin, [True, True, False])
        np.testing.assert_allclose(low_lin[valid_lin], high_lin[valid_lin])
        self.assertTrue(np.isnan(low_lin[2]).all())

        # Nearest-neighbor projection (Appendix B) keeps all nodes valid
        coords_nn, low_nn, high_nn, valid_nn, _ = align_sample_fields(
            pair, field_names=["ux", "p"], method="nearest"
        )
        np.testing.assert_array_equal(coords_nn, high_coordinates.astype(np.float32))
        np.testing.assert_array_equal(valid_nn, [True, True, True])
        # [2.0, 2.0] is equidistant (sqrt(5)) from [1, 0] and [0, 1]; verify finite match to one of them
        self.assertTrue(np.isfinite(low_nn).all())
        self.assertEqual(high_nn.shape, (3, 2))

    def test_filters_constraints_and_clean_status(self):
        samples = [
            {"sample_id": "ok_1", "reynolds": "3.0e6", "aoa_deg": "5.0", "is_clean": "True", "status": "ok"},
            {"sample_id": "low_re", "reynolds": "1.5e6", "aoa_deg": "5.0", "is_clean": "True", "status": "ok"},
            {"sample_id": "high_aoa", "reynolds": "3.0e6", "aoa_deg": "16.0", "is_clean": "True", "status": "ok"},
            {"sample_id": "dirty", "reynolds": "3.0e6", "aoa_deg": "5.0", "is_clean": "False", "status": "ok"},
            {"sample_id": "failed", "reynolds": "3.0e6", "aoa_deg": "5.0", "is_clean": "True", "status": "diverged"},
        ]

        strict = filter_setinek_constraints(samples, require_clean=True)
        self.assertEqual([s["sample_id"] for s in strict], ["ok_1"])

        relaxed = filter_setinek_constraints(samples, require_clean=False)
        self.assertEqual([s["sample_id"] for s in relaxed], ["ok_1", "dirty", "failed"])

    def test_prepare_and_load_multifield_ragged_meshes_with_costs_and_splits(self):
        try:
            import h5py  # noqa: F401
        except ImportError as exc:
            self.fail(f"Synthetic HDF5 test requires h5py: {exc}")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            # Include 3 fidelity levels (0, 5, 10) for 3 clean samples + 1 unclean sample
            rows = [
                ("00001", "00", 0, 3.0e6, 2.0, 1.2, "True", "ok"),
                ("00001", "05", 5, 3.0e6, 2.0, 4.8, "True", "ok"),
                ("00001", "10", 10, 3.0e6, 2.0, 13.4, "True", "ok"),
                ("00002", "00", 0, 4.0e6, -1.0, 1.1, "True", "ok"),
                ("00002", "05", 5, 4.0e6, -1.0, 4.5, "True", "ok"),
                ("00002", "10", 10, 4.0e6, -1.0, 12.9, "True", "ok"),
                ("00003", "05", 5, 5.5e6, 10.0, 5.0, "True", "ok"),
                ("00003", "10", 10, 5.5e6, 10.0, 14.1, "True", "ok"),
                ("00004", "05", 5, 3.5e6, 4.0, 4.9, "False", "ok"),
                ("00004", "10", 10, 3.5e6, 4.0, 13.0, "False", "ok"),
            ]
            with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    (
                        "sample_id",
                        "fidelity_id",
                        "fidelity_index",
                        "reynolds",
                        "aoa_deg",
                        "simulation_time",
                        "is_clean",
                        "status",
                    )
                )
                writer.writerows(rows)

            meshes = {
                ("00001", "00"): np.array([[0.0, 0.0], [2.0, 0.0]], dtype=float),
                ("00001", "05"): np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float),
                ("00001", "10"): np.array([[0.2, 0.0], [0.5, 0.2], [0.2, 0.5], [2.0, 2.0]], dtype=float),
                ("00002", "00"): np.array([[0.0, 0.0], [3.0, 0.0]], dtype=float),
                ("00002", "05"): np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], dtype=float),
                ("00002", "10"): np.array([[0.25, 0.0], [1.0, 0.25], [0.25, 1.0]], dtype=float),
                ("00003", "05"): np.array([[0.0, 0.0], [1.5, 0.0], [0.0, 1.5]], dtype=float),
                ("00003", "10"): np.array([[0.1, 0.0], [0.5, 0.5]], dtype=float),
                ("00004", "05"): np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float),
                ("00004", "10"): np.array([[0.2, 0.0], [0.3, 0.3]], dtype=float),
            }
            for (sample_id, fidelity_id), coordinates in meshes.items():
                sample_dir = root / sample_id
                sample_dir.mkdir(exist_ok=True)
                # Store vector 'U' on sample 00002 to verify alias/vector-channel resolution
                _write_synthetic_h5(
                    sample_dir / f"{fidelity_id}.h5",
                    coordinates,
                    use_vector_velocity=(sample_id == "00002"),
                )

            output_path = root / "pairs.npz"
            prepared = prepare_pairs(
                root,
                output_path,
                fields=("ux", "uy", "p", "taux", "tauy"),
                primary_field="p",
                low_fidelity_index=5,
                high_fidelity_index=10,
                interp_method="linear",
                max_pairs=2,
                test_size=1,
                seed=7,
            )
            loaded = load_pressure_pairs(output_path)

        # Clean filter excluded 00004; max_pairs=2 subsampled 2 of {00001, 00002, 00003}
        self.assertEqual(prepared["sample_ids"].size, 2)
        self.assertEqual(loaded["low_fidelity_ids"].tolist(), ["05", "05"])
        self.assertEqual(loaded["high_fidelity_ids"].tolist(), ["10", "10"])
        self.assertEqual(loaded["field_names"].tolist(), ["ux", "uy", "p", "taux", "tauy"])
        self.assertEqual(loaded["low_fields"].shape, (loaded["low"].size, 5))
        self.assertEqual(loaded["high_fields"].shape, (loaded["high"].size, 5))

        # Backward-compatible 1D 'low'/'high' match the 'p' column (index 2)
        np.testing.assert_array_equal(loaded["low"], loaded["low_fields"][:, 2])
        np.testing.assert_array_equal(loaded["high"], loaded["high_fields"][:, 2])

        # Exact linear interpolation holds across all 5 affine fields on valid interior nodes
        valid = loaded["valid"]
        np.testing.assert_allclose(loaded["low_fields"][valid], loaded["high_fields"][valid], rtol=1e-5, atol=1e-5)

        # Metadata, compute costs, node counts, and train/test split are preserved
        self.assertEqual(int(np.sum(loaded["split"] == "train")), 1)
        self.assertEqual(int(np.sum(loaded["split"] == "test")), 1)
        self.assertTrue(np.all(loaded["low_cost"] > 0))
        self.assertTrue(np.all(loaded["high_cost"] > loaded["low_cost"]))
        np.testing.assert_array_equal(loaded["low_node_counts"], [3, 3])

    def test_surface_only_extraction_and_nearest_mode(self):
        try:
            import h5py  # noqa: F401
        except ImportError as exc:
            self.fail(f"Synthetic HDF5 test requires h5py: {exc}")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("sample_id", "fidelity_id", "fidelity_index", "reynolds", "aoa_deg"))
                writer.writerow(("00001", "09", 9, 2.5e6, 0.0))
                writer.writerow(("00001", "10", 10, 2.5e6, 0.0))

            sample_dir = root / "00001"
            sample_dir.mkdir()
            # Two nodes on surface (y == 0.0) and one interior node (y == 0.5)
            lf_coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]], dtype=float)
            hf_coords = np.array([[0.2, 0.0], [0.8, 0.0], [0.5, 0.5]], dtype=float)
            _write_synthetic_h5(sample_dir / "09.h5", lf_coords, include_surface=True)
            _write_synthetic_h5(sample_dir / "10.h5", hf_coords, include_surface=True)

            output_path = root / "surface_pairs.npz"
            loaded = prepare_pairs(
                root,
                output_path,
                fields=("p", "taux", "tauy"),
                interp_method="nearest",
                surface_only=True,
                test_size=0,
            )

        self.assertEqual(loaded["coordinates"].shape, (2, 2))
        self.assertTrue(np.all(loaded["is_surface"]))
        self.assertTrue(np.all(loaded["valid"]))
        self.assertEqual(loaded["split"].tolist(), ["train"])

    def test_find_matched_pairs_deterministic_capping(self):
        groups = group_by_conditions(
            [
                {"sample_id": f"{i:03d}", "fidelity_index": idx}
                for i in range(10)
                for idx in (0, 10)
            ]
        )
        first = find_matched_pairs(groups, max_pairs=4, seed=123)
        second = find_matched_pairs(groups, max_pairs=4, seed=123)
        self.assertEqual([p["sample_id"] for p in first], [p["sample_id"] for p in second])
        self.assertEqual(len(first), 4)

    def test_loader_rejects_missing_empty_and_corrupted_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing.npz"
            with self.assertRaises(FileNotFoundError):
                load_pressure_pairs(missing)

            empty = Path(temp_dir) / "empty.npz"
            np.savez(empty, low=np.array([]), high=np.array([]))
            with self.assertRaisesRegex(ValueError, "missing required arrays"):
                load_pressure_pairs(empty)

            zero_byte = Path(temp_dir) / "zero-byte.npz"
            zero_byte.touch()
            with self.assertRaisesRegex(ValueError, "empty"):
                load_pressure_pairs(zero_byte)

            bad_multifield = Path(temp_dir) / "bad_multifield.npz"
            np.savez(
                bad_multifield,
                coordinates=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
                low=np.array([1.0, 2.0], dtype=np.float32),
                high=np.array([1.0, 2.0], dtype=np.float32),
                valid=np.array([True, True]),
                offsets=np.array([0, 2], dtype=np.int64),
                sample_ids=np.array(["00001"]),
                low_fidelity_ids=np.array(["00"]),
                high_fidelity_ids=np.array(["10"]),
                low_fields=np.ones((2, 3), dtype=np.float32),
                high_fields=np.ones((2, 5), dtype=np.float32),
            )
            with self.assertRaisesRegex(ValueError, "inconsistent shapes"):
                load_pressure_pairs(bad_multifield)


if __name__ == "__main__":
    unittest.main()
