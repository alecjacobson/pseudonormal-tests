"""Verify runtime tolerances against the unmodified native query."""

import unittest

import numpy as np
import warp as wp

from benchmark import load_mesh
from dataset_cache import DEFAULT_CACHE, REVISION
from sweep_warp_tolerances import TAXONOMY, configurations, metrics
from warp_tolerance_query import query, upload_parameters

wp.set_module_options({"enable_backward": False})


@wp.kernel
def stock_kernel(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    parameters: wp.array[float],
    max_distance: float,
    signs: wp.array2d[int],
    faces: wp.array2d[int],
    closest: wp.array2d[wp.vec3],
):
    config, point = wp.tid()
    result = wp.mesh_query_point_sign_normal(
        mesh_id, points[point], max_distance, parameters[config * 2]
    )
    if result.result:
        signs[config, point] = -wp.int32(result.sign)
        faces[config, point] = result.face
        closest[config, point] = wp.mesh_eval_position(mesh_id, result.face, result.u, result.v)
    else:
        signs[config, point] = 0
        faces[config, point] = -1
        closest[config, point] = wp.vec3(0.0)


class RuntimeToleranceTests(unittest.TestCase):
    def test_transition_counts_include_missing_results(self):
        """Count new missing results as failures and keep nonfinite signs visible."""
        measured = metrics(
            np.array([-1, 1, 1, -1, 0, -1]),
            np.array([0, 0, 1, 0, 3, 0]),
            np.array([1, 1, 1, 1, 1, -1]),
            np.array([1, -1, 1, -1, 1, 1]),
            np.array([False, True, True, True, True, False]),
        )
        for key, expected in {
            "raw_bad": 3,
            "raw_resolved": 2,
            "raw_introduced": 2,
            "raw_no_result": 1,
            "raw_nonfinite_dot": 1,
            "away_bad": 2,
            "away_resolved": 1,
            "away_introduced": 1,
            "away_no_result": 1,
            "away_nonfinite_dot": 1,
        }.items():
            self.assertEqual(measured[key], expected, key)

    def test_runtime_grid_matches_stock(self):
        """Match every public epsilon setting and verify runtime sliver rejection."""
        configs = [c for c in configurations() if c["sliver"] == 1e-6]
        configs.append(configs[0].copy())  # Same settings at different array offsets.
        wp.init()
        parameters = upload_parameters(configs)
        for file_id in ("116877", "37012", "37285"):
            with self.subTest(file_id=file_id):
                vertices, triangles = load_mesh(
                    DEFAULT_CACHE / "extracted" / REVISION / "npz" / f"{file_id}.npz"
                )
                with np.load(TAXONOMY / "points" / f"{file_id}.npz") as cached:
                    points = wp.array(
                        cached["points"].astype(np.float32), dtype=wp.vec3, device="cuda:0"
                    )
                    radius = 2 * float(cached["bbd"])
                mesh = wp.Mesh(
                    points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device="cuda:0"),
                    indices=wp.array(
                        triangles.astype(np.int32).ravel(), dtype=int, device="cuda:0"
                    ),
                    support_winding_number=True,
                )
                actual = query(mesh, points, radius, parameters)
                shape = (len(configs), len(points))
                signs = wp.empty(shape, dtype=int, device="cuda:0")
                faces = wp.empty(shape, dtype=int, device="cuda:0")
                closest = wp.empty(shape, dtype=wp.vec3, device="cuda:0")
                wp.launch(
                    stock_kernel,
                    shape,
                    inputs=[mesh.id, points, parameters, radius, signs, faces, closest],
                    device="cuda:0",
                )
                for measured, expected in zip(
                    actual[:3], (signs.numpy(), faces.numpy(), closest.numpy()), strict=True
                ):
                    np.testing.assert_array_equal(measured, expected)
                    np.testing.assert_array_equal(measured[0], measured[-1])
                # Every nondegenerate triangle has this shape ratio below one.
                reject_all = upload_parameters([{"epsilon": 0.001, "sliver": 1.0}])
                rejected = query(mesh, points, radius, reject_all)
                np.testing.assert_array_equal(rejected[0], 0)
                np.testing.assert_array_equal(rejected[1], -1)
                np.testing.assert_array_equal(rejected[3], 3)


if __name__ == "__main__":
    unittest.main()
