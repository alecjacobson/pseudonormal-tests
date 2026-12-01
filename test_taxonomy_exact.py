"""Check the exact-predicate diagnostic adapter against independent rational arithmetic."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from exact_mesh_diagnostics import ExactMesh, rational_point

modules = list(Path(".cache/taxonomy-exact").glob("_taxonomy_exact*.so"))
if not modules:
    pytest.skip("Build native_taxonomy to run the exact-adapter checks", allow_module_level=True)
path = modules[0]
spec = importlib.util.spec_from_file_location("_taxonomy_exact", path)
exact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exact)


def test_triangle_predicates_against_rationals():
    """Compare exact feature labels against rational candidate enumeration."""
    rng = np.random.default_rng(172032)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    edge_map = np.array([1, 2, 0])
    tested = 0
    for triangle in rng.integers(-100, 100, (24, 3, 3)).astype(float) / 8:
        rational = ExactMesh(triangle, faces, edges, edge_map)
        native = exact.Mesh(triangle, faces)
        queries = np.concatenate([rng.integers(-100, 100, (10, 3)) / 8, triangle])
        labels, _ = native.inspect(
            queries,
            np.arange(len(queries), dtype=np.int32),
            np.zeros(len(queries), dtype=np.int32),
            np.zeros(len(queries), dtype=np.int32),
        )
        for point, label in zip(queries, labels, strict=True):
            candidates = rational.closest_triangle(rational_point(point), 0)
            expected = {(2 - kind, index) for _, _, (kind, index) in candidates}
            if (int(label[0]), int(label[1])) not in expected:
                raise AssertionError((point, triangle, label, expected))
            np.testing.assert_equal(label[2], 0)
            tested += 1
    np.testing.assert_equal(tested, 312)


def test_global_queries_on_tetrahedron():
    """Check exact closest features and inside/outside signs on a closed tetrahedron."""
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    native = exact.Mesh(vertices, faces)
    points = np.array([[0.1, 0.1, 0.1], [-1.0, -1.0, -1.0], [0.5, -0.5, -0.5], [0.2, 0.2, -1.0]])
    labels, values, incidence = native.closest(points)
    np.testing.assert_array_equal(labels[:, 3], [1, -1, -1, -1])
    np.testing.assert_array_equal(labels[:, 1], [2, 0, 1, 2])
    np.testing.assert_array_equal([len(x) for x in incidence], [1, 3, 2, 1])
    np.testing.assert_allclose(values[:, 0], [0.1, np.sqrt(3), np.sqrt(0.5), 1])
