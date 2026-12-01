"""Expose only the pinned normal query's two tolerance values at runtime."""

import hashlib
from pathlib import Path

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})
SOURCE = Path(wp.__file__).resolve().parent / "native/mesh.h"
SOURCE_SHA256 = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
EXPECTED_SHA256 = "a75f1f5de30a2c514b42810b614b616b43f1a98e386ad14500e3db1428c1635c"
if SOURCE_SHA256 != EXPECTED_SHA256:
    raise RuntimeError("The tolerance harness requires the recorded, pinned Warp mesh.h")
source = SOURCE.read_text()
body = source.split("CUDA_CALLABLE inline bool mesh_query_point_sign_normal(", 1)[1]
body = body.split("CUDA_CALLABLE inline float solid_angle_iterative", 1)[0]
body = body[body.index("{") + 1 : body.rindex("}")]
if body.count("< 1.e-6f") != 1 or body.count("return true;") != 1:
    raise RuntimeError("Unexpected normal-query source structure")
body = body.replace("< 1.e-6f", "< sliver_threshold")
# Read diagnostics only after the unchanged sign computation has completed.
body = body.replace(
    "return true;",
    """
    signs[output_index] = inside < 0 ? 1 : -1;
    faces[output_index] = face;
    closest[output_index] = mesh_eval_position(id,face,u,v);
    const float final_dot=dot(accumulated_angle_weighted_normal,point-closest_point);
    diagnostics[output_index] = wp::isfinite(final_dot) ? (final_dot==0.0f ? 2 : 0) : 1;
    return;
    """,
)
body = body.replace(
    "return false;",
    "signs[output_index]=0; faces[output_index]=-1; closest[output_index]=vec3(0.0f); "
    "diagnostics[output_index]=3; return;",
)
body = (
    """
using namespace wp;
const vec3 point=points[tid];
const int output_index=config*points.shape[0]+tid;
const float epsilon=parameters[config*2];
const float sliver_threshold=parameters[config*2+1];
float inside,u,v; int face;
"""
    + body
)


@wp.func_native(body)
def query_native(
    id: wp.uint64,
    points: wp.array[wp.vec3],
    tid: int,
    config: int,
    max_dist: float,
    parameters: wp.array[float],
    signs: wp.array[int],
    faces: wp.array[int],
    closest: wp.array[wp.vec3],
    diagnostics: wp.array[int],
): ...


@wp.kernel
def tolerance_kernel(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    max_dist: float,
    parameters: wp.array[float],
    signs: wp.array[int],
    faces: wp.array[int],
    closest: wp.array[wp.vec3],
    diagnostics: wp.array[int],
):
    config, point = wp.tid()
    query_native(
        mesh_id, points, point, config, max_dist, parameters, signs, faces, closest, diagnostics
    )


def query(mesh, points, max_distance, parameters):
    """Return signs, faces, public closest points and final-dot diagnostics."""
    shape = (parameters.shape[0] // 2, len(points))
    signs = wp.empty(shape[0] * shape[1], dtype=int, device=points.device)
    faces = wp.empty(shape[0] * shape[1], dtype=int, device=points.device)
    closest = wp.empty(shape[0] * shape[1], dtype=wp.vec3, device=points.device)
    diagnostics = wp.empty(shape[0] * shape[1], dtype=int, device=points.device)
    wp.launch(
        tolerance_kernel,
        shape,
        inputs=[mesh.id, points, max_distance, parameters, signs, faces, closest, diagnostics],
        device=points.device,
    )
    return (
        signs.numpy().reshape(shape),
        faces.numpy().reshape(shape),
        closest.numpy().reshape(*shape, 3),
        diagnostics.numpy().reshape(shape),
    )


def upload_parameters(configs, device="cuda:0"):
    """Upload the grid once, independently of kernel compilation."""
    values = np.array([[c["epsilon"], c["sliver"]] for c in configs], dtype=np.float32)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Tolerances must be finite and nonnegative")
    return wp.array(values.ravel(), dtype=float, device=device)
