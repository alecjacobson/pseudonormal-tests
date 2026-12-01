"""Instrument the pinned Warp query without changing its arithmetic or traversal."""

import hashlib
from pathlib import Path

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})
SOURCE = Path(wp.__file__).resolve().parent / "native/mesh.h"
SOURCE_SHA256 = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
source = SOURCE.read_text()
body = source.split("CUDA_CALLABLE inline bool mesh_query_point_sign_normal(", 1)[1]
body = body.split("CUDA_CALLABLE inline float solid_angle_iterative", 1)[0]
body = body[body.index("{") + 1 : body.rindex("}")]


def classify_labels(text):
    """Label existing branches without replacing any classification expression."""
    text = text.replace("float weight = 0.0f;", "float weight = 0.0f; int kind=2, local=0;")
    for corner in range(3):
        text = text.replace(
            f"// Vertex {corner} is the closest feature",
            f"kind=0; local={corner}; // Vertex {corner} is the closest feature",
        )
    text = text.replace(
        "// One of the edge",
        """kind=1;
        if(len_cp_sq * e0_norm_sq - e0cp * e0cp < epsilon_min_dist_sq * e0_norm_sq) local=0;
        else if(len_cq_sq * e2_norm_sq - e2cq * e2cq < epsilon_min_dist_sq * e2_norm_sq) local=1;
        else local=2;
        // One of the edge""",
    )
    return text


body = classify_labels(body)
record = """
if(record_count<capacity) {
    const int at=(tid*capacity+record_count);
    record_i[at*3]=primitive_index; record_i[at*3+1]=kind; record_i[at*3+2]=local;
    record_f[at*13]=weight;
    const vec3 unit=normalize(normal);
    for(int axis=0;axis<3;++axis) {
        record_f[at*13+1+axis]=unit[axis];
        record_f[at*13+4+axis]=c[axis];
    }
    record_f[at*13+7]=dist; record_f[at*13+8]=min_dist;
    record_f[at*13+9]=length(normal)/(e0_norm_sq+e1_norm_sq+e2_norm_sq);
    record_f[at*13+10]=u;record_f[at*13+11]=v;record_f[at*13+12]=w;
}
++record_count;
"""
body = body.replace(
    "accumulated_angle_weighted_normal += weight * normalize(normal);",
    record + "accumulated_angle_weighted_normal += weight * normalize(normal);",
)
body = body.replace("// Less\n", "// Less\n record_count=0; ++resets;\n" + record)
body = body.replace(
    "return true;",
    """
stats[tid*4]=record_count; stats[tid*4+1]=face; stats[tid*4+2]=inside<0?1:-1;
stats[tid*4+3]=resets;
const vec3 public_closest=mesh_eval_position(id,face,u,v);
for(int axis=0;axis<3;++axis) {
    values[tid*12+axis]=accumulated_angle_weighted_normal[axis];
    values[tid*12+3+axis]=closest_point[axis];
    values[tid*12+9+axis]=public_closest[axis];
}
values[tid*12+6]=min_dist; values[tid*12+7]=epsilon_min_dist;
values[tid*12+8]=dot(accumulated_angle_weighted_normal,point-closest_point);
return;
""",
)
body = body.replace("return false;", "stats[tid*4]=-1; return;")
prefix = """
using namespace wp;
const vec3 point=points[tid];
float inside,u,v; int face;
int record_count=0,resets=0;
"""


@wp.func_native(prefix + body)
def trace_native(
    id: wp.uint64,
    points: wp.array[wp.vec3],
    tid: int,
    max_dist: float,
    epsilon: float,
    capacity: int,
    record_i: wp.array[int],
    record_f: wp.array[float],
    stats: wp.array[int],
    values: wp.array[float],
): ...


@wp.kernel
def trace_kernel(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    max_dist: float,
    epsilon: float,
    capacity: int,
    record_i: wp.array[int],
    record_f: wp.array[float],
    stats: wp.array[int],
    values: wp.array[float],
):
    trace_native(
        mesh_id, points, wp.tid(), max_dist, epsilon, capacity, record_i, record_f, stats, values
    )


# Evaluate the very same per-triangle arithmetic on a supplied incidence set.
triangle = body[
    body.index("vec3 p = mesh.points[i];") : body.index("if (dist > min_dist - epsilon_min_dist)")
]
triangle = triangle.replace("continue;", "sliver=1;")
triangle = triangle.replace("if (dist < min_dist + epsilon_min_dist) {", "")
triangle = (
    """
using namespace wp;
Mesh mesh=mesh_get(id); int primitive_index=faces[tid];
const int i=mesh.indices[primitive_index*3], j=mesh.indices[primitive_index*3+1], k=mesh.indices[primitive_index*3+2];
const vec3 point=points[query_ids[tid]];
float epsilon_min_dist=mesh.average_edge_length*epsilon;
float epsilon_min_dist_sq=epsilon_min_dist*epsilon_min_dist;
int sliver=0;
"""
    + triangle
    + """
record_i[tid*3]=kind;record_i[tid*3+1]=local;record_i[tid*3+2]=sliver;
record_f[tid*13]=weight;
const vec3 unit=normalize(normal);
for(int axis=0;axis<3;++axis) {record_f[tid*13+1+axis]=unit[axis];record_f[tid*13+4+axis]=c[axis];}
record_f[tid*13+7]=dist;record_f[tid*13+8]=u;record_f[tid*13+9]=v;record_f[tid*13+10]=w;
float cosine=0;
if(kind==0) {
    if(local==0) cosine=dot(normalize(e0),normalize(e1));
    else if(local==1) cosine=dot(normalize(e2),normalize(-e0));
    else cosine=dot(normalize(-e1),normalize(-e2));
}
record_f[tid*13+11]=cosine;
record_f[tid*13+12]=length(normal)/(e0_norm_sq+e1_norm_sq+e2_norm_sq);
"""
)


@wp.func_native(triangle)
def triangle_native(
    id: wp.uint64,
    points: wp.array[wp.vec3],
    query_ids: wp.array[int],
    faces: wp.array[int],
    tid: int,
    epsilon: float,
    record_i: wp.array[int],
    record_f: wp.array[float],
): ...


@wp.kernel
def triangle_kernel(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    query_ids: wp.array[int],
    faces: wp.array[int],
    epsilon: float,
    record_i: wp.array[int],
    record_f: wp.array[float],
):
    triangle_native(mesh_id, points, query_ids, faces, wp.tid(), epsilon, record_i, record_f)


def trace(mesh, points, max_distance, epsilon=0.001, capacity=32):
    """Return every retained contributor; rerun explicitly if storage is too small."""
    count = len(points)
    while True:
        integers = wp.empty(count * capacity * 3, dtype=int, device=points.device)
        floats = wp.empty(count * capacity * 13, dtype=float, device=points.device)
        stats = wp.zeros(count * 4, dtype=int, device=points.device)
        values = wp.empty(count * 12, dtype=float, device=points.device)
        wp.launch(
            trace_kernel,
            count,
            inputs=[
                mesh.id,
                points,
                max_distance,
                epsilon,
                capacity,
                integers,
                floats,
                stats,
                values,
            ],
            device=points.device,
        )
        metadata = stats.numpy().reshape(count, 4)
        if np.any(metadata[:, 0] < 0):
            raise ValueError("Instrumented query failed to find a closest point")
        required = int(metadata[:, 0].max())
        if required <= capacity:
            return (
                metadata,
                values.numpy().reshape(count, 12),
                integers.numpy().reshape(count, capacity, 3),
                floats.numpy().reshape(count, capacity, 13),
            )
        capacity = required


def evaluate_triangles(mesh, points, query_ids, faces, epsilon=0.001):
    """Return Warp classifications, sliver decisions and contributions on named triangles."""
    count = len(faces)
    q = wp.array(query_ids, dtype=int, device=points.device)
    f = wp.array(faces, dtype=int, device=points.device)
    integers = wp.empty(count * 3, dtype=int, device=points.device)
    floats = wp.empty(count * 13, dtype=float, device=points.device)
    wp.launch(
        triangle_kernel,
        count,
        inputs=[mesh.id, points, q, f, epsilon, integers, floats],
        device=points.device,
    )
    return integers.numpy().reshape(count, 3), floats.numpy().reshape(count, 13)
