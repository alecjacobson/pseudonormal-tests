"""Evaluate isolated diagnostic changes with Warp's native float arithmetic."""

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func_native("""
using namespace wp;
const vec3 e0=b[tid]-a[tid],e1=c[tid]-a[tid],e2=c[tid]-b[tid];
const float cosine[3]={dot(normalize(e0),normalize(e1)),dot(normalize(e2),normalize(-e0)),dot(normalize(-e1),normalize(-e2))};
for(int i=0;i<3;++i) {
    out[tid*9+i]=cosine[i];out[tid*9+3+i]=acosf(cosine[i]);
    out[tid*9+6+i]=acosf(wp::clamp(cosine[i],-1.0f,1.0f));
}
""")
def angles_native(
    a: wp.array[wp.vec3], b: wp.array[wp.vec3], c: wp.array[wp.vec3], tid: int, out: wp.array[float]
): ...


@wp.kernel
def angles_kernel(
    a: wp.array[wp.vec3], b: wp.array[wp.vec3], c: wp.array[wp.vec3], out: wp.array[float]
):
    angles_native(a, b, c, wp.tid(), out)


@wp.func_native("""
using namespace wp;
vec3 accumulated;
for(int i=offsets[tid];i<offsets[tid+1];++i) accumulated+=weights[i]*normals[i];
const float value=dot(accumulated,queries[tid]-closest[tid]);
out[tid]=value>0.0f?-1:1;
out_normal[tid]=accumulated;
out_dot[tid]=value;
""")
def sum_native(
    offsets: wp.array[int],
    weights: wp.array[float],
    normals: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    tid: int,
    out: wp.array[int],
    out_normal: wp.array[wp.vec3],
    out_dot: wp.array[float],
): ...


@wp.kernel
def sum_kernel(
    offsets: wp.array[int],
    weights: wp.array[float],
    normals: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    out: wp.array[int],
    out_normal: wp.array[wp.vec3],
    out_dot: wp.array[float],
):
    sum_native(offsets, weights, normals, queries, closest, wp.tid(), out, out_normal, out_dot)
