"""Port isolated Pascal paths onto the pinned Joris build, with checked anchors."""

import argparse
from pathlib import Path
import re


def replace_once(text, old, new, label):
    if text.count(old) != 1:
        raise ValueError(f"{label}: expected exactly one matching source anchor")
    return text.replace(old, new, 1)


def rewrite(path, old, new):
    text = path.read_text(encoding="utf-8")
    path.write_text(replace_once(text, old, new, str(path)), encoding="utf-8", newline="\n")


# Strided-copy kernel from ArtyomITA/bonsai2-ternary-pascal, MIT.
# Only the one-copy path is enabled. Shared graph fusion remains upstream.
FAST_COPY = r"""
// I7-F3: F32 strided copy with 32-bit fastdiv indices (cpy_scalar divides in int64: ~6.4 us for 24k floats),
// up to 4 copies with the same shapes and strides in one launch (blockIdx.y). A copy: same bits.
struct w1_cpy_ptrs {
    const char * src[4];
    char *       dst[4];
};

static __global__ void w1_cpy_f32_strided(const w1_cpy_ptrs p, const uint32_t ne,
        const uint3 ne00, const uint3 ne01, const uint3 ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const uint3 ne10, const uint3 ne11, const uint3 ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ne) {
        return;
    }
    const uint2 s0 = fast_div_modulo(i,    ne00);
    const uint2 s1 = fast_div_modulo(s0.x, ne01);
    const uint2 s2 = fast_div_modulo(s1.x, ne02);
    const uint2 d0 = fast_div_modulo(i,    ne10);
    const uint2 d1 = fast_div_modulo(d0.x, ne11);
    const uint2 d2 = fast_div_modulo(d1.x, ne12);
    const int64_t xo = s0.y*nb00 + s1.y*nb01 + s2.y*nb02 + s2.x*nb03;
    const int64_t yo = d0.y*nb10 + d1.y*nb11 + d2.y*nb12 + d2.x*nb13;
    *(float *) (p.dst[blockIdx.y] + yo) = *(const float *) (p.src[blockIdx.y] + xo);
}

// false: not handled, the caller keeps ggml_cuda_cpy. Contiguous and transposable copies keep their own paths.
static bool w1_cpy_f32_fast(cudaStream_t stream, const ggml_tensor * const * srcs, ggml_tensor * const * dsts, const int n) {
    static const bool enabled = [] {
        const char * flag = std::getenv("GGML_CUDA_PASCAL_FAST_CPY");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || n != 1 || ggml_cuda_info().devices[ggml_cuda_get_device()].cc != 610) {
        return false;
    }
    const ggml_tensor * s = srcs[0];
    const ggml_tensor * d = dsts[0];
    if (!s || !d || !s->data || !d->data) {
        return false;
    }
    const int64_t ne = ggml_nelements(s);
    const uintptr_t src = reinterpret_cast<uintptr_t>(s->data);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(d->data);
    if ((src | dst) % alignof(float) != 0 ||
            (src <= dst ? dst - src < ggml_nbytes(s) : src - dst < ggml_nbytes(d))) {
        return false;
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (s->nb[dim] % alignof(float) != 0 || d->nb[dim] % alignof(float) != 0) {
            return false;
        }
    }
    if (s->type != GGML_TYPE_F32 || d->type != GGML_TYPE_F32 || ne == 0 || ne != ggml_nelements(d) ||
            ne > INT_MAX || (ggml_is_contiguous(s) && ggml_is_contiguous(d)) ||
            (s->nb[1] == (int64_t) sizeof(float) && s->ne[3] == 1 && s->nb[2] == s->ne[0]*s->ne[1]*(int64_t) sizeof(float))) {
        return false;
    }
    w1_cpy_ptrs p;
    for (int k = 0; k < n; ++k) {
        p.src[k] = (const char *) srcs[k]->data;
        p.dst[k] = (char *) dsts[k]->data;
    }
    const int bs = 256;
    const dim3 grid((ne + bs - 1)/bs, n, 1);
    w1_cpy_f32_strided<<<grid, bs, 0, stream>>>(p, (uint32_t) ne,
        init_fastdiv_values(s->ne[0]), init_fastdiv_values(s->ne[1]), init_fastdiv_values(s->ne[2]), s->nb[0], s->nb[1], s->nb[2], s->nb[3],
        init_fastdiv_values(d->ne[0]), init_fastdiv_values(d->ne[1]), init_fastdiv_values(d->ne[2]), d->nb[0], d->nb[1], d->nb[2], d->nb[3]);
    return true;
}

"""


def patch_cuda_dispatch(cuda):
    source = cuda / "ggml-cuda.cu"
    anchor = "static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {"
    rewrite(source, anchor, FAST_COPY + anchor)

    original = """        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;"""
    dispatch = """        case GGML_OP_DUP:
        case GGML_OP_CONT:
            if (!w1_cpy_f32_fast(ctx.stream(), &dst->src[0], &dst, 1)) {
                ggml_cuda_dup(ctx, dst);
            }
            break;
        case GGML_OP_CPY:
            if (!w1_cpy_f32_fast(ctx.stream(), &dst->src[0], &dst->src[1], 1)) {
                ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            }
            break;"""
    rewrite(source, original, dispatch)


def patch_decode_graphs(cuda):
    source = cuda / "ggml-cuda.cu"
    signature = "static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph, int64_t * n_tokens) {"
    if signature not in source.read_text(encoding="utf-8"):
        signature = "static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {"
    rewrite(source, signature, signature + """
    // ArtyomITA's small-batch capture policy, as a separate Pascal mode.
    static const bool decode_only = [] {
        const char * flag = std::getenv("GGML_CUDA_PASCAL_DECODE_GRAPHS");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const bool require_narrow = decode_only &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc == 610;
""")
    anchor = """        if (node->op == GGML_OP_MUL_MAT_ID) {
            // under these conditions, the mul_mat_id operation will need to synchronize the stream, so we cannot use CUDA graphs"""
    gate = """        if (require_narrow && node->op == GGML_OP_MUL_MAT &&
                node->src[0] && node->src[1] && ggml_is_quantized(node->src[0]->type) &&
                node->src[1]->ne[1] > 8) {
            return false;
        }

"""
    rewrite(source, anchor, gate + anchor)


def patch_concat(cuda):
    # Buun already has a tiled prefix transpose. Killy's narrow concat
    # optimization uses this shape. Reuse the resident kernel and make its
    # Pascal dispatch independently switchable instead of adding a duplicate.
    anchor = "static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {"
    rewrite(cuda / "concat.cu", anchor, anchor + """
    static const bool pascal_tile_enabled = [] {
        const char * flag = std::getenv("GGML_CUDA_PASCAL_CONCAT_TILE");
        return !flag || std::strcmp(flag, "0") != 0;
    }();
    const bool use_prefix_tile = pascal_tile_enabled ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc != 610;""")
    rewrite(cuda / "concat.cu",
            "} else if (dim == 0 && src0->ne[2] == 1",
            "} else if (use_prefix_tile && dim == 0 && src0->ne[2] == 1")


def patch_moe_host_memory(cuda):
    source = cuda / "moe-zc-share.cu"
    if not source.exists():
        return

    # A CUDA backend DLL cannot link back to the GGML backend registry on
    # Windows. Query the operating system for the only value needed here.
    rewrite(source, '#include "moe-zc-share.cuh"\n', """#include "moe-zc-share.cuh"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
""")
    original = """        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        size_t free = 0, total = 0;
        if (cpu) {
            ggml_backend_dev_memory(cpu, &free, &total);
        }
        g_zc.budget = std::max(g_zc.budget, total / 2);"""
    windows = """#if defined(_WIN32)
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        // Keep host-pinned expert weights within half the available physical
        // RAM. An explicit GGML_MOE_ZC_SHARE_GB still overrides this limit.
        g_zc.budget = GlobalMemoryStatusEx(&memory) ?
            (std::min)(g_zc.budget, size_t(memory.ullAvailPhys / 2)) : 0;
#else
""" + original + "\n#endif"
    rewrite(source, original, windows)


def patch_humming_build(cuda):
    # Pascal cannot compile the Ampere Humming kernels. Retain the host
    # link contract and report unsupported shapes, letting the existing
    # dispatch choose its fallback. Unexpected calls fail explicitly.
    declarations = []
    headers = ("humming-fp8.cuh", "humming-fp8-block.cuh")
    for header in headers:
        declarations.extend(re.findall(
            r"(?m)^(bool|void) (ggml_cuda_humming_\w+)\(([^;]*)\);",
            (cuda / header).read_text(encoding="utf-8"),
        ))
    if len(declarations) != 15:
        raise ValueError(f"Unexpected Humming ABI: {len(declarations)} functions")
    lines = [f'#include "{name}"' for name in headers]
    for result, name, args in declarations:
        body = 'return false;' if result == 'bool' else 'GGML_ABORT("Humming FP8 is unavailable in this Pascal build");'
        lines.append(f"{result} {name}({args}) {{ {body} }}")
    (cuda / "pascal-humming-stubs.cu").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    anchor = '    file(GLOB   GGML_SOURCES_CUDA "*.cu")'
    rewrite(cuda / "CMakeLists.txt", anchor, anchor + """
    list(FILTER GGML_SOURCES_CUDA EXCLUDE REGEX "/humming-fp8(-block)?[.]cu$")""")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    cuda = parser.parse_args().source / "ggml/src/ggml-cuda"
    for name in ("ggml-cuda.cu", "concat.cu"):
        file = cuda / name
        source = file.read_text(encoding="utf-8")
        file.write_text("#include <cstdlib>\n#include <cstring>\n" + source, encoding="utf-8", newline="\n")
    patch_cuda_dispatch(cuda)
    patch_decode_graphs(cuda)
    patch_concat(cuda)
    patch_moe_host_memory(cuda)
    patch_humming_build(cuda)


if __name__ == "__main__":
    main()
