"""Apply the pinned Joris series to the baseline or the November Buun revision."""

import argparse
from pathlib import Path
import subprocess
import tempfile


NOVEMBER_BUUN = "1e50db7be8e87d80d660f6ea18e01f2a599ffcba"
BASELINE_BUUN = "e87f2da550c30e882b9711f75b4c6c6ef6094f42"
TURBO3_PATCH = "0001-turbo3-hard-native-compressed-KV-flash-attention-til.patch"
DP4A_PATCH = "0002-ptq1-Pascal-DP4A-matmul-kernels-and-quantize-fusion-.patch"
GDN_PATCH = "0003-gdn-chunk-staged-gated-delta-net-kernel-for-pre-tens.patch"
KV_PATCH = "0004-kv-per-layer-q8_0-cache-pinning-kv-q8-layers-on-the-.patch"


def november_turbo3_patch(patch):
    # The upstream FP16 40-wide tiles were retuned. Joris inserts three
    # single-column cases immediately above them. Match the new context
    # without reverting any upstream tuning or changing those Pascal cases.
    beginning = "+    GGML_CUDA_FATTN_TILE_CONFIG_CASE(512, 512, 1, 64, 2, 64, 64)\n"
    old = (
        beginning
        + "     GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  2,  64, 2,  64,  40)\n"
        + "     GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2,  64,  40)\n"
        + "     GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 256, 2,  64,  40)\n"
    )
    new = (
        beginning
        + "     GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  2, 128, 3, 128,  40)\n"
        + "     GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2, 128,  40)\n"
        + "     GGML_CUDA_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 128, 3, 128,  40)\n"
    )
    if patch.count(old) != 1:
        raise ValueError("Unexpected original Turbo3 tile-table context")
    return patch.replace(old, new, 1)


def november_dp4a_patch(patch):
    # Buun added routed-expert arguments to the generic fusion struct.
    # Place the Pascal include after the complete struct as before.
    include = '+#if !defined(GGML_USE_HIP)\n+#include "mmvq-ptq1-pascal.cuh"\n'
    old = (
        "     bool prefetch_weights = false; // immutable dense weights only\n"
        + " };\n \n"
        + include
    )
    new = "     ggml_moe_cpu_share_args share;\n };\n \n" + include
    if patch.count(old) != 1:
        raise ValueError("Unexpected original DP4A include context")
    patch = patch.replace(old, new, 1)

    # The dense Pascal path owns its activation format. Keep it before
    # Buun's shared Q8 cache. MoE and the other fallback paths still use it.
    pool = "     ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);\n"
    old = "+#endif\n" + pool + " #if !defined(GGML_USE_HIP)\n     if (fp8_marker) {\n"
    new = (
        "+#endif\n" + pool + " \n"
        + "     // Shared-quantize cache: reuse an earlier quantization when the same src1 tensor is\n"
    )
    if patch.count(old) != 1:
        raise ValueError("Unexpected original DP4A dispatch context")
    return patch.replace(old, new, 1)


def november_gdn_patch(patch):
    # Buun's new row-stride argument is used only for the indexed-state
    # fallback. The Pascal staged and chunked guards still exclude input_rows.
    hunk_context = (
        (
            "         const int32_t * input_rows = nullptr) {\n"
            "-    //TODO: Add chunked kernel for even faster pre-fill\n",
            "         const int32_t * input_rows = nullptr, int64_t state_row_stride = 0) {\n"
            "-    //TODO: Add chunked kernel for even faster pre-fill\n",
        ),
        (
            "+#endif\n"
            "         switch (S_v) {\n"
            "             case 16:\n"
            "                 ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, sum_eps_t>, launch_params,\n",
            "+#endif\n"
            "         // input_rows (the skipped GET_ROWS source, or the narrow 3-node match) reads the state\n"
            "         // through the cache rows for any S_v / keep_rs; everything else uses the plain form\n"
            " #define GDN_LAUNCH(SV_) \\\n",
        ),
        (
            "             if (hsk != 192 && hsk != 320 && hsk != 576 && hsk != hsv) continue;\n",
            "             if (hsk != 96 && hsk != 192 && hsk != 320 && hsk != 576 && hsk != hsv) continue;\n",
        ),
        (
            "     test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,  false, false, 2048));\n"
            " \n"
            "     // q8_0 KV cases with long context (decode and prompt)\n",
            "     test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));\n"
            " \n"
            "     // q8_0 KV cases with long context (decode and prompt)\n",
        ),
    )
    for old, new in hunk_context:
        if patch.count(old) != 1:
            raise ValueError(f"Unexpected original GDN context: {old.splitlines()[0]}")
        patch = patch.replace(old, new, 1)
    return patch


def november_kv_patch(patch):
    # Keep upstream's separate persistence switches and NextN KV constructor,
    # adding the per-layer Q8 and budget parameters around them.
    hunk_context = (
        ("     add_opt(common_arg(\n         {\"--cache-receipt\"},\n         \"attach a cache receipt (keyed chained block-hash divergence hint) to responses (default: disabled)\",\n",
         "     add_opt(common_arg(\n         {\"--resume-no-host-cache\"},\n         \"--resume for the slots only: the conversations held in the host prompt cache are neither saved nor restored, \"\n"),
        ("     std::string hostname      = \"127.0.0.1\";\n",
         "     std::string public_path   = \"\";                                                                         // NOLINT\n"),
        ("     std::string media_path; // path to directory for loading media files\n \n     // Cache receipt: untrusted divergence-location hint\n",
         "     bool        resume_no_host_cache = false; // save and restore the slots only, not the host prompt cache\n     std::string media_path; // path to directory for loading media files\n \n"),
        ("+        /*.kv_q8_layers =*/ params.kv_q8_layers,\n     };\n \n     switch (arch) {\n",
         "+        /*.kv_q8_layers =*/ params.kv_q8_layers,\n     };\n \n     // MTP draft context whose NextN block attends densely: plain attention cache over the nextn layer(s) only\n"),
    )
    for old, new in hunk_context:
        if patch.count(old) != 1:
            raise ValueError(f"Unexpected original KV context: {old.splitlines()[0]}")
        patch = patch.replace(old, new, 1)
    return patch


def apply_patches(source, patch_dir):
    git = ["git", "-C", str(source)]
    revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if revision not in (BASELINE_BUUN, NOVEMBER_BUUN):
        raise ValueError(f"No reviewed Joris patch base for {revision}")

    patches = sorted(patch_dir.glob("*.patch"))
    if len(patches) != 5 or patches[0].name != TURBO3_PATCH:
        raise ValueError("Unexpected Joris patch series")

    adaptations = {
        TURBO3_PATCH: november_turbo3_patch,
        DP4A_PATCH: november_dp4a_patch,
        GDN_PATCH: november_gdn_patch,
        KV_PATCH: november_kv_patch,
    }
    with tempfile.TemporaryDirectory() as work:
        for patch in patches:
            patch_path = patch.resolve()
            if revision == NOVEMBER_BUUN and patch.name in adaptations:
                patch_path = Path(work) / patch.name
                adapted = adaptations[patch.name](patch.read_text(encoding="utf-8"))
                patch_path.write_text(adapted, encoding="utf-8", newline="\n")
            print(f"Applying {patch.name}", flush=True)
            subprocess.run(git + ["apply", "--index", str(patch_path)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("patch_dir", type=Path)
    args = parser.parse_args()
    apply_patches(args.source, args.patch_dir)
