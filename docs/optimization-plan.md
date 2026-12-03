# Pascal 8 GB optimization plan

Target: Bonsai 2.5 27B PTQ1_0 with Vision and 32K on Windows and a single sm_61 GPU. Secondary target: Bonsai 2 9B PQ2_0 MTP. Optimize time to first useful output as well as decode throughput.

## Unified preview

The Joris tree includes DP4A/MMQ prefill, a small-column PTQ1 GEMV, a chunked recurrent path, compressed attention and checkpoint changes. [CI integration audit](https://github.com/n3me5is-git/bonsai-pascal-windows/actions/runs/47202097816) shows that the historical Artyom and Killy patches cannot be applied wholesale. The preview ports the single-tensor Artyom strided copy behind an opt-in and guards Pascal, F32, alignment and nonoverlap. It exposes the existing Buun tiled prefix transpose as a separate switch for the shape exploited by Killy. It leaves the old alternative MTP loader and competing attention and GDN implementations out of the preview pending individual ports and correctness checks. The historical Windows artifacts are independently available for comparisons.

Humming FP8 is reserved for Ampere in the source dispatcher. The Pascal-only build retains the host ABI with unsupported-shape stubs so the Ampere translation units do not prevent sm_61 compilation. Unexpected direct calls abort explicitly. This build is intended for Pascal.

## High-value experiments

| Priority | Candidate | Gate |
| --- | --- | --- |
| 1 | Cache the exact common prefix and preserve recurrent state at turn boundaries. Reuse an existing checkpoint only when KV and recurrent state agree on the prefix. Keep a bounded host checkpoint budget. | Cold and warm variants of the same request, matching deterministic answers, actual tokens reprocessed, time to first token, RSS. |
| 2 | Budget GPU memory before adding draft buffers or enlarging prefill batches. In Windows prefer adapter-local WDDM budget telemetry as an additional input rather than inferring residency from total VRAM. Keep a single slot and preserve the 32K target. | Dedicated/shared usage and prompt throughput with Vision and 8K/24K occupied; avoid overflow onto shared RAM. |
| 3 | Prefer the Joris PTQ1 DP4A path for prefill on sm_61. Sweep microbatch 128/256/512 and separately measure the copy and concat switches on exact shapes. | No output mismatch on focused greedy tests; record both warm and cold latency for the same prompts. |
| 4 | Tune draft depth to measured end-to-end benefit rather than acceptance alone. The PTQ1 fast GEMV supports small verification widths; larger drafts can hit a different kernel. Start with fixed 0/1/2 before considering an adaptive controller using recent verify time and accepted tokens. | Same target model and greedy regression tests with and without drafting; record time per accepted token, peak VRAM and output rate. |
| 5 | Try Turbo3 separately at 32K. Test image questions and retrieval at different prefix depths. | No unacceptable accuracy drift; validate tail handling and unsupported shapes. |

The default priority is 32K Vision on the ternary model. Layering a disk cache onto the active request would not reduce latency when the prefix can stay in VRAM. A disk tier can make sense for saved sessions when its reload time beats measured recomputation. Hybrid cache restoration must restore the recurrent state at the same token boundary as the attention cache. vLLM documents this alignment and GPU/CPU tiering for hybrid models. [KV offload reference](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/) · [WDDM memory budget](https://learn.microsoft.com/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info) · [Dynamic speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/)

## Other implementations worth comparing

- sudoingX's PTQ1 mat-vec packs Q8 activations into aligned planes and reuses them across output rows. It uses DP4A and maintains an accumulation order intended to be invariant across verification widths. The reported measurements are from an RTX 3060. Compare this as an alternative small-width dispatch against Joris's packed-activation GEMV. The producer and consumer of the activation buffer must agree on layout. [Kernel source](https://github.com/sudoingX/llama.cpp/blob/pr-ptq1-mmv/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh) · [Measurements](https://github.com/matt-fell-ai/bonsai2-small-gpu)
- BitPrefill uses shape-adaptive selection across compiled prefill tile configurations. The CUDA kernel uses INT4 Tensor Cores. Transfer the selection idea by profiling Pascal DP4A candidates at several prompt batch sizes. [BitPrefill paper](https://arxiv.org/abs/2611.26657)
- xyz-llama caches CUDA graphs by speculative round shape and has a RAM-backed prompt cache with an optional SSD tier. Its specialized runtime is tested on Ada and requires CUDA 13. The pinned Buun engine already caches graph instances by shape for alternating verification widths. The launcher exposes its Pascal opt-in as `-CudaGraphs force`. Profile recapture and prefill with it enabled before porting Artyom's decode-only batch gate. Evaluate SSD snapshots only for restarted or evicted sessions. [xyz-llama](https://github.com/xyznq1/xyz-llama) · [Prism prompt disk cache fork](https://github.com/qqkzlm/llama-cpp-prompt-disk-cache)
- The official 2.5 27B PQ2_0 band is a useful prefill control if the weights and 32K cache stay resident. PrismML reports faster prompt evaluation on many devices with PQ2_0 and favors PTQ1_0 for decode on CUDA. Measure both prices in memory and time on sm_61. [PrismML format selection](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/MODEL-FORMATS.md)

## MoE is a separate workload

Dense Bonsai activates every language layer and has no routed experts. For a MoE use the source's existing CUDA expert-cache facilities before writing a new cache. Keep fixed layers, the router and a bounded hot expert set resident, stage only missed routed experts, and measure transferred bytes and stall time as well as hit rate. The tiny decode batch and long prefill may favor different placement. Keep an explicit host memory budget on 16 GB systems; file-backed SSD storage solves capacity at the cost of miss latency. Compare PolyStrata's documented CUDA 12 Pascal route on a supported model as a separate baseline. [llama.cpp MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) · [PolyStrata Pascal](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/OLDER_GPUS.md)

`scripts/measure-prefix.ps1` supplies a synthetic, loopback-only run with a seeded prefix, a warm suffix and the same suffix forced cold. It records server prompt timing, cached tokens, TTFT and an output digest. It does not evaluate vision quality or automatically tune the server.
