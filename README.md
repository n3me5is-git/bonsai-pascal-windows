# Bonsai on Windows Pascal

GitHub-hosted Windows builds of the [PrismML llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) for NVIDIA Pascal compute capability 6.1. The workflow fetches pinned upstream source and community patches at build time.

| Artifact profile | Intended comparison |
| --- | --- |
| `bonsai25-baseline` | Bonsai 2.5 27B PTQ1_0 with the official MTP checkpoint and its matching Vision projector. Fresh sm_61 build of PrismML b12232. |
| `bonsai2-9b-artyom` | [ArtyomITA's GTX 1080 patch](https://github.com/ArtyomITA/bonsai2-ternary-pascal) for Bonsai 2 9B PQ2_0 with MTP. |
| `bonsai2-27b-killy` | [Killy's GTX 1080 Ti patch](https://github.com/killy-netsphere/bonsai2-1080ti) for Bonsai 2 27B PQ2_0 and its external drafter. Follow the author's model and runtime flags. |

Download the Windows ZIPs and SHA-256 checksums from [Releases](https://github.com/n3me5is-git/bonsai-pascal-windows/releases). The underlying build artifacts are also available in **Actions**. Extract each package into its own folder. The ZIP includes the engine, `llama-bench`, runtime DLLs, source revision and SHA-256 checksums. Download model weights and projectors from their respective authors.

The hosted runner verifies compilation and checks that the CUDA DLL contains native `sm_61` code. Inference, Vision, and performance must be verified on a Pascal GPU. For a useful comparison, keep the same GGUF, prompt, context, Vision projector and MTP setting, and record prompt evaluation time, generation rate and dedicated/shared GPU memory. Treat the older patched profiles as their own model configurations.

## Joris PTQ1_0 and Turbo3

The [unified Pascal preview workflow](.github/workflows/build-joris.yml) applies all five [Joris patches](https://github.com/joris-sta/llama-cpp-pascal) to `spiritbuun/buun-llama-cpp@1e50db7be8e87d80d660f6ea18e01f2a599ffcba`. [The rebase preflight](https://github.com/n3me5is-git/bonsai-pascal-windows/actions/runs/47219056699) verified all five resolved patches and the Windows overlay. The original preview used `e87f2da`. The preview adds an opt-in Artyom strided-copy port and an independent Pascal switch for the resident tiled concat path used by Killy's approach. See [runtime switches](docs/runtime-switches.md) and the [optimization plan](docs/optimization-plan.md). The author tested Bonsai 2 27B using the patched engine on Pascal. Bonsai 2.5, Vision and MTP are separate compatibility checks.

For prefill, compare the patched binary with `GGML_CUDA_PTQ1_PASCAL_MMQ=off` and `=on`, with the same model, cache, batch, request and fresh slot. This toggle isolates the DP4A prefill kernel. Compare decode separately using the PTQ1 GEMV switch, then compare Turbo3 cache with the chosen baseline cache. Check output parity with deterministic sampling and no draft before enabling MTP. Use a second measurement with the same prefix and a short follow-up to distinguish new-token prefill from history replay. Record time to first token and the number of prompt tokens actually evaluated.

### Tuning order for a single 8 GB Pascal card

1. Measure the cold prefill and a short follow-up at an allocated 32K with the same model, projector, and sampling settings. Also test with 8K or 24K actually occupied. Measure dedicated and shared GPU memory, and distinguish prompt-cache replay from kernel throughput.
2. Keep the compact PTQ1_0 weights and the same Q4 K/V cache when comparing the stock and patched engines. The stock [MMQ dispatch](https://github.com/PrismML-Eng/llama.cpp/blob/f70247610e588c7f843349f769c9a6fe7f683695/ggml/src/ggml-cuda/mmq.cu) gates PTQ1_0 MMQ on Turing MMA. The Joris patch adds a Pascal DP4A path that decodes the ternary weights into the shared Q8 tile. Sweep microbatch 128, 256, and 512 only after establishing a baseline without shared-memory growth.
3. Compare MTP off and draft maxima of 1 and 2. Joris's dedicated PTQ1 GEMV accepts at most four activation columns on supported dense shapes. A deeper draft may leave that kernel's fast path or increase memory pressure. Check accepted drafts, actual decode throughput and end-to-end time.
4. Test Turbo3 as a separate change, with source-grounded questions at different context depths and an image. Turbo3 changes KV precision and targets attention cost. It does not repair lost cache-prefix reuse. Verify quality before using it for OCR or document extraction.

Run [the prefix measurement script](scripts/measure-prefix.ps1) against a running server to distinguish prefill throughput, warm prefix reuse and time to first output.
