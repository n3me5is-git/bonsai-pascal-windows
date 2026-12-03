# Bonsai on Windows Pascal

GitHub-hosted Windows builds of the [PrismML llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) for NVIDIA Pascal compute capability 6.1. The workflow fetches pinned upstream source and community patches at build time.

| Artifact profile | Intended comparison |
| --- | --- |
| `bonsai25-baseline` | Bonsai 2.5 27B PTQ1_0 with the official MTP checkpoint and its matching Vision projector. Fresh sm_61 build of PrismML b12232. |
| `bonsai2-9b-artyom` | [ArtyomITA's GTX 1080 patch](https://github.com/ArtyomITA/bonsai2-ternary-pascal) for Bonsai 2 9B PQ2_0 with MTP. |
| `bonsai2-27b-killy` | [Killy's GTX 1080 Ti patch](https://github.com/killy-netsphere/bonsai2-1080ti) for Bonsai 2 27B PQ2_0 and its external drafter. Follow the author's model and runtime flags. |

Open **Actions**, select a run and download the artifact for your profile. Extract each artifact into its own folder. The ZIP includes the engine, `llama-bench`, runtime DLLs, source revision and SHA-256 checksums. Download model weights and projectors from their respective authors.

The hosted runner verifies compilation and checks that the CUDA DLL contains native `sm_61` code. Inference, Vision, and performance must be verified on a Pascal GPU. For a useful comparison, keep the same GGUF, prompt, context, Vision projector and MTP setting, and record prompt evaluation time, generation rate and dedicated/shared GPU memory. Treat the older patched profiles as their own model configurations.

A separate [PTQ1_0/Turbo3 Pascal patch series](https://github.com/joris-sta/llama-cpp-pascal) is relevant to long-context Bonsai 27B. It depends on a different base fork and is not included in these builds.
