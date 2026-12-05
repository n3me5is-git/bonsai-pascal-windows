# PrismML Windows Pascal profiles

This branch uses PrismML `f70247610e588c7f843349f769c9a6fe7f683695`, the source revision of release `prism-b12232-f702476`. GitHub Actions builds native `sm_61` binaries with CUDA 12.4. The Pascal, GDN and Turbo3 patches are applied before the profile options.

Copy `models.example.ini` to `models.ini` and update the GGUF paths. Start the server from the extracted package.

```powershell
.\llama-server.exe --host 127.0.0.1 --port 8080 --models-preset .\models.ini --models-max 1
```

Send the section name as `model` in a request to the OpenAI-compatible API. The router loads the requested model on demand and keeps one model process loaded at a time.

Use `bonsai-24k` (24,576 tokens) as the gateway's default. Clients can explicitly select `bonsai-16k` (16,384), `bonsai-32k` (32,768), or `bonsai-64k` (65,536). When calling the PrismML router directly, send `"model": "bonsai-24k"` to select the default profile. All four presets share the same GGUF files, use Turbo3 for the target KV cache and enable on-demand GPU vision with CPU fallback. Keep a conversation on the same profile to preserve its warm prefix.

Select `bonsai-9b` for the PQ2_0 model with its integrated three-token MTP drafter, or `gemma-e4b` for Gemma Q4_K_M with its separate two-token MTP drafter. Both use the tested 20,480-token context and have on-demand GPU vision enabled.

| INI key | Values |
| --- | --- |
| `cuda-fusion` | `auto` uses normal CUDA fusion policy. `off` disables the backend's general fusion checks. `matvec-off` disables the float and quantized matvec fusion checks. `ptq1-off` disables just the PTQ1_0 quantized matvec fusion check. |
| `cuda-pascal-ptq1-mmq` | `on` or `off` for the PTQ1_0 DP4A prefill path. |
| `cuda-pascal-gdn-chunk` | `off`, `16`, or `32` for eligible Gated DeltaNet prefill batches. |
| `cuda-pascal-graphs` | `auto`, `off`, `decode`, or `force`. |
| `cuda-pascal-fast-copy` | `on` or `off` for the aligned Pascal copy path. |
| `cuda-pascal-concat-tile` | `on` or `off` for tiled transposed concat. |
| `mtp-prefill` | `default`, `kv-only`, or `lean`. The two experimental values apply to eligible MTP prompt catch-up batches. `lean` also overlaps catch-up with the next target batch. |

Use the keys with a `--` prefix on the command line. The selected model process applies them to the backend at startup. Omit a key to inherit the existing environment. An explicit `auto` or `default` restores the backend's default for that option. Command-line values passed to the router take precedence over values in the INI file.

`spec-draft-window` bounds the draft KV history while prompt ingestion continues. The target model retains its configured context. Compare cold prefill, the first generated token, steady decode, acceptance and a chat edit before changing the daily profile. The example draft parameters are starting points for those comparisons.

## Experimental comparisons

- `spec-draft-prefill-tail = 512` ingests only the last 512 prompt tokens into a separate single-head MTP draft on a text-only request in a single slot. The target still sees the full prompt. Zero selects full ingestion. Use `mtp-prefill = default` or `kv-only` for this comparison. The reference for the draft tail and prompt row handling is [RDNA boosts PR 143](https://github.com/stew675/llama-cpp-rdna-boosts/pull/143).
- `spec-draft-skip-media = true` is an opt-in experiment for separate MTP contexts in single-slot servers. Embedding-only media batches stay in the target context. The drafter drops its preceding history and retains the target's last hidden row to resume on subsequent text. This prevents a large Qwen M-RoPE image from filling the bounded draft cache at one temporal position. Test the draft acceptance rate alongside peak VRAM and verify OCR output against a greedy run with MTP disabled.
- `cuda-pascal-ptq1-fusion-2col = on` enables the two-row tile for eligible fused two-column PTQ1_0 gate/up operations on sm_61, with `cuda-fusion = auto`. The branch keeps the original overlap checks and limits the experiment to plain, bias-free gates. The server logs the first actual launch. See [PrismML PR 310](https://github.com/PrismML-Eng/llama.cpp/pull/310) and [PR 511](https://github.com/PrismML-Eng/llama.cpp/pull/511).
- Use `mmproj-offload = false` in a profile, `--no-mmproj-offload` on the server, or `-VisionOnCpu` on the launcher to keep the multimodal projector on the CPU. Vision input remains available. Image encoding then uses CPU time, and the text model still uses its chosen GPU placement.

Compare each experiment separately against its own control. For the MTP tail, include a longer prompt, a completely cached repeat, an edit to a middle turn, and an image request to confirm the full-ingest fallback. Compare greedy token IDs and draft acceptance as well as timings.

## Qwen4 and routed experts

The Qwen4 build reads the original GGUF shards. Keep the primary and PLE shards next to each other on NVMe. The model uses the upstream Qwen4 tokenizer, chat template and PLE convolution. The GPU expert cache uses the upstream frequency-aware replacement policy.

The `qwen4-24k` preset selects the q8 KV control with 4 GiB of GPU expert cache and a 2,048-token microbatch. The `qwen4-24k-ssd` preset also maps expert weights on demand and uses the Pascal GDN and decode graph settings. Enable prefetch and staging independently when comparing experimental configurations.

| INI key | Behavior |
| --- | --- |
| `moe-ssd` | Maps the routed expert weights on CPU and excludes their ranges from the initial read-ahead. Use `load-mode = mmap`. The PLE table still follows `lazy-mode`. |
| `moe-prefetch-mib` | Batches the mapped ranges for selected cache misses into one read-ahead hint before an upload. The cap applies to each scheduler copy. Zero disables it. |
| `moe-stage-mib` | Adds a bounded page-locked host buffer per GPU for small expert-cache fills. The next GPU synchronization releases the buffer for reuse. Uploads outside the buffer budget follow the normal copy path. Zero disables it. |
| `moe-cache-mib` | Controls the device budget for resident experts. The log reports slot capacity per group. |
| `moe-prefill-pipeline` | Queue resident device copies before handling the host misses for that expert tensor. This lets any pending copies overlap the read-ahead hint and host staging. With `moe-stage-mib`, the prefill path may stage complete expert rows within the same pinned budget as decode. |
| `moe-io-profile` | Emit cumulative `moe_io` counters for routing waits, hits, transferred bytes, pinned bytes and hinted ranges. Use `--verbosity 5` when collecting diagnostics. Hinted bytes count requests to the OS, while route wait includes outstanding GPU work before selected IDs become available. |
| `spec-mtp-adaptive` | In a single-slot worker with only MTP, compare the cost per emitted token for zero, one and two proposals. Set `spec-draft-n-max = 2` and leave the minimum at one or below. Zero proposals for a step still retains the draft context. |
| `ple-prefetch-ahead-mib` | Issue bounded page-cache hints for the next text microbatch while the current microbatch runs. Try 32 MiB with `batch-size = 4096` and `ubatch-size = 2048`. A 2,048-token logical batch leaves no second microbatch in that configuration. |
| `moe-expert-pack` | Map a version 2 expert sidecar for small-batch GPU expert-cache misses. Layer weights are stored as page-aligned expert records, preserving their original quantized bytes. The GGUF remains the source for model metadata and bulk prefill. |
| `cuda-pascal-qsa-sparse` | With Turbo3 on sm_61, compact the QSA mask and read only selected rows in decode and verification batches of up to four queries. The compact path starts when the KV span is at least twice the selection budget. An overflowing list falls back to the full mask. |
| `cuda-pascal-dp4a-attn` | On sm_61, enable the native DP4A GQA attention port for matching Q8_0, Q4_0 or Q4_1 caches, 128/256 head widths and up to eight queries. The implementation is adapted from [Kenneth Perry's Pascal patch series](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations) and uses the existing dispatch for other shapes. |

The streaming option uses the file mapping and the Windows page cache. It leaves expert selections and weight bytes intact. The optional staging buffer comes from the same host-buffer backend used for other GPU transfers.

Generate a sidecar with `python pack-moe-experts.py --out qwen4-experts.pack shard-1.gguf shard-2.gguf` using the Python `gguf` package. The tool can pack selected layers with `--layers 0 1`. Budget extra disk space for the duplicated expert weights. The reader checks the entry bounds, tensor metadata, and the first, middle and last expert bytes against the original tensors. Layers absent from a partial pack continue reading from GGUF. Use the same model shards when generating and opening the pack.

The two Pascal attention switches are opt-in. Use separate A/B pairs for Turbo3 QSA and conventional quantized KV. Check the activation line in the server log for each test. The changes target decode and verification, with bulk prefill still using the existing kernels.

Compare first-token latency on a fresh process, prefill on a longer document, decode and the remaining system RAM. This distinguishes the cost of initial disk reads from a warmed expert cache. For a separate KV experiment, set matching `turbo3` K/V types on a single fully offloaded CUDA target. The QSA index keys stay in `q8_0` so they support reading and updating individual slots. Test the vision path with the matching Qwen4 projector and `mmproj-gpu-on-demand = true`. The example text profiles load without a projector.
# Workstation resource controls

In router mode, `--pause-on-process game.exe,game2.exe` unloads model workers while any listed Windows process is running. Names match executable basenames. Admission resumes when the list is clear. During a pause the model API and its health endpoint return HTTP 503 with `Retry-After`. A request already in progress may end when its model unloads.

`--router-control-port 18081` enables a separate listener bound to `127.0.0.1`. A companion app can call `GET /router/availability` and `POST /router/availability` on this port. Send `{"available":false,"ttl_seconds":30}` to pause temporarily and refresh the lease as needed. Send `{"available":true}` to clear the companion's pause. A running process on the pause list still keeps models paused. The model listener can independently bind to `0.0.0.0` and has no access to the local control routes. If the router has an API key, use it for the control requests too.

## On-demand vision projector

Add `--mmproj-gpu-on-demand` or use the launcher's `-VisionGpuOnDemand` with a projector file. The projector stays registered on CPU. For an uncached image, the server can temporarily load the GPU projector and release it after encoding. `--mmproj-gpu-reserve-mib` keeps a configurable memory margin (512 MiB by default). The CPU path handles images when memory is tight, and handles audio and multimodal batching.

