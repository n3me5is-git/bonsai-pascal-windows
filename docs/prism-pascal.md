# PrismML on Windows Pascal

This branch builds PrismML's `9470eb93d407b2f6457b18b5910e84c95a0bb041` for native sm_61 on GitHub Actions. It uses PrismML's PTQ1_0 decoder, built-in MTP implementation, Vision projector support and Web UI. The CUDA overlay keeps the original dispatch paths available in the same executable for comparisons.

| Launcher flag | Behavior on sm_61 |
| --- | --- |
| `-Ptq1Mmq` | Enables the Pascal DP4A tiles for PTQ1_0 prompt matmuls. Adapted from [Joris's PTQ1 patch](https://github.com/joris-sta/llama-cpp-pascal/tree/2c106ec878efa05c086b2309515c7ac2190df2bb/patches). |
| `-CudaGraphs decode` | Opts into CUDA graphs for small quantized batches. `force` permits capture without the narrow-batch filter. The default `auto` keeps PrismML's architecture gate. |
| `-FastCopy` | Enables the [ArtyomITA](https://github.com/ArtyomITA/bonsai2-ternary-pascal) Pascal path for aligned, non-overlapping F32 strided copies. |
| `-DisableConcatTile` | Disables PrismML's existing tiled transposed concat dispatch on Pascal for a control measurement. |
| `-GdnChunk 16` or `32` | Enables the Pascal FP32 chunk algorithm for eligible single-sequence GDN prefill. The default `off` uses PrismML's recurrent path. |
| `-Cache turbo3` | Enables the 3.5-bit rotated CUDA cache. Native compressed attention covers up to four query tokens. Larger prefill batches expand to temporary F16 buffers. |
| `-DraftTokens 0` | Passes `--spec-type none` explicitly. Values 1–3 opt into PrismML's built-in MTP head. |

From the extracted package, run the launcher with the local GGUF and its projector:

```powershell
.\start-prism-pascal.ps1 -Server .\llama-server.exe -Model .\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf -VisionProjector .\Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf -Context 8192 -DraftTokens 0
```

For prefill, keep the prompt, cache format, batch and context fixed, and repeat with `-Ptq1Mmq`. For decode, compare `-CudaGraphs decode` and `-FastCopy` individually using a fixed request. The bundled `measure-prefix.ps1` records cached and evaluated prompt tokens, time to first output and decode rate. Record dedicated and shared GPU memory during inference on Windows before increasing the configured context.

PrismML also exposes an experimental `LLAMA_MTP_PREFILL_LEAN=1` runtime setting. It overlaps the drafter's catch-up for eligible text-only, single-sequence prefill batches with the target's next batch. Compare draft depths 1, 2 and 3 first, then test this setting alone with the best depth. Repeat each case in a freshly started server and compare cold and warm timings separately.

The Turbo3 port keeps Buun's base signed Hadamard rotation and 3.5-bit storage layout. Buun's mean-centering, adaptive cache tiers and TCQ variants are outside this PrismML port. Performance and output parity against Q4 and the Buun build require a Pascal inference test. With Turbo3 and MTP together, the launcher uses Q4 for the draft context.

See the [combined PrismML Windows build](https://github.com/n3me5is-git/bonsai-pascal-windows/actions/runs/47367055305).
