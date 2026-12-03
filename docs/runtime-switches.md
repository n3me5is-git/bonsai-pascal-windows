# Runtime switches for the unified Pascal preview

Use [the PowerShell launcher](../scripts/start-joris.ps1) with the same `llama-server.exe`. Restart between trials. The CUDA dispatchers cache their settings and the server retains model and KV state.

| Launcher argument | Function |
| --- | --- |
| `-Prefill auto/on/off` | Joris PTQ1_0 prefill with Pascal DP4A. The current source uses the same policy for auto and on. |
| `-Decode auto/on/off` | Joris PTQ1_0 decode on supported dense shapes. The current source uses the same policy for auto and on. |
| `-DecodeMulti` | Opt into Joris's alternate PTQ1 verification kernel on supported widths of 2–4 columns. |
| `-Recurrent auto/off/staged` and `-GdnChunk auto/off/16/32` | Joris's recurrent path and optional chunk-size override. |
| `-Cache q4_0/q8_0/turbo3/f16` | KV format. The launcher enables flash attention. |
| `-DraftTokens 0/1/2/3` | MTP maximum width. Zero leaves drafting off. Requires a compatible MTP checkpoint. |
| `-HostCacheMiB N` | Explicit host prompt-cache budget. Zero disables it. |
| `-CheckpointMaxMiB N` | Joris's separate automatic context checkpoint capture limit. Zero disables capture and minus one inherits the host-cache setting. |
| `-Q8Layers '3,7,11'` | Joris's per-layer K/V pinning at Q8_0. Only use confirmed zero-based full-attention layers with a fixed base cache format. The engine validates the indices and rejects dynamic VBR. |
| `-CudaGraphs auto/off/decode/force` | Use the engine default, disable capture, restrict Pascal capture to small quantized batches, or allow the engine's full capture policy. Decode excludes graphs containing a quantized matmul with more than eight activation columns. |
| `-FastCopy` | Opt into the port of ArtyomITA's single-copy Pascal F32 kernel. |
| `-DisableConcatTile` | Disable the Buun tiled prefix transpose in Pascal dispatch. Useful for measuring the operation targeted by Killy. |

The launcher rejects a fixed recurrent chunk with the recurrent path disabled and rejects the alternate verification kernel with Pascal decode disabled. It asks for `-AllowExperimentalCombination` before using Turbo3 with MTP because that combination is unverified. Explicit budget options leave their engine defaults in effect when omitted.

For a text-and-vision baseline at 32K with no draft, use your existing model and projector files.

```powershell
.\start-joris.ps1 -Server .\llama-server.exe -Model .\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf -VisionProjector .\Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf -Context 32768 -MicroBatch 256 -Cache q4_0 -Prefill auto -Decode auto -DraftTokens 0
```

Compare this run against the stock PrismML binary and then test individual switches within the preview. The hosted check does not exercise on-GPU inference. Use [the prefix benchmark](../scripts/measure-prefix.ps1) for cold compared with warm latency, then test Vision and retrieval with the actual checkpoint.

[Joris patch series](https://github.com/joris-sta/llama-cpp-pascal/tree/2c106ec878efa05c086b2309515c7ac2190df2bb/patches) · [Turbo3 implementation details](https://github.com/joris-sta/llama-cpp-pascal/blob/2c106ec878efa05c086b2309515c7ac2190df2bb/docs/qwen-native-turbo3.md)
