# Runtime switches for the Joris build

Set environment variables in the same PowerShell session before launching the server. Restart the server between A/B trials. The patched source caches dispatch settings, and a running server retains model and KV state.

| Component | Switch | Scope |
| --- | --- | --- |
| PTQ1_0 prefill | `GGML_CUDA_PTQ1_PASCAL_MMQ=off` or `on` | Pascal DP4A shared-tile matmul |
| PTQ1_0 decode | `GGML_CUDA_PTQ1_PASCAL_GEMV=off` or `on` | Supported dense shapes |
| Recurrent GDN | `GGML_CUDA_GDN_PASCAL=off` or `staged` | Recurrent-state update; `GGML_CUDA_GDN_PASCAL_CHUNK` accepts `16` or `32` |
| Turbo3 | `-ctk turbo3 -ctv turbo3 -fa on` | KV format and attention; compare against the same Q4 cache baseline separately |
| MTP | `--spec-type draft-mtp --spec-draft-n-max 2` | Requires a compatible MTP checkpoint or drafter |

```powershell
$env:GGML_CUDA_PTQ1_PASCAL_MMQ = 'off'
# Start the Joris binary with the baseline command and run the test.
# Stop it, set this to 'on', and repeat with the same arguments.
```

Changing these switches does not reproduce the stock PrismML binary. The fork contains other changes to the runtime and server. Compare both engines separately from the within-fork A/B tests. CUDA architecture support is set at build time. Test each model, Vision projector and MTP configuration for compatibility before comparing speed.

Sources: [Joris patch series](https://github.com/joris-sta/llama-cpp-pascal/tree/2c106ec878efa05c086b2309515c7ac2190df2bb/patches), [Turbo3 and KV cache details](https://github.com/joris-sta/llama-cpp-pascal/blob/2c106ec878efa05c086b2309515c7ac2190df2bb/docs/qwen-native-turbo3.md).
