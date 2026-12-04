# PrismML Windows Pascal profiles

This branch uses PrismML `f70247610e588c7f843349f769c9a6fe7f683695`, the source revision of release `prism-b12232-f702476`. GitHub Actions builds native `sm_61` binaries with CUDA 12.4. The Pascal, GDN and Turbo3 patches are applied before the profile options.

Copy `models.example.ini` to `models.ini` and update the GGUF paths. Start the server from the extracted package.

```powershell
.\llama-server.exe --host 127.0.0.1 --port 8080 --models-preset .\models.ini --models-max 1
```

Send the section name as `model` in a request to the OpenAI-compatible API. The router loads the requested model on demand and keeps one model process loaded at a time.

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
