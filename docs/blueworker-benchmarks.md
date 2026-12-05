# Blueworker performance references

Windows 10, GTX 1070 Ti 8 GB, Ryzen 5 1600, 16 GB RAM. C: is the Sabrent NVMe. D: is the Crucial MX300 SATA. Record the engine SHA, GGUF, drive, actual prompt and output token counts, context, microbatch, KV format and MTP setting with every result.

## Bonsai 2.5 27B PTQ1_0

The established `NewControl` profile uses Turbo3 on the target, Q4_0 on the draft, MTP with one proposal, batch 512, microbatch 256, six threads, GDN chunk 16, PTQ1 MMQ, fast copy and decode CUDA graphs. CUDA fusion is automatic and the experimental PTQ1 two-column path is off. The projector is omitted in these text measurements. These results came from `bonsai-prism-47442352410` on Blueworker.

| Target context | Draft window | Prompt | Prefill | Decode | Run |
|---:|---:|---:|---:|---:|---|
| 32,768 | 1,024 | 5,579 tokens | 158.34 tok/s | 23.39 tok/s | `20261205-025807-966` |
| 32,768 | 4,096 | 5,579 tokens | 159.81 tok/s | 22.52 tok/s | `20261205-025240-389` |

Use the 1,024-window profile as the Bonsai reference when comparing optimized configurations. Report MTP-disabled tests as controls. Draft acceptance and decode rates vary by request.

## Italian writing and document probes

The first request used one Italian sci-fi writing prompt with a fixed seed and temperature 0.65. The run names below are in the Blueworker Qwen4 Pascal test folder. Both stories ended early relative to the requested word count. The tuned Bonsai story repeatedly returned to the same scene.

| Model profile | Context | Prompt / output tokens | First token | Decode |
|---|---:|---:|---:|---:|
| Qwen4 Turbo3, MTP off | 24,576 | 467 / 4,048 | 24.86 s | 22.71 tok/s |
| Bonsai Turbo3, MTP off, control | 24,576 | 456 / 2,534 | 3.06 s | 17.79 tok/s |
| Bonsai NewControl, MTP 1, draft window 1,024 | 32,768 | 456 / 3,171 | 3.23 s | 31.18 tok/s |

Bonsai accepted 1,365 of 1,805 drafts on the tuned story. The runs are `fiction-a4-20261205-1` and `fiction-a4-bonsai-mtp-20261205`.

The separate `documents-32k-20261205` test used the same synthetic registry for both models. It included an approved revision, a revoked revision, a newer draft, and an absent budget. Both returned all five requested fields correctly. Bonsai used its tuned MTP profile and measured 151.7 tok/s prefill for 7,186 input tokens. Qwen4 used Turbo3 without MTP and measured 143.6 tok/s for 7,197 input tokens.

## Qwen4 35B-A3B UD-IQ2_XXS by volume

Prism package `cd4caec4`, 32,768 context, Turbo3 attention with the QSA index in Q8, 4 GiB expert cache, SSD mapping, GDN chunk 16, decode CUDA graphs, MTP off. Four process runs in D/C/C/D order used a 1,024-token microbatch. The second request shared 13 prefix tokens with the first request. The Windows file cache was left in its normal state.

| Volume | First request, 4,984 prompt tokens | Second request, 25,029 prompt tokens | Second request decode |
|---|---:|---:|---:|
| C: NVMe | 85.1–93.8 tok/s | 299.6–311.4 tok/s | 16.55–19.58 tok/s |
| D: SATA | 39.1–41.7 tok/s | 258.4–274.2 tok/s | 15.69–15.80 tok/s |

One additional C: run at microbatch 2,048 measured 365.8 tok/s prefill and 17.80 tok/s decode on the second request. Repeat under the same memory pressure before treating it as the daily profile.

The logical-volume read counters increased by 15.3–16.5 GiB per C: run and 30.0–30.5 GiB per D: run. These counters include activity on the entire model volume. SHA-256 matched for each shard after the runs.

## Resident-copy-first prefill experiment

Package `4a78e456` was built by Actions run `47530584312` and tested on the Pascal GPU. Both profiles used C:, 32K, a 2,048-token microbatch, 4 GiB expert cache, Turbo3, MTP off, 4 MiB read-ahead, 16 MiB pinned staging and I/O logging. The second request used 25,029 prompt tokens. The pipeline flag was the only profile change.

| Profile | Prefill | Decode | Total |
|---|---:|---:|---:|
| Control | 388.25 tok/s | 23.30 tok/s | 76.61 s |
| Resident-copy-first pipeline | 379.97 tok/s | 22.67 tok/s | 77.56 s |

Both generated texts matched by SHA-256 at each prompt size. At the same cumulative host-copy event count, the pipeline staged 9.98 GB, compared with zero in the control, and spent 1.06 s in the OS read-ahead call versus 1.32 s. The scheduled host upload volume stayed at 52.60 GB. These totals include both requests and repeated layer uploads. The tested pipeline remains an experimental opt-in.

## Lossless expert packing prototype

The offline `scripts/pack-moe-experts.py` utility uses Python 3.10+ and the upstream `gguf` package matching the model quantizations. An invocation can use one layer to inspect the size and validate the representation before allocating space for the full sidecar.

```powershell
python .\scripts\pack-moe-experts.py --out .\qwen4-experts-sample.bin --layers 0 -- .\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf .\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
```

The file has an indexed header, 4 KiB aligned records, and the original quantized gate, up and down expert bytes. The utility checks first, middle and last expert samples before making the pack available. The prototype is for layout validation. The Prism benchmark currently reads its original GGUF shards.

The test on the real Blueworker GGUF packed layers 0 and 1, each with 256 experts. Each aligned record is 843,776 bytes and the resulting test pack is 432,017,408 bytes. The sampled expert slices matched their source bytes.
