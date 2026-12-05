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

The first prototype had an indexed header, 4 KiB aligned records, and the original quantized gate, up and down expert bytes. The utility checked first, middle and last expert samples before making the pack available. The GPU measurements above used the original GGUF shards.

The test on the real Blueworker GGUF packed layers 0 and 1, each with 256 experts. Each aligned record is 843,776 bytes and the resulting test pack is 432,017,408 bytes. The sampled expert slices matched their source bytes.

## Adaptive MTP, PLE read-ahead and native expert sidecar

[Actions run 47538987750](https://github.com/n3me5is-git/bonsai-pascal-windows/actions/runs/47538987750) built package `9d744e7a` with CUDA 12.4.1 and native `sm_61` code. Blueworker used the C: NVMe, the same Qwen4 split GGUF, 32,768 context, 4,096 logical batch, 2,048 microbatch, Turbo3 attention, Q8 QSA index, GDN 16, decode CUDA graphs, a 4 GiB expert cache, 4 MiB expert read-ahead and 16 MiB expert staging. Each process evaluated a synthetic Italian prompt of 4,984 tokens followed by one of 25,029 tokens, with prompt reuse disabled and 256 generated tokens per request. The Windows file cache was left in its normal state.

| Profile | First prefill | First decode | Second prefill | Second decode | Second end-to-end |
|---|---:|---:|---:|---:|---:|
| Current control | 113.81 tok/s | 18.24 tok/s | 360.76 tok/s | 22.66 tok/s | 80.92 s |
| PLE read-ahead, 32 MiB | 114.78 tok/s | 19.52 tok/s | 351.88 tok/s | 21.70 tok/s | 83.48 s |
| Native expert sidecar | 104.20 tok/s | 13.57 tok/s | 282.71 tok/s | 20.77 tok/s | 102.26 s |
| Adaptive MTP, max 2 | 89.77 tok/s | 14.24 tok/s | 274.51 tok/s | 13.36 tok/s | 113.06 s |
| All three options | 90.64 tok/s | 10.05 tok/s | 240.41 tok/s | 9.10 tok/s | 133.52 s |
| Current control, repeat | 99.67 tok/s | 20.72 tok/s | 354.95 tok/s | 23.00 tok/s | 82.10 s |
| PLE read-ahead, 32 MiB, repeat | 109.16 tok/s | 15.80 tok/s | 343.24 tok/s | 21.41 tok/s | 85.42 s |

Both adaptive profiles used a 512-token draft tail and a 1,024-token draft window. In the previous package, a matched control with fixed MTP 1 reached 330.10 tok/s prefill and 19.07 tok/s decode for the second request. Fixed MTP 2 reached 283.64 and 17.08 tok/s. The previous package without MTP reached 374.02 and 22.99 tok/s with 13 cached prompt tokens in that second request.

In a separate previous-package run, two successive copies of the same 4,984-token prompt measured 91.43 and 303.63 tok/s prefill. Both had zero cached prompt tokens. Prefill took 54.51 and 16.41 s respectively. The repeated prompt demonstrates the effect of warming the process and memory caches even when all tokens are recomputed.

The PLE trace confirmed seven next-microbatch read-ahead calls with 2,232–3,656 hinted rows per call. The native version 2 pack occupied 9,764,384,768 bytes and loaded for 40 cacheable target layers. It serves small cache fills while bulk prefill reads GGUF. The adaptive controller sampled all three draft lengths and chose zero in most measured cycles for both requests in the isolated adaptive run. The default configuration for this fixture is the control with the original GGUF and MTP off.

The PLE and sidecar trials produced the same first-request text as the control. The control itself produced different second-request text hashes on its two runs with identical settings. The long-prompt results therefore do not establish bit-for-bit output equivalence.

## Sidecar I/O and PLE storage format

The two control runs read 16.95 and 18.18 GB from the C: logical volume from server start through both requests. The sidecar run read 26.10 GB. At the same logged cache-fill count, the sidecar and the two controls had an expert-cache hit rate of 94.4% and uploaded 8.37–8.39 GB from host memory. The volume counters include other activity on C:. The sidecar reads a separate mapping for small fills, while bulk prefill continues reading the original expert tensors.

A separate test changed only the table in shard 2. A hardlink reused the original 11.88 GB Unsloth UD-IQ2_XXS backbone. The replacement Q2_0 tensor came from the [AtomicChat AD-IQ2-Quality-v3 PLE shard](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/tree/b8bcbe76c3bcf0649c64e0dbb0e7343c8a0d0659/split-ple/AD-IQ2-Quality-v3) and passed SHA-256 verification. Both tables have shape `[128, 160003584]`. This mixed test uses the Unsloth projections. AtomicChat's published quality results apply to their complete release.

| PLE table | Shard size | First prefill, 4,984 tokens | Second prefill, 25,029 tokens | Second decode | Second total | C: reads, both requests |
|---|---:|---:|---:|---:|---:|---:|
| Q2_0, experimental | 5.76 GB | 114.18 tok/s | 344.93 tok/s | 22.88 tok/s | 84.80 s | 18.15 GB |
| Original IQ4_NL | 11.52 GB | 114.40 tok/s | 345.22 tok/s | 21.32 tok/s | 84.82 s | 17.98 GB |

Both runs used package `9d744e7a` with the 32K control settings above. They generated 256 tokens per request. Both returned the three requested literals on the first prompt. On the second prompt, the Q2_0 text included the requested time and circuit but omitted the exact quoted message. IQ4_NL included all three. At the final memory snapshot, available physical RAM was 509 MiB with Q2_0 and 227 MiB with IQ4_NL. These are point-in-time Windows counters. A separate run forcing only the PLE convolution weight onto CUDA measured 354.75 tok/s prefill and 17.57 tok/s decode on the second prompt.

## Pascal attention paths and VAL APEX comparison

[Actions run 47556953771](https://github.com/n3me5is-git/bonsai-pascal-windows/actions/runs/47556953771) produced package `a5c48101` with CUDA 12.4.1 and native `sm_61` code. Blueworker used the C: NVMe and the 32K settings in the previous section. Each process evaluated 4,984 prompt tokens followed by 25,029 with prompt caching disabled. Each response generated 256 tokens. The Windows file cache was left in its normal state.

| KV and kernel | First prefill, tok/s | First decode, tok/s | First total, s | Second prefill, tok/s | Second decode, tok/s | Second total, s |
|---|---:|---:|---:|---:|---:|---:|
| Turbo3 control | 111.71 | 20.96 | 56.81 | 294.60 | 21.79 | 99.69 |
| Turbo3 and compact QSA | 106.70 | 18.82 | 60.28 | 275.73 | 23.56 | 103.26 |
| Q8_0 control | 112.66 | 18.77 | 57.85 | 308.86 | 21.29 | 94.53 |
| Q8_0 and native DP4A | 94.55 | 18.88 | 66.25 | 303.40 | 21.74 | 95.54 |

The Turbo3 QSA log confirmed that compact decode was active. Its 8.1% higher decode rate on the long prompt came with a longer total time. The short response decoded more slowly. DP4A was also confirmed active. It improved long-prompt decode by 2.1%, with a nearly unchanged total. Both patched profiles returned all three requested literals on both prompts. The Turbo3 control omitted one literal on the long prompt, and the Q8_0 control omitted one on the short prompt. This small, non-repeated comparison does not establish a quality difference. Both attention options remain opt-in. The total CUDA KV buffers recorded in the logs were 225 MiB with Turbo3 and 425 MiB with Q8_0, including the 85 MiB index buffer.

[VAL APEX NanoPlus V3 Abliterated](https://huggingface.co/IsValorum/Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3-Abliterated-GGUF) used the same Turbo3 settings with package `9d744e7a`. Both GGUF shard digests were verified. The two files total 23,761,063,328 bytes. It measured 99.90 tok/s prefill and 15.76 tok/s decode for 4,984 input tokens, then 264.65 and 13.62 tok/s for 25,029. The short response contained two of the three requested literals and the long response contained all three. This comparison varies the weights and quantization together.

The Unsloth historical baseline remains in the previous section. The two sets of runs saw different system and file-cache conditions, so use the paired rows for the attention change.
