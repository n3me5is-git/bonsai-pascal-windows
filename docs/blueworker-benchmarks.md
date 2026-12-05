# Blueworker performance references

Windows 10, GTX 1070 Ti 8 GB, Ryzen 5 1600, 16 GB RAM. C: is the Sabrent NVMe. D: is the Crucial MX300 SATA. Record the engine SHA, GGUF, drive, actual prompt and output token counts, context, microbatch, KV format and MTP setting with every result.

## Bonsai 2.5 27B PTQ1_0

The established `NewControl` profile uses Turbo3 on the target, Q4_0 on the draft, MTP with one proposal, batch 512, microbatch 256, six threads, GDN chunk 16, PTQ1 MMQ, fast copy and decode CUDA graphs. CUDA fusion is automatic and the experimental PTQ1 two-column path is off. The projector is omitted in these text measurements. These results came from `bonsai-prism-47442352410` on Blueworker.

| Target context | Draft window | Prompt | Prefill | Decode | Run |
|---:|---:|---:|---:|---:|---|
| 32,768 | 1,024 | 5,579 tokens | 158.34 tok/s | 23.39 tok/s | `20261205-025807-966` |
| 32,768 | 4,096 | 5,579 tokens | 159.81 tok/s | 22.52 tok/s | `20261205-025240-389` |

Use the 1,024-window profile as the Bonsai reference when comparing optimized configurations. Report MTP-disabled tests as controls. Draft acceptance and decode rates vary by request.

## Lossless expert packing prototype

The offline `scripts/pack-moe-experts.py` utility uses Python 3.10+ and the upstream `gguf` package matching the model quantizations. An invocation can use one layer to inspect the size and validate the representation before allocating space for the full sidecar.

```powershell
python .\scripts\pack-moe-experts.py --out .\qwen4-experts-sample.bin --layers 0 -- .\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf .\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
```

The file has an indexed header, 4 KiB aligned records, and the original quantized gate, up and down expert bytes. The utility checks first, middle and last expert samples before making the pack available. The prototype is for layout validation. The Prism benchmark currently reads its original GGUF shards.
