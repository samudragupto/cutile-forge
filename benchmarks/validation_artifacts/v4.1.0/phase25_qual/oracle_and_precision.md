# Phase 25 Held-Out Q/K/V & Precision Oracle (Seeds 1001..1016)

- Commit: `e43cda76e830824fd079707644cf47bd3307db66`
- All frozen oracle checks passed: **True**

| Metric | Worst-case Observed | Frozen Budget | Pass |
|---|---:|---:|---|
| FP16 storage roundtrip diff | 0.0 | 0.0 | True |
| BF16 storage roundtrip diff | 0.0 | 0.0 | True |
| FP8 vs per-token E4M3 oracle diff | 0.0 | 0.0 | True |
| Non-linear block_table decode_pos diff | 0.000060 | <= 0.002 | True |
| Shared DynamicBlockPool decode_pos diff | 0.000060 | <= 0.002 | True |
| GQA Attention FP16 diff / min cos | 0.000341 / 0.9999999 | <= 0.002 / >= 0.99999 | True |
| GQA Attention BF16 diff / min cos | 0.002311 / 0.999998 | <= 0.015 / >= 0.9999 | True |
| FP8 pure kernel decode_pos diff / min cos | 0.000244 / 0.9999999 | <= 0.002 / >= 0.99999 | True |
| FP8 E2E (600x outlier) diff / min cos | 0.030125 / 0.999629 | <= 1.0 / >= 0.999 | True |
| PagedKVCache FP8 offload CUDA scale tensors / bytes drift | 0 / 0 | 0 / 0 | True |
