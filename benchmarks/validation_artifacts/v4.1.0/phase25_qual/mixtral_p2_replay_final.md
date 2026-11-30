# Phase 25 Final Candidate Mixtral-8x7B Prompt 2 4-Way Replay

- Commit: `be94efdcb5581711a31a5d08852673791508ec50` | Passed: **True**
- Autoregressive `cu_kv` vs `pt_nokv` (256 tok): **256/256** (`mismatches=[]`)
- Canonical 198-token 4-way step-185 (`abs_pos=197`, `p12/s5`): `cu_kv=28725`, `cu_nokv=28725`, `pt_kv=28725`, `pt_nokv=28725` (4-way agree on `28725`: **True**)
- Substantive non-tie mismatches across 198-token 4-way replay: **0**

| Pair | Raw Argmax Mismatch Steps | Diagnostic Near-Tie Only? |
|---|---|---|
| `cu_kv_vs_cu_nokv` | `[]` | True |
| `cu_kv_vs_pt_kv` | `[51, 57, 62]` | True |
| `cu_kv_vs_pt_nokv` | `[62]` | True |
| `cu_nokv_vs_pt_nokv` | `[62]` | True |
| `pt_kv_vs_pt_nokv` | `[51, 57]` | True |

> Note: v3.9.0 (6fca871) reproduced the substantive step-185 P2 divergence (28723 vs 28725); v4.0.0 (ed53d3b) and the final v4.1.0 runtime did not reproduce it (256/256 rollout match, and all 4 canonical replay paths select 28725 at step 185; any step 51/57/62 flips are diagnostic FP16 exact/near ties). Phase 25 does not claim to have fixed that historical v3.9.0 mismatch or attribute its root cause to FP16 accumulation.
