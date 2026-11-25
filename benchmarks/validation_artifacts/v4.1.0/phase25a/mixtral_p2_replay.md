# Phase 25A Mixtral-8x7B P2 4-Way Replay (`v3.9.0` vs `v4.0.0`)

Canonical shared prefix = `v3.9.0` P2 198-token prefix (steps `0..185`, `abs_pos=12..197`).

| Revision | Own Auto `cu_kv` vs `pt_nokv` | Canonical Prefix `cu_kv` vs `cu_nokv` Mismatches | Canonical Earliest Router Diff (`cu_kv` vs `cu_nokv`) | Canonical Step 185 (abs_pos 197, p12/s5) | Own Rollout Step 185 Status |
|---|---|---|---|---|---|
| `v3.9.0` | 255/256 (steps=[185]) | [51, 62, 185] | step 51 pos 63 L14 ([3, 0] vs [3, 1]) | `cu_kv=28723`, `cu_nokv=28725`, `pt_kv=28725`, `pt_nokv=28725` | **REPRODUCED** |
| `v4.0.0` | 256/256 (steps=[]) | [] | step 142 pos 154 L17 ([5, 2] vs [2, 5]) | `cu_kv=28725`, `cu_nokv=28725`, `pt_kv=28725`, `pt_nokv=28725` | **NOT REPRODUCED** |
