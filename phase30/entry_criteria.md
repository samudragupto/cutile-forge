# Phase 30 Entry Criteria (`CuTileForge v5.2.0`)

- **Worktree / Branch:** `/var/tmp/arrhat_models/cutile_forge_p30` (`phase30-v5.2.0`)
- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **Annotated Tag `v5.1.0` Object SHA:** `ed31fba2e8d0c6ba6fd50fedcf4641ec33a5699a`
- **Hardware:** Single `NVIDIA GeForce RTX 5090 (sm_120)`

## Entry Criteria Status (`4/4 MET`)

1. **`v5.1.0` Promoted & `/home/arrhat/cutile-forge` Clean:**
   - Final commit SHA: `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
   - Tag object SHA: `ed31fba2e8d0c6ba6fd50fedcf4641ec33a5699a`
   - GitHub Actions:
     - `CI` (`48523675033`): `success`
     - `Validation Schema & Reports` (`48523675136`): `success`
     - `Release` (`48523676604`): `success`
   - `cutile_forge/engine/kv_cache.py` reverted in `/home/arrhat/cutile-forge`; `main` fast-forwarded to `d44ad0b` (`git status --short` clean).
2. **Four Inherited OPEN Items Confirmed Open:**
   - Phase 22 root cause (`UNRESOLVED` since `v3.7.1`) -> Target: `A2`
   - Mixtral bisect (`6fca871` -> `ed53d3b`) -> Target: `A2`
   - FP8 E4M3 KV 256-token parity (`29G` `FAIL`, `80/1280` mismatches on `hel_0_mid_53`) -> Target: `A1`
   - FP8 attention margin distribution (`32L 32K` `<= 3.86 ms` fragile margin) -> Target: `A3`
3. **Branch Origin:** `phase30-v5.2.0` branched cleanly from `d44ad0b0e69a98c07563d3d6e721b4a311339e47`.
4. **Immutability Policy:** All frozen files, pre-registered thresholds (`phase29/thresholds*.json`, `phase29/workloads/*`), and prior validation artifacts remain untouched; `git diff` checked at each STOP point.
