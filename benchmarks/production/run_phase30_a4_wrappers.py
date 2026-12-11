"""Phase 30 A4 Wrapper: run 29G 5x256 held-out parity and 29D frozen-15 checks into phase30/a4_eval/."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = ROOT / "phase30" / "a4_eval"


def _isolate_and_verify_import() -> str:
    blocked_root = Path("/home/arrhat/cutile-forge").resolve()
    sys.path = [p for p in sys.path if not p or Path(p).resolve() != blocked_root]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import cutile_forge

    imported_pkg = Path(cutile_forge.__file__).resolve()
    if not imported_pkg.is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"Import isolation failed: {imported_pkg}")
    return str(imported_pkg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--frozen15", action="store_true")
    args = parser.parse_args()
    if not (args.heldout or args.frozen15):
        raise SystemExit("Pass --heldout and/or --frozen15")

    imported_pkg = _isolate_and_verify_import()
    head_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    print(f"[A4 wrapper] commit={head_sha} imported={imported_pkg}", flush=True)

    if args.heldout:
        from benchmarks.production import eval_phase29g_heldout_5x256 as m_h

        m_h.OUT_DIR = OUT_BASE / "heldout_5x256"
        m_h.EVALUATED_KERNEL_COMMIT = head_sha
        m_h.main()

    if args.frozen15:
        from benchmarks.production import eval_phase29d_frozen_15 as m_f

        m_f.OUT_DIR = OUT_BASE / "frozen_15_check"
        m_f.SERVING_OUT_DIR = m_f.OUT_DIR / "serving_c64"
        m_f.EVALUATED_KERNEL_COMMIT = head_sha
        m_f.main()


if __name__ == "__main__":
    main()
