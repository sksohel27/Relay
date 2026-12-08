"""Unified test runner — uses pytest when installed, otherwise stdlib unittest."""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    start = time.perf_counter()
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "relay" / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    elapsed_ms = int((time.perf_counter() - start) * 1000)

    summary = {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
        "elapsed_ms": elapsed_ms,
        "ok": result.wasSuccessful(),
    }
    print("\nRELAY_TEST_SUMMARY=" + json.dumps(summary))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
