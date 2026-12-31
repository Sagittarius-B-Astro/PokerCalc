"""Checks that ./poker rejects bad options instead of guessing. Run with: make test-cli

Each bad command must exit with code 1 and name the problem. Each good command must exit
with 0. The timeout matters: a negative --samples used to run effectively forever.
"""
import subprocess
import sys

EXE = sys.argv[1] if len(sys.argv) > 1 else "./poker"
HAND = ["equity", "--hero", "AsKs", "--board", "Qs7s2d"]

# (arguments, text the error message must contain)
BAD = [
    (HAND + ["--method", "hybird"], "--method must be"),
    (HAND + ["--samples", "-5"], "--samples must be"),
    (HAND + ["--samples", "0"], "--samples must be"),
    (HAND + ["--samples", "10abc"], "--samples must be"),
    (HAND + ["--samples", "99999999999999999999999"], "too large"),
    (HAND + ["--seed", "-1"], "--seed must be"),
    (HAND + ["--samples"], "needs a value"),
    (["equity", "--hero", "--board", "Qs7s2d"], "needs a value"),
    (HAND + ["--sample", "1000"], "unknown option"),
    (HAND + ["--hero", "2c2d"], "given twice"),
    (["gen-dataset", "--n", "0"], "--n must be"),
]
GOOD = [
    HAND + ["--method", "exact"],
    HAND + ["--method", "mc", "--samples", "2000", "--seed", "0"],
    HAND + ["--opp", "QQ+,AKs:0.5", "--opp", "random", "--samples", "20000"],
]

failed = 0
for args, want in [(a, w) for a, w in BAD] + [(a, None) for a in GOOD]:
    try:
        p = subprocess.run([EXE] + args, capture_output=True, text=True, timeout=20)
        ok = p.returncode == 0 if want is None else p.returncode == 1 and want in p.stderr
        detail = p.stderr.strip()
    except subprocess.TimeoutExpired:
        ok, detail = False, "timed out"
    failed += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {' '.join(args)}  {detail}")
print(f"\n{'ALL CLI CHECKS PASSED' if not failed else f'{failed} CLI CHECKS FAILED'}")
sys.exit(1 if failed else 0)
