"""Opt-in Harness selection; the default canonical CLI is unchanged."""
import sys

argv = sys.argv[1:]
if argv[:2] == ['--harness', 'camroll']:
    from harness.camroll.cli import main
    raise SystemExit(main(argv[2:]))
from harness.baseline.cli import main
raise SystemExit(main(argv))
