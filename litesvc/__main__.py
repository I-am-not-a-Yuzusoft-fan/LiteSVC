from litesvc.acoustic.reconstruct import reconstruct
import argparse
from litesvc.data import dialogue
from pathlib import Path

parser = argparse.ArgumentParser(prog="python -m litesvc")
commands = parser.add_subparsers(required=True)
audit = commands.add_parser("audit")
audit.add_argument("source", type=Path)
audit.add_argument("output", type=Path)
audit.set_defaults(action=dialogue.audit)
review = commands.add_parser("review")
review.add_argument("output", type=Path)
for name in ("slice", "exclude", "keep"):
    review.add_argument("--" + name, action="append", default=[])
review.set_defaults(action=dialogue.review)

rebuild = commands.add_parser("reconstruct")
rebuild.add_argument("source", type=Path)
rebuild.add_argument("output", type=Path)
rebuild.add_argument("--weights", type=Path, required=True)
rebuild.set_defaults(action=reconstruct)
args = parser.parse_args()
try:
    args.action(args)
except (OSError, ValueError, RuntimeError) as exc:
    parser.error(str(exc))
