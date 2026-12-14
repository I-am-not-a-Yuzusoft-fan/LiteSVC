from litesvc.acoustic.features import features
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
extract = commands.add_parser("features")
extract.add_argument("manifest", type=Path)
extract.add_argument("output", type=Path)
extract.add_argument("--until", choices=["mel", "pitch", "content"], default="content")
extract.add_argument("--models", type=Path, default=Path("checkpoints"))
extract.add_argument("--threshold", type=float, default=0.03)
extract.set_defaults(action=features)


def train(args):
    from litesvc.acoustic.training import train

    train(args)


fit = commands.add_parser("train")
fit.add_argument("report", type=Path)
fit.add_argument("output", type=Path)
fit.add_argument("--epochs", type=int, default=50)
fit.add_argument("--seed", type=int, default=42)
fit.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
fit.add_argument(
    "--harmonic",
    nargs="?",
    type=float,
    const=0.6,
    default=0.0,
    help="Harmonic prior strength from 0 to 1 (flag alone: 0.6)",
)
fit.add_argument(
    "--wide",
    action="store_true",
    help="Use the larger energy-conditioned acoustic network",
)
fit.add_argument(
    "--xl",
    action="store_true",
    help="512-channel acoustic network with harmonic conditioning",
)
fit.add_argument("--batch-size", type=int, default=4)
fit.set_defaults(action=train)


def compare(args):
    from litesvc.acoustic.training import compare

    compare(args)


listen = commands.add_parser("compare")
listen.add_argument("report", type=Path)
listen.add_argument("checkpoint", type=Path)
listen.add_argument("output", type=Path)
listen.add_argument("--source", type=Path, required=True)
listen.add_argument("--weights", type=Path, required=True)
listen.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
listen.add_argument(
    "--detail", action="store_true", help="Enhance local Mel contrast before decoding"
)
listen.add_argument(
    "--ensemble",
    type=Path,
    help="Second checkpoint with matching training statistics and harmonic strength",
)
listen.add_argument("--adapter", type=Path)
listen.add_argument("--vocos-tuning", type=Path)
listen.add_argument(
    "--excitation",
    action="store_true",
    help="Use source harmonic detail at original pitch",
)
listen.add_argument("--refiner", type=Path, help="Output directory of refine")
listen.add_argument("--flow-noise", type=float, default=0.35)
listen.add_argument(
    "--continuous",
    action="store_true",
    help="Apply continuous voicing to the original adapter",
)
listen.set_defaults(action=compare)


def crossfit(args):
    from litesvc.acoustic.adaptation import crossfit

    crossfit(args)


folds = commands.add_parser("crossfit")
folds.add_argument("report", type=Path)
folds.add_argument("output", type=Path)
folds.add_argument("--seed", type=int, default=42)
folds.add_argument("--epochs", type=int, default=36)
folds.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
folds.set_defaults(action=crossfit)


def adapt(args):
    from litesvc.acoustic.adaptation import adapt

    adapt(args)


tune = commands.add_parser("adapt")
for k in ("report", "oof", "output"):
    tune.add_argument(k, type=Path)
for k in ("source", "weights"):
    tune.add_argument("--" + k, type=Path, required=True)
tune.add_argument("--seed", type=int, default=42)
tune.add_argument("--steps", type=int, default=1000)
tune.add_argument("--batch-size", type=int, default=6)
tune.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
tune.add_argument("--tune-vocos", action="store_true")
tune.add_argument(
    "--periodicity",
    action="store_true",
    help="Use local autocorrelation supervision during Vocos tuning",
)
tune.set_defaults(action=adapt)


def refine(args):
    from litesvc.acoustic.refinement import refine

    refine(args)


ref = commands.add_parser("refine")
for k in ("report", "oof", "output"):
    ref.add_argument(k, type=Path)
ref.add_argument("--source", type=Path, required=True)
ref.add_argument("--adapter", type=Path)
ref.add_argument("--weights", type=Path)
ref.add_argument("--mode", choices=["flow", "joint", "gan", "transient"], required=True)
ref.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
ref.add_argument("--steps", type=int, default=1500)
ref.add_argument("--batch-size", type=int, default=6)
ref.add_argument("--seed", type=int, default=42)
ref.add_argument("--intermediate", type=Path)
listen.add_argument("--intermediate", type=Path)
ref.set_defaults(action=refine)


def intermediate(args):
    from litesvc.acoustic.transients import extract

    extract(args)


mid = commands.add_parser("intermediate")
mid.add_argument("report", type=Path)
mid.add_argument("output", type=Path)
mid.add_argument("--source", type=Path, required=True)
mid.add_argument("--whisper", type=Path, default=Path("checkpoints/small.pt"))
mid.set_defaults(action=intermediate)
args = parser.parse_args()
try:
    args.action(args)
except (OSError, ValueError, RuntimeError) as exc:
    parser.error(str(exc))
