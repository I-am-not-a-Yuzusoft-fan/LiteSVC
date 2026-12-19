from litesvc.acoustic.convert import convert
from litesvc.acoustic.features import features
from litesvc.acoustic.reconstruct import reconstruct
import argparse
from litesvc.data import dialogue
from pathlib import Path

parser = argparse.ArgumentParser(prog="python -m litesvc")
commands = parser.add_subparsers(required=True)


def webui(args):
    from litesvc.web.server import serve

    serve(args)


studio = commands.add_parser("webui")
studio.add_argument("--port", type=int, default=7860)
studio.add_argument("--no-browser", action="store_true")
studio.set_defaults(action=webui)


def train_v6(args):
    from .acoustic.v6_train import train_character

    train_character(args)


def convert_v6(args):
    import torch
    import soundfile as sf
    from .acoustic.v6_decode import convert as synthesize_voice
    from .web.stems import load_audio, lead, RATE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    torch.manual_seed(51)
    if args.alignment and not args.lyrics:
        raise ValueError("--alignment requires --lyrics")
    if not 0 <= args.retrieval <= 1:
        raise ValueError("Retrieval strength must be in [0,1]")
    if args.alignment and (
        args.alignment.exists() or args.alignment.resolve() == args.output.resolve()
    ):
        raise FileExistsError(args.alignment)
    if args.output.exists():
        raise FileExistsError(args.output)
    stereo = load_audio(args.source)
    if (args.v64 or args.v65) and args.phase1:
        raise ValueError("--phase1 is incompatible with --v64 or --v65")
    dry = (
        stereo.mean(1) if args.v62 or args.v63 or args.v64 or args.v65 else lead(stereo)
    )

    lyrics, guide = args.lyrics, None
    if args.v65 and lyrics and lyrics.suffix.lower() == ".lrc":
        from tempfile import TemporaryDirectory
        from .web.clean_lrc import process

        with TemporaryDirectory() as tmp:
            guide = process(
                lyrics,
                dry,
                args.models / "ja/model_q4.onnx",
                Path(tmp),
                allow_search=False,
            )
        lyrics = None
    vocal = synthesize_voice(
        dry,
        args.bundle,
        args.models,
        device,
        args.shift,
        not args.no_repair,
        args.retrieval,
        lyrics=lyrics,
        guide=guide,
        humming=args.humming or args.v62 or args.v63 or args.v64 or args.v65,
        v62=args.v62,
        v63=args.v63,
        v64=args.v64,
        v65=args.v65,
        diction36=args.diction36,
        phrase=args.v63 and not args.phase1,
        side=(stereo[:, 0] - stereo[:, 1]) * 0.5
        if args.v63 or args.v64 or args.v65
        else None,
        alignment_path=args.alignment,
        checkpoint=args.checkpoint,
        voice=args.voice,
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    sf.write(args.output, vocal, RATE, subtype="PCM_24")


def pair_v6(args):
    from .acoustic.v6_diction import attach

    attach(args.v6, args.nsf, args.output)


pair = commands.add_parser("pair-v6")
for key in ("v6", "nsf", "output"):
    pair.add_argument(key, type=Path)
pair.set_defaults(action=pair_v6)


def train_lead(args):
    from .acoustic.v62_train import fit

    if min(args.examples, args.steps) < 1:
        raise ValueError("positive examples and steps required")
    fit(args)


judge = commands.add_parser("train-lead-v62")
judge.add_argument("--models", type=Path, default=Path("tools/checkpoints"))
judge.add_argument("--seed", type=int, default=627)
judge.add_argument("--examples", type=int, default=768)
judge.add_argument("--steps", type=int, default=800)
judge.set_defaults(action=train_lead)


def train_activity(args):
    from .acoustic.v63_train import fit

    fit(args)


activity = commands.add_parser("train-lead-v63")
activity.add_argument("--models", type=Path, default=Path("tools/checkpoints"))
activity.add_argument("--seed", type=int, default=631)
activity.add_argument("--examples", type=int, default=1024)
activity.add_argument("--steps", type=int, default=1000)
activity.set_defaults(action=train_activity)

v6 = commands.add_parser("train-v6")
for name in ("manifest", "source", "bundle", "output"):
    v6.add_argument(name, type=Path)
v6.add_argument("--voice", required=True)
v6.add_argument("--models", type=Path, default=Path("tools/checkpoints"))
v6.add_argument("--kind", choices=("speech", "dry", "mixed"), default="dry")
v6.add_argument("--rvc-steps", type=int, default=320)
v6.add_argument("--steps", type=int, default=320)
v6.add_argument("--warm", type=int, default=400)
v6.add_argument("--phone-weight", type=float, default=0.3)
v6.add_argument("--pitch-weight", type=float, default=0.2)
v6.add_argument("--energy-weight", type=float, default=0.25)
v6.add_argument("--ctc-weight", type=float, default=0.04)
v6.add_argument("--adv-weight", type=float, default=0.015)
v6.add_argument("--harmonic-weight", type=float, default=0.03)
v6.add_argument(
    "--init", type=Path, help="V6 checkpoint for the same character and split"
)
v6.add_argument("--batch-size", type=int, default=2)
v6.add_argument("--accumulate", type=int, default=2)
v6.add_argument("--interval", type=int, default=80)
v6.add_argument("--fusion-lr", type=float, default=0.00035)
v6.add_argument("--role-lr", type=float, default=0.00012)
v6.set_defaults(action=train_v6)
render6 = commands.add_parser("convert-v6")
for name in ("source", "bundle", "output"):
    render6.add_argument(name, type=Path)
render6.add_argument("--lyrics", type=Path)
render6.add_argument("--alignment", type=Path)
render6.add_argument("--models", type=Path, default=Path("tools/checkpoints"))
render6.add_argument("--shift", type=int, default=0, choices=range(-12, 13))
render6.add_argument("--retrieval", type=float, default=1.0)
render6.add_argument("--checkpoint", type=Path)
render6.add_argument("--voice")
render6.add_argument("--humming", action="store_true")
render6.add_argument(
    "--no-repair",
    action="store_true",
    help="Disable octave and pitch jump repair. V6.3 activity detection stays on.",
)
render6.add_argument(
    "--phase1", action="store_true", help="Use original V6.3 without phrase protection"
)
frontend = render6.add_mutually_exclusive_group()
frontend.add_argument(
    "--v62",
    action="store_true",
    help="Shared lead judge and automatic wordless singing",
)
frontend.add_argument(
    "--v63",
    action="store_true",
    help="V6.3 lead activity tracking, phrase endings and automatic humming",
)
frontend.add_argument(
    "--v64", action="store_true", help="V6.4 independent phoneme-conditioned voice"
)
frontend.add_argument(
    "--v65", action="store_true", help="V6.5 onset-conditioned RVC synthesis"
)
v6front = v6.add_mutually_exclusive_group()
v6front.add_argument(
    "--v65", action="store_true", help="Train an independent V6.5 RVC generator"
)
v6front.add_argument(
    "--v64", action="store_true", help="Train a V6.4 role-specific phoneme adapter"
)
v6front.add_argument("--v62", action="store_true", help="Use the V6.2 song frontend")
v6front.add_argument(
    "--v63",
    action="store_true",
    help="Use V6.2 preprocessing and V6.3 waveform phone readback",
)

for cmd in (v6, render6):
    cmd.add_argument(
        "--diction36",
        action="store_true",
        help="Use a role-specific V3.6 articulation branch with --v65",
    )
render6.set_defaults(action=convert_v6)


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
extract.add_argument("--models", type=Path, default=Path("tools/checkpoints"))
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
mid.add_argument("--whisper", type=Path, default=Path("tools/checkpoints/small.pt"))
mid.set_defaults(action=intermediate)


def train_nsf(args):
    from litesvc.acoustic.nsf_train import train

    train(args)


nsf = commands.add_parser("train-nsf")
nsf.add_argument("report", type=Path)
nsf.add_argument("output", type=Path)
for key in ("source", "models", "vocoder", "reference"):
    nsf.add_argument("--" + key, type=Path, required=True)
nsf.add_argument("--voice", required=True)
nsf.add_argument("--steps", type=int, default=2500)
nsf.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
nsf.add_argument("--seed", type=int, default=42)
nsf.add_argument(
    "--consistent",
    action="store_true",
    help="Align clean and resampled views of each training utterance",
)
nsf.set_defaults(action=train_nsf)


def train_range(args):
    from litesvc.acoustic.curriculum import train

    train(args)


course = commands.add_parser("train-range")
course.add_argument("model", type=Path)
course.add_argument("output", type=Path)
course.add_argument("--voice", required=True)
course.add_argument("--steps", type=int, default=160, help="updates per stage attempt")
course.add_argument("--batch-size", type=int, default=6)
course.add_argument(
    "--clock",
    type=int,
    choices=range(1, 7),
    default=3,
    help="maximum attempts per pitch including the first",
)
course.add_argument("--limit", type=int, choices=[1, 2, 4, 6, 9, 12], default=12)
course.add_argument("--resume", type=Path)
course.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
course.set_defaults(action=train_range)


def train_diffusion(args):
    from litesvc.acoustic.diffusion import train

    train(args)


diffusion = commands.add_parser("train-diffusion")
for field in ("model", "views", "output"):
    diffusion.add_argument(field, type=Path)
diffusion.add_argument("--voice", required=True)
diffusion.add_argument(
    "--resume", type=Path, help="last.pt for a new learning rate cycle"
)
diffusion.add_argument("--steps", type=int, default=800)
diffusion.add_argument("--batch-size", type=int, default=6)
diffusion.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
diffusion.set_defaults(action=train_diffusion)


def train_diction(args):
    from litesvc.acoustic.diction import train

    train(args)


diction = commands.add_parser("train-diction")
for key in ("model", "lead", "views", "transcript", "output"):
    diction.add_argument(key, type=Path)
diction.add_argument("--voice", required=True)
diction.add_argument("--steps", type=int, default=240)
diction.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
diction.add_argument(
    "--holdout",
    type=float,
    nargs="+",
    required=True,
    help="start times of ten-second scoring windows",
)
diction.set_defaults(action=train_diction)


def train_styles(args):
    from litesvc.acoustic.styles import train

    train(args)


styles = commands.add_parser("train-styles")
for field in ("model", "views", "labels", "output"):
    styles.add_argument(field, type=Path)
styles.add_argument("--voice", required=True)
styles.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
styles.add_argument("--steps", type=int, default=900)
styles.set_defaults(action=train_styles)

conversion = commands.add_parser("convert")
conversion.add_argument("source", type=Path)
conversion.add_argument("output", type=Path)
conversion.add_argument("--bundle", type=Path, default=Path("outputs/selected-v4"))
conversion.add_argument(
    "--vocal-guide",
    type=Path,
    help="Aligned stereo vocals before karaoke separation, for missing centre notes",
)
conversion.add_argument(
    "--focus-lead",
    action="store_true",
    help="Reduce off-center vocals in a stereo stem",
)
conversion.add_argument(
    "--repair-octaves",
    action="store_true",
    help="Correct brief octave excursions between voiced notes",
)
conversion.add_argument(
    "--selective-harmonics",
    action="store_true",
    help="Limit original-pitch detail to supported harmonics",
)
conversion.add_argument("--retrieval", type=float, help="NSF target code blend, 0 to 1")
conversion.add_argument(
    "--clarity",
    action="store_true",
    help="Refine voiced harmonics and fricative detail for isolated NSF vocals",
)
conversion.add_argument(
    "--natural",
    action="store_true",
    help="Original-pitch NSF with harmonic tuning and high-frequency source detail",
)
conversion.add_argument(
    "--target-only",
    action="store_true",
    help="NSF with target spectral calibration and no source audio blending",
)
conversion.add_argument(
    "--timbre-profile",
    type=Path,
    help="Single-voice calibration JSON for --target-only, bound to the model and dictionary",
)
conversion.add_argument("--styles", type=Path)
conversion.add_argument("--style")
for control in ("pitch", "energy", "timbre"):
    conversion.add_argument("--style-" + control, type=float, default=1.0)
conversion.add_argument("--diffusion", type=Path)
conversion.add_argument("--diffusion-steps", type=int, default=8)
conversion.add_argument("--diffusion-strength", type=float, default=0.65)
conversion.set_defaults(action=convert)
args = parser.parse_args()
try:
    args.action(args)
except (OSError, ValueError, RuntimeError) as exc:
    parser.error(str(exc))
