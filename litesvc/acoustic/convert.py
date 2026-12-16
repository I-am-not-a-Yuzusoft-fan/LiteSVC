import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import soundfile as sf
import numpy as np
from .features import features, verify

SELECTED = {
    "xl.pt": "c693f60e1b50398e67e3e126d8acbeaa8968aecf991e96d64ba68e1ffcddd2d0",
    "wide.pt": "836fa220d2d73941b7c15a3ad64c95ddf6c665e72779c40e3c8a61f5eb9a82f0",
    "refiner/transient.pt": "a442f1ac224838a70fa368db07b6dec5825db2c76ab10a3f536c7258ea5376d5",
    "refiner/training.json": "383c4131f8a9b83a9ed1023a9aec4fb1a0a6abfcc73d144afd9e42a07346b22a",
    "listen/01-original.wav": "0b55d2d15cf011fd3074b381198087275147efb54e2fba2ea042ac2ab74503ae",
}


def read_timbre(path, cfg):
    data = json.loads(path.read_text(encoding="utf8"))
    if (
        not isinstance(data, dict)
        or data.get("voice") != cfg["voice"]
        or not isinstance(data.get("sha256"), dict)
        or any(
            data["sha256"].get(k) != cfg["sha256"].get(k)
            for k in ("best.pt", "bank.pt")
        )
    ):
        raise ValueError(
            "Timbre profile does not match this voice, model or dictionary"
        )
    mix = data.get("register_mix")
    neutral_formants = data.get("neutral_formants", False)
    dynamics = data.get("dynamics", 0)
    hz, gain = data.get("hz"), data.get("gain")
    if (
        type(mix) not in (float, int)
        or type(neutral_formants) is not bool
        or type(dynamics) not in (float, int)
        or not 0 <= dynamics <= 1
        or not 0 <= mix <= 1
        or not isinstance(hz, list)
        or not isinstance(gain, list)
        or not 2 <= len(hz) == len(gain) <= 1025
        or any(type(x) not in (int, float) for x in hz + gain)
        or not all(0 <= x <= 22050 for x in hz)
        or not all(a < b for a, b in zip(hz, hz[1:]))
        or not all(-1.25 <= x <= 1.25 for x in gain)
    ):
        raise ValueError("Invalid timbre profile register or frequency response")
    return dict(
        register_mix=mix,
        hz=hz,
        gain=gain,
        neutral_formants=neutral_formants,
        dynamics=dynamics,
    )


def convert(args):
    try:
        audio, sr = sf.read(args.source, dtype="float32", always_2d=True)
    except sf.SoundFileError as exc:
        raise ValueError(f"cannot decode {args.source}: {exc}") from exc
    if not np.isfinite(audio).all() or len(audio) < sr * 0.05:
        raise ValueError("cannot decode finite audio of at least 50 ms")
    if args.focus_lead and audio.shape[1] != 2:
        raise ValueError("--focus-lead requires stereo vocals; omit for mono input")
    voice = audio.mean(1)
    if not voice.size or voice.std() < 1e-5:
        raise ValueError("silent input")

    profile = args.bundle / "voice.json"
    identity = "Lan"
    hashes = SELECTED
    nsf = False
    weights_only = False
    timbre = None
    if args.timbre_profile and not args.target_only:
        raise ValueError("--timbre-profile requires --target-only")
    if profile.is_file():
        cfg = json.loads(profile.read_text(encoding="utf8"))
        if (
            not isinstance(cfg, dict)
            or not isinstance(cfg.get("voice"), str)
            or not cfg["voice"].strip()
            or not isinstance(cfg.get("sha256"), dict)
        ):
            raise ValueError("incompatible checkpoint: invalid voice.json")
        weights_only = cfg.get("model") == "nsf-weights-v1"
        if weights_only and args.retrieval not in (None, 0):
            raise ValueError("Weights-only bundle has no dictionary. Use --retrieval 0")
        if weights_only or cfg.get("model") == "nsf-v1":
            if args.timbre_profile:
                timbre = read_timbre(args.timbre_profile, cfg)
            from .nsf import check_vocoder

            check_vocoder(args.bundle / "vocoder.oudep")
            nsf = True
            if args.selective_harmonics:
                raise ValueError(
                    "NSF uses no source harmonics; omit --selective-harmonics"
                )
        identity = cfg["voice"]
        hashes = {}
        required = ("best.pt", "bank.pt", "listen/01-original.wav") if nsf else SELECTED
        if weights_only:
            required = ("best.pt",)
            args.retrieval = 0.0
        for key in required:
            digest = cfg["sha256"].get(key)
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(
                    f"incompatible checkpoint: check voice.json SHA-256 for {key}"
                )
            hashes[key] = digest
    if args.clarity and not nsf:
        raise ValueError("--clarity requires an NSF bundle")
    if args.target_only and (not nsf or args.natural or args.clarity):
        raise ValueError("--target-only needs NSF without --natural or --clarity")
    style_path = getattr(args, "styles", None)
    style_name = getattr(args, "style", None)
    strengths = [
        getattr(args, "style_" + k, 1.0) for k in ("pitch", "energy", "timbre")
    ]
    if bool(style_path) != bool(style_name) or (
        not style_name and strengths != [1.0, 1.0, 1.0]
    ):
        raise ValueError("Supply --styles and --style together")
    if style_path and (not args.target_only or weights_only or timbre):
        raise ValueError(
            "Styles require --target-only with a full NSF bundle and no timbre profile"
        )
    if args.diffusion and not args.target_only:
        raise ValueError("--diffusion requires --target-only")
    if args.natural and not nsf:
        raise ValueError("--natural requires an NSF bundle")
    if args.vocal_guide:
        from .singing import restore_lead

        if not nsf or args.focus_lead:
            raise ValueError("--vocal-guide needs NSF and a separate lead input")
        guide, rate = sf.read(args.vocal_guide, dtype="float32", always_2d=True)
        if rate != sr or guide.shape != (len(audio), 2) or not np.isfinite(guide).all():
            raise ValueError(
                "--vocal-guide requires aligned stereo vocals of equal rate and length"
            )
        voice = restore_lead(voice, guide, sr)
    if args.retrieval is not None and (not nsf or not 0 <= args.retrieval <= 1):
        raise ValueError("--retrieval needs an NSF bundle and a value from 0 to 1")
    try:
        for name, digest in hashes.items():
            verify(args.bundle / name, digest)
    except ValueError as exc:
        raise ValueError(
            f"incompatible checkpoint: restore {args.bundle / name}"
        ) from exc

    import torch

    bundle = args.bundle
    reference = None if weights_only else bundle / "listen/01-original.wav"
    if reference is not None:
        ref, ref_rate = sf.read(reference, dtype="float32", always_2d=True)
        if sr == ref_rate and np.array_equal(voice, ref.mean(1)):
            raise ValueError("Choose a source independent of the target reference")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    style = None
    if style_path:
        from .styles import SingingStyle

        style = SingingStyle(style_path, cfg, style_name, device, *strengths)
    denoiser = None
    if args.diffusion:
        from .diffusion import load

        denoiser = load(args.diffusion, cfg, device)
    start = time.perf_counter()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise ValueError("Choose a new output directory")
    with TemporaryDirectory(dir=args.output.parent) as folder:
        work = Path(folder).resolve()
        source = work / ("source" + args.source.suffix.lower())
        shutil.copyfile(args.source, source)
        clip = source
        if args.focus_lead:
            from .singing import focus_lead

            clip = work / "lead.wav"
            voice = focus_lead(audio, sr)
            sf.write(clip, voice, sr, subtype="FLOAT")
        trace = None
        if nsf:
            from .nsf import RATE, synthesize

            y, result, trace = synthesize(
                voice,
                sr,
                bundle,
                device,
                (1.0 if timbre or style else 0.80 if args.target_only else 0.55)
                if args.retrieval is None
                else args.retrieval,
                args.repair_octaves,
                args.clarity,
                args.natural,
                identity if args.target_only else None,
                timbre=timbre,
                style=style,
                denoiser=denoiser,
                diffusion_steps=args.diffusion_steps,
                diffusion_strength=args.diffusion_strength,
            )
            if style:
                result["style"] = dict(
                    name=style_name,
                    checkpoint=str(style_path),
                    pitch=style.pitch,
                    energy=style.energy,
                    timbre=style.timbre,
                )
            if denoiser is not None:
                result["diffusion"] = dict(
                    checkpoint=str(args.diffusion),
                    steps=args.diffusion_steps,
                    strength=args.diffusion_strength,
                )
            if timbre:
                result["timbre"] = timbre
            rate = RATE
        else:
            from .training import compare
            from .transients import extract

            row = dict(source=clip.name, start=0, end=len(audio), split="val")
            manifest = work / "manifest.json"
            manifest.write_text(json.dumps(dict(items=[row])))
            (work / "source.json").write_text(json.dumps(str(work)))
            features(
                SimpleNamespace(
                    manifest=manifest,
                    output=work,
                    models=bundle,
                    threshold=0.03,
                    until="content",
                )
            )
            report = work / "report.json"
            info = json.loads(report.read_text())
            stages = info["stages"]
            sample = work / info["items"][0]["sample"]
            if args.repair_octaves:
                from .singing import repair_octaves

                with np.load(sample) as data:
                    arrays = dict(data)
                raw = arrays["f0"]
                used = repair_octaves(raw)
                arrays["f0"] = used
                np.savez(sample, **arrays)
            extract(
                SimpleNamespace(
                    report=report, source=work, output=work, whisper=bundle / "small.pt"
                )
            )
            compare(
                SimpleNamespace(
                    report=report,
                    source=work,
                    output=work,
                    checkpoint=bundle / "xl.pt",
                    ensemble=bundle / "wide.pt",
                    weights=bundle / "vocos.bin",
                    refiner=bundle / "refiner",
                    intermediate=work,
                    device=device,
                    excitation=True,
                    selective_harmonics=args.selective_harmonics,
                    adapter=None,
                    vocos_tuning=None,
                    detail=False,
                    continuous=False,
                )
            )
            result = json.loads((work / "comparison.json").read_text())
            y, rate = sf.read(work / "01-predicted.wav")
            result["stages"] = stages
            item = result.pop("items")[0]
            if args.selective_harmonics:
                result["harmonic_strength"] = item["harmonic_strength"]
            if args.repair_octaves:
                trace = dict(
                    hop_seconds=256 / 24000, raw=raw.tolist(), used=used.tolist()
                )
        frames = round(len(audio) * rate / sr)
        dest = work / "result"
        dest.mkdir()
        if args.repair_octaves:
            (dest / "pitch.json").write_text(json.dumps(trace))
            if not nsf:
                result["octave_frames"] = int(
                    np.count_nonzero(np.array(trace["raw"]) != trace["used"])
                )
        sf.write(
            dest / "converted.wav",
            np.pad(y[:frames], (0, max(0, frames - len(y)))),
            rate,
            subtype="FLOAT",
        )
        if args.focus_lead:
            clip.rename(dest / clip.name)
        if args.vocal_guide:
            sf.write(dest / "lead.wav", voice, sr, subtype="FLOAT")
            result["vocal_guide"] = str(args.vocal_guide)
        source.rename(dest / source.name)
        if reference is not None:
            shutil.copyfile(reference, dest / "reference.wav")
        result.update(
            source=source.name,
            reference="reference.wav" if reference is not None else None,
            converted="converted.wav",
            semitones=0,
            focus_lead=args.focus_lead,
            repair_octaves=args.repair_octaves,
            selective_harmonics=args.selective_harmonics,
            bundle=str(bundle),
            voice=identity,
            sha256=hashes,
            threshold=0.03,
            device=device,
            input_seconds=len(audio) / sr,
            output_seconds=frames / rate,
            total_seconds=time.perf_counter() - start,
        )
        (dest / "conversion.json").write_text(
            json.dumps(result, indent=2), encoding="utf8"
        )
        dest.rename(args.output.resolve())
