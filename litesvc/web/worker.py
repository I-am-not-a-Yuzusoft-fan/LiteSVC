"""Run one studio task in a cancellable child process."""

from pathlib import Path
import sys
import numpy as np
import soundfile as sf
import torch
from ..acoustic import nsf, diffusion
from ..acoustic.features import verify
from ..acoustic.styles import SingingStyle
from .library import V6_VERSIONS, LEAD_VERSIONS, ROOT, read, save, voices
from .stems import RATE, lead, load_audio, cached_isolate, separator


def guided(cfg):
    return bool(cfg.get("lyrics") or cfg.get("cover_auto"))


def cover_guide(cfg, dry, device, run):
    from .transcripts import Transcripts

    folder = run / "cover-lyrics"
    folder.mkdir(exist_ok=True)
    path = Path(cfg["lyrics"]) if cfg.get("lyrics") else None
    # Older studio servers saved just the lyric path. Match current UI defaults
    # for those jobs while respecting an explicit opt-out.
    clean = (
        path is not None
        and path.suffix.lower() == ".lrc"
        and cfg.get("cover_clean", True)
    )
    engine = Transcripts(
        ROOT / "tools/checkpoints",
        device,
        path is None,
        clean_dir=folder if clean else None,
        root=path.parent if path else folder,
        sync_lyrics=clean and cfg.get("cover_sync", True),
    )
    if path:
        guide = engine.from_file(
            path, dry, allow_search=cfg.get("cover_sidecar", False)
        )
    else:
        print("Whisper 转写目标主唱并强制对齐", flush=True)
        guide = engine.guide(folder / "target.wav", dry)
    if guide is None:
        print("没有可靠歌词，使用模型预测音素", flush=True)
    return guide


def target(cfg, run, device, *, with_side=False):
    source = Path(cfg["source"])
    preview = cfg["action"] == "preview" and not guided(cfg)
    x = load_audio(source, 15 if preview else None, cfg["start"] if preview else 0)
    if cfg["separate"] or cfg["action"] == "split":
        print("分离目标人声与伴奏", source.name, flush=True)
        vocal = cached_isolate(x, device)
        separator.cache_clear()
        backing = x - vocal
        if not cfg.get("vocal_only"):
            sf.write(run / "backing.wav", backing, RATE, subtype="FLOAT")
    else:
        vocal = x
        backing = np.zeros_like(x)
    if cfg.get("solo"):
        from .stems import solo, karaoke_model

        # Keep backing = mix - all vocals. Never add rejected voices back.
        vocal = solo(vocal, device)
        karaoke_model.cache_clear()
    dry = vocal.mean(1) if cfg["version"] in LEAD_VERSIONS else lead(vocal)
    if not cfg.get("vocal_only"):
        sf.write(run / "lead.wav", dry, RATE, subtype="FLOAT")
    if dry.std() < 1e-5:
        raise ValueError("未检测到有效人声")
    if with_side:
        side = (
            (vocal[:, 0] - vocal[:, 1]) * 0.5
            if cfg["version"] in ("6.3", "6.4", "6.5")
            else None
        )
        return dry, backing, side
    return dry, backing


def convert(cfg, voice, dry, device, *, alignment_path=None, side=None):
    b = voice["bundle"]
    if cfg["version"] not in ("3.6", *V6_VERSIONS):
        raise ValueError("已停用的翻唱版本")
    if cfg["version"] in V6_VERSIONS:
        from ..acoustic import v6_decode

        print("V" + cfg["version"], "双编码器与音素边界解码", flush=True)
        guide = None
        if guided(cfg):
            if alignment_path is None:
                from tempfile import TemporaryDirectory

                with TemporaryDirectory() as directory:
                    guide = cover_guide(cfg, dry, device, Path(directory))
            else:
                guide = cover_guide(cfg, dry, device, alignment_path.parent)
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.manual_seed(51)
            return v6_decode.convert(
                dry,
                b,
                ROOT / "tools/checkpoints",
                device,
                cfg["shift"],
                cfg["repair"],
                cfg["retrieve"],
                alignment_path=alignment_path,
                guide=guide,
                humming=cfg["version"] in LEAD_VERSIONS or cfg.get("humming", False),
                v62=cfg["version"] in LEAD_VERSIONS,
                v63=cfg["version"] == "6.3",
                v64=cfg["version"] == "6.4",
                v65=cfg["version"] == "6.5",
                diction36=cfg.get("diction36", False),
                phrase=cfg["version"] == "6.3" and cfg.get("phrase", False),
                side=side,
                checkpoint=voice.get("checkpoint"),
                voice=voice.get("role"),
            )
    meta = read(b / "voice.json")
    compact = meta["model"] == "nsf-weights-v1"
    nsf.check_vocoder(b / "vocoder.oudep")
    for name in ("best.pt",) if compact else ("best.pt", "bank.pt"):
        verify(b / name, meta["sha256"][name])
    style = None
    if cfg["label"]:
        style = SingingStyle(
            voice["style"],
            meta,
            cfg["label"],
            device,
            cfg["pitch"],
            cfg["energy"],
            cfg["timbre"],
        )
    den = diffusion.load(voice["diff"], meta, device) if cfg["strength"] else None
    stride = 24 * RATE
    pad = RATE
    result = np.zeros_like(dry)
    for i in range(0, len(dry), stride):
        a = max(0, i - pad)
        stop = min(len(dry), i + stride + pad)
        x = dry[a:stop].copy()
        print(
            f"转换人声 · {cfg['label'] or '基础'} · {i // RATE} / {len(dry) // RATE} 秒",
            flush=True,
        )
        if x.std() < 1e-5:
            continue
        out, _, _ = nsf.synthesize(
            x,
            RATE,
            b,
            device,
            0.0 if compact else cfg["retrieve"],
            cfg["repair"],
            target_voice=meta["voice"],
            style=style,
            denoiser=den,
            diffusion_steps=cfg["iterations"],
            diffusion_strength=cfg["strength"],
            semitones=cfg["shift"],
        )
        # Crossfade only in the overlapping context.
        if i:
            overlap = min(2 * pad, len(out))
            w = np.linspace(0, 1, overlap)
            out[:overlap] = result[a : a + overlap] * (1 - w) + out[:overlap] * w
        result[a:stop] = out
    if result.std() < 1e-5:
        raise ValueError("转换输出静音，请检查人声轨")
    return result


def mix(vocal, backing, cfg):
    if cfg["shift"] and backing.any():
        import librosa

        backing = librosa.effects.pitch_shift(
            backing.T, sr=RATE, n_steps=cfg["shift"]
        ).T
    y = vocal[:, None] * 10 ** (cfg["vocal"] / 20) + backing * 10 ** (
        cfg["backing"] / 20
    )
    if not np.isfinite(y).all():
        raise ValueError("混音输出异常")
    return y / max(1.0, abs(y).max() / 0.94)


def main(run):
    cfg = read(run / "request.json")
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        "运行设备",
        torch.cuda.get_device_name() if device == "cuda" else "CPU",
        flush=True,
    )
    action = cfg["action"]
    if action in ("pipeline", "train"):
        from .training import train

        labels = train(cfg, run, device)
        if action == "train":
            return
        cfg.update(model=run.name, label=labels[0] if labels else "")
        save(run / "resolved.json", cfg)
    dry, backing, side = target(cfg, run, device, with_side=True)
    if action == "split":
        return
    voice = voices()[cfg["model"]]
    print("加载", cfg["version"], voice["name"], flush=True)
    vocal = convert(
        cfg, voice, dry, device, side=side, alignment_path=run / "alignment.tsv"
    )
    if guided(cfg) and action == "preview":
        a = cfg["start"] * RATE
        if a >= len(dry):
            raise ValueError("试听起点超过歌曲长度")
        section = slice(a, a + 15 * RATE)
        vocal, backing = vocal[section], backing[section]
        if not cfg.get("vocal_only"):
            sf.write(run / "lead.wav", dry[section], RATE, subtype="FLOAT")
        if cfg["separate"] and not cfg.get("vocal_only"):
            sf.write(run / "backing.wav", backing, RATE, subtype="FLOAT")
    sf.write(run / "vocal.wav", vocal, RATE, subtype="PCM_24")
    if cfg.get("vocal_only"):
        print("已导出纯人声", round(len(vocal) / RATE, 2), "秒", flush=True)
        return
    print("混音与导出", flush=True)
    y = mix(vocal, backing, cfg)
    sf.write(run / "mix.wav", y, RATE, subtype="PCM_24")
    sf.write(run / "mix.mp3", y, RATE, bitrate_mode="CONSTANT", compression_level=0.0)
    print("已导出", round(len(y) / RATE, 2), "秒", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
