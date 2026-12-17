"""Run one studio task in a cancellable child process."""

from pathlib import Path
import hashlib
import sys
import numpy as np
import soundfile as sf
import torch
from ..acoustic import nsf, diffusion
from ..acoustic.features import verify
from ..acoustic.styles import SingingStyle
from .library import ROOT, read, save, voices
from .stems import RATE, lead, load_audio, isolate, separator


def target(cfg, run, device):
    source = Path(cfg["source"])
    preview = cfg["action"] == "preview"
    x = load_audio(source, 15 if preview else None, cfg["start"] if preview else 0)
    if cfg["separate"] or cfg["action"] == "split":
        print("分离目标人声与伴奏", source.name, flush=True)
        key = hashlib.sha256(b"BS317-1" + x.tobytes()).hexdigest()
        dest = ROOT / "cache/studio" / (key + ".wav")
        if dest.is_file():
            print("使用已校验音源对应的分轨缓存", flush=True)
            vocal = sf.read(dest, dtype="float32")[0]
        else:
            vocal = isolate(x, device)
            separator.cache_clear()
            dest.parent.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix(".tmp.wav")
            sf.write(temp, vocal, RATE, subtype="FLOAT")
            temp.replace(dest)
        backing = x - vocal
        sf.write(run / "backing.wav", backing, RATE, subtype="FLOAT")
    else:
        vocal = x
        backing = np.zeros_like(x)
    dry = lead(vocal)
    sf.write(run / "lead.wav", dry, RATE, subtype="FLOAT")
    if dry.std() < 1e-5:
        raise ValueError("未检测到有效人声")
    return dry, backing


def convert(cfg, voice, dry, device):
    b = voice["bundle"]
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
    if cfg.get("articulation"):
        from ..acoustic.articulation import apply, features
        from ..acoustic.pitch import Pitch

        print("生成角色辅音与起音", flush=True)
        clips = features(
            dry,
            ROOT / "checkpoints/vec-768-layer-12.onnx",
            Pitch(b / "rmvpe.onnx"),
            cfg["shift"],
            cfg["repair"],
        )
        result = apply(
            result, clips, b, meta, device, clarity=cfg.get("clarity", False)
        )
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
    dry, backing = target(cfg, run, device)
    if action == "split":
        return
    voice = voices()[cfg["model"]]
    print("加载", cfg["version"], voice["name"], flush=True)
    vocal = convert(cfg, voice, dry, device)
    sf.write(run / "vocal.wav", vocal, RATE, subtype="PCM_24")
    print("混音与导出", flush=True)
    y = mix(vocal, backing, cfg)
    sf.write(run / "mix.wav", y, RATE, subtype="PCM_24")
    sf.write(run / "mix.mp3", y, RATE, bitrate_mode="CONSTANT", compression_level=0.0)
    print("已导出", round(len(y) / RATE, 2), "秒", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
