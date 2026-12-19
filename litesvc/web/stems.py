"""Local BS-RoFormer inference with overlapped windows."""

import hashlib
import os
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from functools import lru_cache
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .library import ROOT

RATE = 44100
STEMS = ROOT / "tools/stems"


def load_audio(path, seconds=None, start=0):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        if start * sr >= len(f):
            raise ValueError("试听起点超过歌曲长度")
        f.seek(start * sr)
        x = f.read(
            -1 if seconds is None else seconds * sr, dtype="float32", always_2d=True
        )
    if x.shape[1] > 2 or len(x) < 0.1 * sr or not np.isfinite(x).all():
        raise ValueError(f"无效音频 {path.name}")
    if sr != RATE:
        x = resample_poly(x, RATE, sr, axis=0)
    return np.broadcast_to(x, (len(x), 2)).copy()


@lru_cache(maxsize=1)
def separator(device):
    import torch
    import yaml

    sys.path.insert(0, str(STEMS))
    from models.bs_roformer.bs_roformer import BSRoformer

    path = STEMS / "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa"
        ):
            raise ValueError("分轨模型校验失败")
    cfg = yaml.safe_load(
        (STEMS / "vocals.yaml").read_text().replace("!!python/tuple", "")
    )["model"]
    model = BSRoformer(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    )
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    )
    return model.to(device).eval()


KARAOKE = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"


def karaoke_ready():
    return all(
        (STEMS / name).is_file()
        for name in (KARAOKE, "karaoke.yaml", "models/bs_roformer/mel_band_roformer.py")
    )


@lru_cache(maxsize=1)
def karaoke_model(device):
    import torch
    import yaml

    os.environ.setdefault("NUMBA_CACHE_DIR", str(STEMS / "numba"))
    if str(STEMS) not in sys.path:
        sys.path.insert(0, str(STEMS))
    from models.bs_roformer.mel_band_roformer import MelBandRoformer

    path = STEMS / KARAOKE
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813"
        ):
            raise ValueError("分轨模型校验失败")
    cfg = yaml.safe_load(
        (STEMS / "karaoke.yaml")
        .read_text(encoding="utf8")
        .replace("!!python/tuple", "")
    )["model"]
    model = MelBandRoformer(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def isolate(x, device):
    return _render(x, device, separator(device), False)


def _render(x, device, model, karaoke):
    import torch

    n = 8 * RATE
    pad = 6 * RATE if karaoke else RATE
    hop = n - pad if karaoke else n - 2 * pad
    padded = np.pad(x, ((pad, n + pad), (0, 0)), mode="reflect")
    total = np.zeros_like(padded)
    norm = np.zeros_like(total[:, :1])
    if karaoke:
        win = np.hanning(n).astype("float32")[:, None]
    else:
        win = np.ones((n, 1), "float32")
        win[: 2 * pad, 0] = np.sin(np.linspace(0, np.pi / 2, 2 * pad)) ** 2
        win[-2 * pad :] = win[: 2 * pad][::-1]
    for i in range(0, len(x) + (pad if karaoke else 0), hop):
        buf = torch.from_numpy(padded[i : i + n].T.copy())[None].to(device)
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"),
        ):
            y = model(buf)[0].float().cpu().numpy().reshape(2, n).T
        if not np.isfinite(y).all():
            raise ValueError("分轨出现非有限值")
        total[i : i + n] += y * win
        norm[i : i + n] += win
        if i % (30 * RATE) == 0:
            print(f"分轨 {i // RATE} / {len(x) // RATE} 秒", flush=True)
    return total[pad : pad + len(x)] / norm[pad : pad + len(x)]


def lead(x):
    from litesvc.acoustic.singing import focus_lead

    return focus_lead(x, RATE) if (x[:, 0] != x[:, 1]).any() else x[:, 0].copy()


TRACK_CACHE = ROOT / "cache/webui/tracks"


def cached_isolate(x, device):
    """Share BS317 vocal stems between training, preview and full conversion."""
    return _cached(x, device, b"BS317-1", isolate)


def _solo(x, device):
    print("分离主唱与叠唱", flush=True)
    y = _render(x, device, karaoke_model(device), True)
    if y.std() < 1e-6 and x.std() > 1e-4:
        raise ValueError("主唱分离结果为静音，请关闭过滤后检查原音")
    return y


def solo(x, device):
    return _cached(x, device, b"solo-aufr33-viperx-1", _solo)


def _cached(x, device, tag, render):
    digest = hashlib.sha256(tag)
    digest.update(np.ascontiguousarray(x))
    dest = TRACK_CACHE / (digest.hexdigest() + ".wav")
    if dest.is_file():
        try:
            with sf.SoundFile(dest) as f:
                if (f.samplerate, f.channels, f.frames, f.subtype) == (
                    RATE,
                    2,
                    len(x),
                    "FLOAT",
                ):
                    vocal = f.read(dtype="float32")
                    if vocal.shape == x.shape and np.isfinite(vocal).all():
                        print("复用分轨缓存", flush=True)
                        return vocal
        except (OSError, RuntimeError):
            pass
    vocal = render(x, device)
    TRACK_CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TRACK_CACHE) as tmp:
        path = Path(tmp) / "vocal.wav"
        sf.write(path, vocal, RATE, subtype="FLOAT")
        path.replace(dest)
    return vocal
