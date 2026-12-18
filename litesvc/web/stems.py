"""Local BS-RoFormer inference with overlapped windows."""

import hashlib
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


def isolate(x, device):
    import torch

    model = separator(device)
    pad = RATE
    n = 8 * pad
    padded = np.pad(x, ((pad, n + pad), (0, 0)), mode="reflect")
    total = np.zeros_like(padded)
    norm = np.zeros_like(total[:, :1])
    win = np.ones((n, 1), "float32")
    win[: 2 * pad, 0] = np.sin(np.linspace(0, np.pi / 2, 2 * pad)) ** 2
    win[-2 * pad :] = win[: 2 * pad][::-1]
    for i in range(0, len(x), n - 2 * pad):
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
    digest = hashlib.sha256(b"BS317-1")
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
    vocal = isolate(x, device)
    TRACK_CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TRACK_CACHE) as tmp:
        path = Path(tmp) / "vocal.wav"
        sf.write(path, vocal, RATE, subtype="FLOAT")
        path.replace(dest)
    return vocal
