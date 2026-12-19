"""Aligned frozen encoder features for the V6 character decoder."""

import json
import torch
from torch.nn import functional as F
from scipy.signal import resample_poly
from .articulation import RATE, features, content_session
from .content import DIGEST
from .features import verify
from .pitch import Pitch
from .phones import phone_logits


def encoder(path, device):
    import whisper

    verify(path, DIGEST)
    enc = whisper.load_model(str(path), device="cpu").encoder
    enc.blocks = enc.blocks[:9]
    return enc.eval().requires_grad_(False).to(device)


@torch.no_grad()
def semantic(enc, x, n, *, separate=False, rate=16000):
    import whisper

    wave = F.pad(torch.from_numpy(x).to(enc.conv1.weight.device), (0, 3200))
    mel = whisper.log_mel_spectrogram(wave)
    h = F.gelu(enc.conv2(F.gelu(enc.conv1(mel[None])))).transpose(1, 2)
    h = h + enc.positional_embedding[: h.size(1)]
    layers = []
    for i, block in enumerate(enc.blocks):
        h = block(h)
        if i in (5, 8):
            layers.append(F.layer_norm(h[0], (768,)))
    pos = torch.arange(n, device=h.device) / 2
    if separate:
        # Preserve the V3.6 pair and align resampled views on the original clock.
        pos = (pos * (rate / 16000)).clamp_max(h.shape[1] - 1)
        pair = torch.cat(layers, dim=-1)
        return torch.lerp(
            pair[pos.long()], pair[pos.ceil().long()], pos.frac()[:, None]
        )
    return (
        torch.lerp(
            layers[0][pos.long()] + layers[1][pos.long()],
            layers[0][pos.ceil().long()] + layers[1][pos.ceil().long()],
            pos.frac()[:, None],
        )
        * 0.5
    )


def prepare(
    manifest,
    root,
    models,
    folder,
    device,
    *,
    filter_harmony=False,
    v62=False,
    v64=False,
):
    import soundfile as sf

    torch.set_num_threads(3)
    rows = json.loads(manifest.read_text(encoding="utf8"))
    enc = encoder(models / "small.pt", device)
    pitch = Pitch(models / "rmvpe.onnx")
    folder.mkdir(exist_ok=True, parents=True)
    session = content_session(models / "vec-768-layer-12.onnx")
    for i, row in enumerate(rows):
        dest = folder / f"{i:04d}.pt"
        y, s = sf.read(root / row["name"], dtype="float32")
        if y.ndim == 2:
            y = y.mean(1)
        y = resample_poly(y, RATE, s)
        if not RATE <= len(y) <= 10 * RATE:
            raise ValueError("Use 1 to 10 second clips")
        y *= 0.85 / max(0.05, abs(y).max())
        timeline = None
        if filter_harmony and v62:
            from .v62_lead import analyze

            y, timeline, _ = analyze(y, models, pitch)
        elif filter_harmony:
            from . import v6_pitch

            timeline = v6_pitch.timeline(y, pitch, competitors=True)
            y = v6_pitch.filter_harmony(y, timeline)
        x = resample_poly(y, 160, 441)
        _, _, c, f, *extra = next(
            features(
                y,
                models / "vec-768-layer-12.onnx",
                pitch,
                session=session,
                with_confidence=True,
                timeline=timeline,
            )
        )
        # Resampling rounds up. V6 energy and F0 must cover the same full hops.
        if len(f) * 441 > len(y):
            f = f[: len(y) // 441]
            extra[0] = extra[0][: len(f)]
        n = len(f)
        w = semantic(enc, x, n).half().cpu()
        guide = None
        if row.get("aligned"):
            guide = torch.load(
                root / (row["name"] + ".guide"),
                weights_only=True,
                map_location="cpu",
            )
            if len(guide) < n:
                guide = F.pad(guide, (0, 0, 0, n - len(guide)))
            guide = guide[:n]
        logits = (
            None
            if guide is not None and not v64
            else phone_logits(x, models / "ja/model_q4.onnx")
        )
        torch.save(
            dict(
                name=row["name"],
                split=row["split"],
                c=c,
                w=w,
                f=f,
                confidence=extra[0],
                audio=torch.tensor(y[: n * 441]),
                logits=torch.tensor(logits) if logits is not None else None,
                guide=guide,
                text=row.get("text", ""),
                phones=row.get("phones", []),
            ),
            dest,
        )
        print(i, n, row["split"], flush=True)
