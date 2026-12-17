"""V6 single-phase decoder with phoneme-aware dual encoder conditioning."""

import math
import torch
from torch.nn import functional as F
from .articulation import CONSONANT_SHA, retrieve
from .features import verify


def carrier(bundle, device):
    path = bundle / "consonants.ts"
    verify(path, CONSONANT_SHA)
    with path.open("rb") as fp:
        net = torch.jit.load(fp, map_location=device).eval()
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(("model.emb_g.", "model.dec.cond.")))
    return net


def decode(net, units, f):
    lo, hi = [1127 * math.log1p(h / 700) for h in (50, 1100)]
    pitch = (
        ((1127 * torch.log1p(f / 700) - lo) * 254 / (hi - lo) + 1)
        .clamp(1, 255)
        .round()
        .long()
    )
    return net(units, pitch, f)[:, 0]


def aligned(c, f, bank, skip=None):
    ref = retrieve(c, bank, skip)
    return F.interpolate(torch.cat((c, ref), 1).T[None], size=len(f), mode="nearest")[
        0
    ].T.chunk(2, 1)


@torch.inference_mode()
def synthesize(
    dry,
    clips,
    bundle,
    device,
    *,
    repair=True,
    retrieval=1.0,
    checkpoint=None,
    voice=None,
    guide=None,
):
    import json
    import numpy as np
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import resample_poly
    from . import sustain
    from .v6 import Singer, prosody
    from .articulation import join_at_rest

    state = torch.load(
        checkpoint or bundle / "v6.pt", map_location="cpu", weights_only=True
    )
    meta = json.loads((bundle / "voice.json").read_text(encoding="utf8"))
    if (
        state["version"] != 6
        or state["voice"] != (voice or meta["voice"])
        or state["base"] != meta["sha256"]["best.pt"]
    ):
        raise ValueError("V6 checkpoint and selected voice do not match")
    net = Singer()
    net.load_state_dict(state["weights"], strict=True)
    net.eval().to(device)
    decoder = carrier(bundle, device)
    params = {n: p for n, p in decoder.named_parameters() if p.requires_grad}
    if set(params) != set(state["role"]):
        raise ValueError("Incomplete V6 character weights")
    for n, p in params.items():
        p.copy_(state["role"][n])
    bank = state["bank"].to(device).float()

    def level(x):
        return np.sqrt(uniform_filter1d(x.astype(float) ** 2, 4410).clip(0))

    out = np.zeros_like(dry)
    end = 0
    for offset, size, c, f, w, *extra in clips:
        if offset > end:
            raise ValueError("Gap in V6 content")
        if not len(c) or not len(f):
            part = np.zeros(size, dtype=dry.dtype)
        else:
            pitch, hold, strength = sustain.contour(f.numpy(), extra[0].numpy(), repair)
            hz = torch.from_numpy(pitch).to(device)
            raw, ref = aligned(c.to(device).float(), hz, bank)
            ref, gate = sustain.reference(raw, ref, hz, hold, strength)
            audio = torch.from_numpy(dry[offset : offset + size])
            dyn = prosody(hz.cpu(), extra[0], audio)
            start = offset // 441
            hint = (
                guide[start : start + len(f)][None].to(device)
                if guide is not None
                else None
            )
            controls = (dyn[None].to(device), hint)
            units, *_ = net(
                raw[None],
                w.to(device).float()[None],
                torch.lerp(raw, ref, retrieval)[None],
                hz[None],
                *controls,
            )
            wav = decode(decoder, units, hz[None])[0].cpu().numpy()
            part = resample_poly(wav, 441, 400)
            part = np.pad(part[:size], (0, max(0, size - len(part))))
            gain = np.clip(
                level(dry[offset : offset + size]) / (level(part) + 0.0015), 0, 3.5
            )
            part = sustain.envelope(
                part,
                dry[offset : offset + size],
                gain,
                gate.cpu().numpy(),
                strength,
            )
        overlap = min(size, max(end - offset, 0))
        if overlap:
            join_at_rest(out[offset : offset + overlap], part[:overlap])
        out[offset : offset + size] = part
        end = offset + size
    if end != len(dry) or not np.isfinite(out).all() or out.std() < 1e-6:
        raise ValueError("Invalid V6 audio")
    return out / max(1.0, abs(out).max() / 0.97)


def convert(
    dry,
    bundle,
    models,
    device,
    shift,
    repair,
    retrieval,
    *,
    checkpoint=None,
    voice=None,
    lyrics=None,
    alignment_path=None,
    guide=None,
):
    from scipy.signal import resample_poly
    from .v6_data import encoder, semantic
    from .articulation import features
    from .pitch import Pitch

    tracker = Pitch(bundle / "rmvpe.onnx")
    from . import v6_pitch
    from .v6_lyrics import lyric_guide, save_alignment

    if lyrics:
        guide = lyric_guide(dry, lyrics, models / "ja/model_q4.onnx")
    if guide is not None and alignment_path is not None:
        save_alignment(guide, alignment_path)
    print("V6 主旋律追踪", flush=True)
    timeline = v6_pitch.timeline(dry, tracker)
    enc = encoder(bundle / "small.pt", device)

    def clips():
        for a, n, c, f, *extra in features(
            dry,
            models / "vec-768-layer-12.onnx",
            tracker,
            shift,
            repair,
            with_confidence=True,
            timeline=timeline,
        ):
            w = (
                semantic(enc, resample_poly(dry[a : a + n], 160, 441), len(f)).half()
                if len(f)
                else torch.empty(0, 768)
            )
            yield a, n, c, f, w, *extra

    return synthesize(
        dry,
        clips(),
        bundle,
        device,
        repair=repair,
        retrieval=retrieval,
        checkpoint=checkpoint,
        voice=voice,
        guide=guide,
    )
