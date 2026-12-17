"""Optional target-trained articulation branch for LiteSVC."""

import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

RATE = 44100
HOP = 441
BINS = 40
VEC_SHA = "b3886e7dff1495cda514f94f4680a7b1261e05d6929f5c764cdb17934b413c2a"


class Articulation(nn.Module):
    def __init__(self):
        super().__init__()
        self.content = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128))
        self.uv = nn.Embedding(2, 128)
        self.pitch = nn.Embedding(256, 128)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(128, 256, 3, padding=d, dilation=d),
                nn.GLU(dim=1),
                nn.Dropout(0.08),
                nn.Conv1d(128, 128, 1),
            )
            for d in (1, 2, 4, 2, 1)
        )
        self.out = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, BINS))

    def forward(self, c, f):
        uv = (f > 0).long()
        pitch = (12 * torch.log2(f.clamp_min(1) / 55) * 3 + 1).round().clamp(
            1, 255
        ).long() * uv
        x = self.content(c) + 0.35 * self.uv(uv) + 0.08 * self.pitch(pitch)
        x = x.transpose(1, 2)
        for block in self.blocks:
            x = x + block(x)
        return self.out(x.transpose(1, 2))


def retrieve(c, bank, skip=None):
    result = []
    norm = bank.square().sum(1)
    for part in c.split(192):
        dist = part.square().sum(1, keepdim=True) + norm - 2 * part @ bank.T
        if skip is not None:
            dist[:, skip] = torch.inf
        v, idx = dist.topk(8, largest=False)
        w = F.normalize(v.clamp_min(0.0001).pow(-2), p=1, dim=1)
        result.append((bank[idx] * w[:, :, None]).sum(1))
    return torch.cat(result)


def inputs(c, f, bank, skip=None):
    ref = retrieve(c, bank, skip)
    # Keep consonant transitions local. Give voiced frames more target context.
    x = F.interpolate(torch.cat([c, ref], 1).T[None], size=len(f), mode="nearest")[0].T
    a, b = x.chunk(2, dim=1)
    return torch.lerp(a, b, (0.22 + 0.33 * (f > 0).float())[:, None])


def diction_units(content, f, retrieved):
    """Keep fast phonetic detail and transfer only slow, voiced retrieval offsets."""
    raw = F.interpolate(content.T[None], size=len(f), mode="nearest")[0].T
    # Measure changes before repeating frames at the decoder rate.
    change = 1 - F.cosine_similarity(content[1:], content[:-1])
    edge = torch.maximum(F.pad(change, (1, 0)), F.pad(change, (0, 1)))
    edge = F.interpolate(edge[None, None], size=len(f), mode="nearest")
    stable = (f > 0).float() * (1 - 3 * edge).clamp(0, 1)
    gate = F.avg_pool1d(stable, 9, 1, 4, count_include_pad=False)
    offset = F.avg_pool1d((retrieved - raw).T[None], 9, 1, 4, count_include_pad=False)
    return raw + (offset * gate * stable)[0].T


def transition_weight(content, f):
    """Find changes in articulation independently of note pitch."""
    # ContentVec frames are 20 ms apart. Compare across the centre frame.
    context = F.pad(content.T[None], (1, 1), mode="replicate")[0].T
    distance = 1 - F.cosine_similarity(context[:-2], context[2:])
    change = ((distance - 0.12) / 0.36).clamp(0, 1)
    change = F.interpolate(
        change[None, None], size=len(f), mode="linear", align_corners=False
    )
    # Briefly favour the direct decoder on either side of a voicing break.
    boundary = F.pad((f > 0).float().diff().abs(), (1, 0))
    boundary = F.max_pool1d(boundary[None, None], 5, 1, 2)
    return F.avg_pool1d(
        torch.maximum(change, boundary), 5, 1, 2, count_include_pad=False
    )[0, 0]


def spectrum(y):
    w = torch.hann_window(1024, device=y.device)
    z = torch.stft(y, 1024, HOP, window=w, return_complex=True)
    fb = torchaudio.functional.melscale_fbanks(
        513, 80, 15500, BINS, RATE, mel_scale="slaney"
    ).to(y.device)
    power = z.abs().square().T @ fb
    log = (power / power.sum(1, keepdim=True).clamp_min(1e-6)).clamp_min(
        1e-7
    ).log() * 0.5
    return log, z, fb


CONSONANT_SHA = "24c984f3fa03144f813827b62d3116b6dbcf46fe58a23884ecc92632f7d4fd91"


def generate(decoder, units, f):
    from scipy.signal import resample_poly
    import math

    lo, hi = [1127 * math.log1p(h / 700) for h in (50, 1100)]
    pitch = (
        ((1127 * torch.log1p(f / 700) - lo) * 254 / (hi - lo) + 1)
        .clamp(1, 255)
        .round()
        .long()
    )
    audio = decoder(units[None], pitch[None], f[None])[0, 0]
    return torch.as_tensor(
        resample_poly(audio.cpu().numpy(), 441, 400), device=f.device
    )


def restore(y, pred, f, strength, aux=None):
    if not strength or len(y) < 1024:
        return y
    log, z, fb = spectrum(y)
    n = len(log)

    def align(x):
        return F.pad(x.T[None], (0, max(n - len(x), 0)), mode="replicate")[0].T[:n]

    pred = align(pred)
    voiced = align((f > 0).float()[:, None])
    # Emphasize releases and noisy consonants. Preserve vowel harmonics and pitch.
    delta = pred - log
    change = F.pad(pred.diff(dim=0).relu().mean(-1), (1, 0))
    onset = (change * 2.5).clamp(0, 1)[:, None]
    gate = (0.33 + 0.48 * (1 - voiced) + 0.32 * onset).clamp_max(1)
    gain = delta.clamp(-1.15, 1.0) * gate
    gain = F.avg_pool1d(gain.T[None], 3, 1, 1, count_include_pad=False)[0].T
    hz = torch.arange(z.shape[0], device=y.device) * RATE / 1024
    band = ((hz - 600) / 1300).clamp(0, 1) * ((15000 - hz) / 5000).clamp(0, 1)
    response = (F.normalize(fb, p=1, dim=1) @ gain.T) * band[:, None]
    shaped = z * (strength * response).exp()
    if aux is not None:
        # Use the second NSF decoder for consonants. Keep the main phase on vowels.
        aux = F.pad(aux, (0, max(0, len(y) - len(aux))))[: len(y)]
        _, alt, _ = spectrum(aux)

        def smooth(x, k):
            return F.avg_pool1d(x[None], k, 1, k // 2, count_include_pad=False)[0]

        def rms(z):
            return smooth(z.abs().square().mean(0, keepdim=True), 9).sqrt()

        alt = alt * (rms(z) / (rms(alt) + 0.005)).clamp(max=2.5)
        unvoiced = smooth(1 - voiced.T, 5)
        bright = ((hz - 900) / 2500).clamp(0, 1)[:, None]
        # Avoid phase cancellation on pitched partials during attacks.
        fundamental = align(f[:, None]).T.clamp_min(1)
        harmonics = hz[:, None] / fundamental
        between = ((harmonics - harmonics.round()).abs() * 3).clamp_max(1)
        mask = (
            unvoiced * (0.84 + 0.15 * bright) + 0.65 * onset.T * bright * between
        ).clamp(0, 0.99)
        # Spectral contour from the target decoder, without summing two pitched notes.
        env = smooth(alt.abs(), 3)
        sm = smooth(shaped.abs(), 3)
        ratio = ((env + 0.002) / (sm + 0.002)).clamp(0.38, 2.6)
        shaped = shaped * ratio.pow((0.75 + 0.21 * onset.T) * bright * (1 - mask))
        shaped = shaped * (1 - 0.21 * between * voiced.T * bright * (1 - onset.T))
        shaped = shaped * (1 - mask).sqrt() + alt * mask.sqrt()
    return torch.istft(
        shaped,
        1024,
        HOP,
        window=torch.hann_window(1024, device=y.device),
        length=len(y),
    )


def clarity_first(y, pred, f, aux, transition=None):
    """Keep one coherent NSF phase through consonants and voiced transitions."""
    if len(y) < 1024 or not len(f):
        return y
    aux = F.pad(aux, (0, max(len(y) - len(aux), 0)))[: len(y)]
    main, z, fb = spectrum(y)
    secondary, carrier, _ = spectrum(aux)
    n = len(main)

    def align(x):
        return x[torch.arange(n, device=y.device).clamp_max(len(x) - 1)]

    def smooth(x, width):
        return F.avg_pool1d(x.T[None], width, 1, width // 2, count_include_pad=False)[
            0
        ].T

    # Match phrase dynamics, allowing faster attacks in the auxiliary waveform.
    def level(spec):
        return smooth(spec.abs().square().mean(0)[:, None], 11).sqrt()

    reference = level(z)
    gain = (reference / (level(carrier) + 0.002)).clamp(max=3.5)
    voiced = smooth(align(f > 0).float()[:, None], 7)
    # Keep the low/mid vocal colour, without transferring pitch-locked partials.
    colour = smooth(main - secondary, 9).clamp(-0.85, 0.85)
    target = (align(pred) - secondary).clamp(-0.7, 0.7)
    correction = 0.48 * voiced * colour + 0.18 * target
    if transition is not None:
        correction *= 1 - 0.85 * align(transition)[:, None]
    hz = torch.arange(len(z), device=y.device) * RATE / 1024
    band = ((hz - 160) / 340).clamp(0, 1) * ((5500 - hz) / 2500).clamp(0, 1)
    response = (F.normalize(fb, p=1, dim=1) @ correction.T) * band[:, None]
    out = carrier * gain.T * response.exp()
    return torch.istft(
        out, 1024, HOP, window=torch.hann_window(1024, device=y.device), length=len(y)
    )


def join_at_rest(left, right):
    """Crossfade once in a quiet part of the overlap to avoid doubled phonemes."""
    import numpy as np
    from scipy.ndimage import uniform_filter1d

    n = len(left)
    width = min(n, 1323)
    energy = uniform_filter1d(left**2 + right**2, width)
    lo = (n - width) // 4
    cut = lo + int(np.argmin(energy[lo + width // 2 : n - lo - width + width // 2 + 1]))
    blend = np.linspace(0, 1, width)
    right[:cut] = left[:cut]
    stop = cut + width
    right[cut:stop] = left[cut:stop] * (1 - blend) + right[cut:stop] * blend


@torch.inference_mode()
def apply(y, clips, bundle, meta, device, *, repair=True, direct_edges=True):
    import numpy as np
    from .singing import steady_notes

    weights = torch.load(
        bundle / "articulation.pt", weights_only=True, map_location="cpu"
    )
    if (
        weights["voice"] != meta["voice"]
        or weights["base"] != meta["sha256"]["best.pt"]
    ):
        raise ValueError("Articulation checkpoint does not match this voice")
    model = Articulation()
    model.load_state_dict(weights["weights"])
    model = model.eval().to(device)
    bank = weights["bank"].to(device).float()
    from .features import verify

    verify(bundle / "consonants.ts", CONSONANT_SHA)
    with (bundle / "consonants.ts").open("rb") as stream:
        decoder = torch.jit.load(stream, map_location=device).eval()
    result = np.zeros_like(y)
    sustain = np.zeros(len(y) // HOP + 1, dtype=np.float32)
    transitions = np.zeros_like(sustain)
    end = 0
    for offset, size, c, f in clips:
        x = torch.as_tensor(y[offset : offset + size], device=device)
        # Use the same contour for the pitch embedding and NSF excitation.
        contour, hold = steady_notes(f.cpu().numpy(), repair)
        f = torch.from_numpy(contour).to(device)
        start = offset // HOP
        mask = sustain[start : start + len(hold)]
        np.maximum(mask, hold[: len(mask)], out=mask)
        if size < 1024 or not len(f) or not len(c):
            part = x.cpu().numpy().copy()
        else:
            content = c.to(device).float()
            u = inputs(content, f, bank)
            pred = model(u[None], f[None])[0]
            edge = (
                transition_weight(content, f) if direct_edges else torch.zeros_like(f)
            )
            # Preserve the same decoder phase throughout. At boundaries use
            # frame-local retrieval instead of pooling across adjacent phones.
            units = torch.lerp(diction_units(content, f, u), u, edge[:, None])
            aux = generate(decoder, units, f)
            part = clarity_first(x, pred, f, aux, edge).cpu().numpy()
            region = transitions[start : start + len(edge)]
            np.maximum(region, edge.cpu().numpy()[: len(region)], out=region)
        overlap = max(0, min(end - offset, size))
        if overlap:
            join_at_rest(result[offset : offset + overlap], part[:overlap])
        result[offset : offset + size] = part
        end = offset + size
    if end != len(y) or not np.isfinite(result).all():
        raise ValueError("Incomplete articulation output")
    result = result / max(1.0, abs(result).max() / 0.97)
    return fuse_diction(y, result, sustain, transitions)


def envelope_decoder(base, carrier, sustain=None, transition=None):
    """Transfer slow spectral envelopes without summing two different phases."""
    window = torch.hann_window(1024, device=base.device)
    reference, voice = torch.stft(
        torch.stack([base, carrier]), 1024, HOP, window=window, return_complex=True
    )

    def envelope(z):
        # Average over five bins and 30 ms to avoid matching individual partials.
        return F.avg_pool2d(
            z.abs()[None, None].square(), (5, 3), 1, (2, 1), count_include_pad=False
        )[0, 0].sqrt()

    def level(z):
        return F.avg_pool1d(
            z.abs().square().sum(0)[None, None], 11, 1, 5, count_include_pad=False
        )[0].sqrt()

    hz = torch.arange(len(voice), device=base.device)[:, None] * RATE / 1024
    # Keep V4 above 5.4 kHz and taper the contribution of V3.6 from 3.6 kHz.
    band = ((5400 - hz) / 1800).clamp(0, 1)
    ratio = envelope(reference) / (envelope(voice) + 0.001)
    ratio = ratio * level(voice) / (level(reference) + 0.01)
    log_gain = ratio.clamp(0.18, 5).log() * (0.88 * band)
    if sustain is not None:
        # Moving harmonics crossing bins in the two decoders can modulate
        # the gain. Stabilize the transfer, leaving carrier phase untouched.
        smooth = F.avg_pool1d(log_gain[None], 13, 1, 6, count_include_pad=False)[0]
        log_gain = torch.lerp(log_gain, smooth, 0.85 * sustain)
    if transition is not None:
        log_gain *= 1 - 0.9 * transition
    return torch.istft(
        voice * log_gain.exp(), 1024, HOP, window=window, length=len(base)
    )


def fuse_diction(base, carrier, sustain=None, transitions=None):
    """Run the two-branch decoder with bounded memory on full songs."""
    import numpy as np
    from .phones import presence

    if len(base) != len(carrier):
        raise ValueError("Diction branches must have the same length")
    if len(base) < 1024:
        return carrier
    result = np.zeros_like(base)
    end = 0
    for i in range(0, len(base), 10 * RATE):
        start = max(0, i - RATE)
        stop = min(len(base), i + 11 * RATE)
        frames = slice(start // HOP, stop // HOP + 1)
        part = envelope_decoder(
            torch.from_numpy(base[start:stop]),
            torch.from_numpy(carrier[start:stop]),
            None if sustain is None else torch.from_numpy(sustain[frames]),
            None if transitions is None else torch.from_numpy(transitions[frames]),
        ).numpy()
        if start < end:
            join_at_rest(result[start:end], part[: end - start])
        result[start:stop] = part
        end = stop
    result /= max(1.0, abs(result).max() / 0.97)
    return presence(result, db=1.8)


def content_session(path):
    import onnxruntime as ort
    from .features import verify

    verify(path, VEC_SHA)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def features(
    dry,
    path,
    tracker,
    semitones=0,
    repair=True,
    *,
    session=None,
    with_confidence=False,
    timeline=None,
):
    import numpy as np
    from scipy.signal import resample_poly
    from .singing import repair_octaves

    vec = content_session(path) if session is None else session
    entry = vec.get_inputs()[0]
    for i in range(0, len(dry), 10 * RATE):
        a = max(i - RATE, 0)
        y = dry[a : i + 11 * RATE]
        x = resample_poly(y, 160, 441).astype(np.float32)
        if len(x) < 400:
            yield (a, len(y), torch.empty(0, 768), torch.empty(0)) + (
                (torch.empty(0),) if with_confidence else ()
            )
            continue
        z = torch.from_numpy(
            vec.run(None, {entry.name: x.reshape([1] * (len(entry.shape) - 1) + [-1])})[
                0
            ]
        ).squeeze(0)
        if z.shape[-1] != 768:
            z = z.T
        n = len(x) // 160
        if timeline is None:
            track = tracker(torch.tensor(x), np.arange(n) / 100, 0.03)
        else:
            n = min(n, len(timeline["f0"]) - a // 441, len(y) // 441)
            start = a // 441
            track = {k: v[start : start + n] for k, v in timeline.items()}
        f = track["f0"]
        yield (
            a,
            len(y),
            z.half(),
            torch.from_numpy(repair_octaves(f) if repair else f)
            * (2 ** (semitones / 12)),
        ) + ((torch.from_numpy(track["confidence"]),) if with_confidence else ())
