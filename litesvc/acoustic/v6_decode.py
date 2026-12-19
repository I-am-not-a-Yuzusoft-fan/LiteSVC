"""V6 single-phase decoder with phoneme-aware dual encoder conditioning."""

import math
import torch
from torch.nn import functional as F
from .articulation import CONSONANT_SHA, retrieve
from .features import verify
from . import v6_content, v64_phone, v65_generator


def base_info(bundle):
    import json

    if (bundle / "base.json").is_file():
        data = json.loads((bundle / "base.json").read_text())
        if data["format"] != "rvc-v2-f0-40k":
            raise ValueError("Unknown V6 base")
        return data["sha256"], None
    meta = json.loads((bundle / "voice.json").read_text(encoding="utf8"))
    return meta["sha256"]["best.pt"], meta["voice"]


def carrier(bundle, device):
    path = bundle / "consonants.ts"
    generic = (bundle / "base.json").is_file()
    if generic:
        path = bundle / "generator.ts"
    verify(path, base_info(bundle)[0] if generic else CONSONANT_SHA)
    with path.open("rb") as fp:
        net = torch.jit.load(fp, map_location=device).eval()
    for name, p in net.named_parameters():
        p.requires_grad_(
            name.startswith(
                ("model.emb_g.", "model.dec." if generic else "model.dec.cond.")
            )
        )
    return net


def coarse(f):
    lo, hi = [1127 * math.log1p(h / 700) for h in (50, 1100)]
    pitch = (
        ((1127 * torch.log1p(f / 700) - lo) * 254 / (hi - lo) + 1)
        .clamp(1, 255)
        .round()
        .long()
    )
    return pitch


def decode(net, units, f):
    return net(units, coarse(f), f)[:, 0]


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
    hum=None,
    jump_guard=False,
    lead_gain=None,
    phrase_controls=None,
    transitions=(),
    v64=False,
    v65=False,
    diction36=False,
):
    import json
    import numpy as np
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import resample_poly
    from . import sustain
    from .v6 import Singer, prosody
    from .articulation import join_at_rest

    profile = bundle / "v6-role.json"
    info = {}
    if (bundle / "base.json").is_file() and profile.is_file():
        info = json.loads(profile.read_text(encoding="utf8"))
        if info["format"] != "independent-v1" or (voice and voice != info["voice"]):
            raise ValueError("角色配置与当前模型不匹配")
        voice = info["voice"]
        verify(checkpoint or bundle / "v6.pt", info["checkpoint_sha256"])
    state = torch.load(
        checkpoint or bundle / "v6.pt", map_location="cpu", weights_only=True
    )
    base, default_voice = base_info(bundle)
    if (
        state["version"] != 6
        or state["voice"] != (voice or default_voice)
        or state["base"] != base
    ):
        raise ValueError("V6 checkpoint and selected voice do not match")
    if state.get("content") not in (None, v6_content.FORMAT):
        raise ValueError("Unsupported V6 content representation")
    role_content = state.get("content") == v6_content.FORMAT
    if info and info.get("settings", {}).get("content") != state.get("content"):
        raise ValueError("V6 content settings and weights disagree")
    if role_content and (state["bank"].ndim != 2 or state["bank"].shape[1] != 1536):
        raise ValueError("Invalid role ContentVec dictionary")
    net = Singer(role_content=role_content)
    v64 = v64 or v65
    expected = v64_phone.FORMAT if v64 else None
    expected_generator = v65_generator.FORMAT if v65 else None
    if (
        state.get("generator") != expected_generator
        or info.get("settings", {}).get("generator") != expected_generator
    ):
        raise ValueError("V6.5 generator and selected voice do not match")
    if v65:
        net.onsets = v65_generator.ConsonantGenerator()
    if (
        state.get("articulation") != expected
        or info.get("settings", {}).get("articulation") != expected
    ):
        raise ValueError("V6.4 phoneme adapter and selected voice do not match")
    if v64:
        if not role_content or guide is None or phrase_controls is None:
            raise ValueError("V6.4 requires independent role units and phrase controls")
        net.articulation = v64_phone.PhoneAdapter()
    net.protect_onsets = state.get("protect_onsets", False)
    net.load_state_dict(state["weights"], strict=True)
    net.eval().to(device)
    diction = None
    if diction36:
        from . import v65_diction, v65_transitions

        if not v65:
            raise ValueError("V3.6 咬字分支仅用于 V6.5")
        diction = v65_diction.load(bundle, info["checkpoint_sha256"], device)
        print("启用本角色 V3.6 咬字分支", flush=True)
    decoder = carrier(bundle, device)
    params = {n: p for n, p in decoder.named_parameters() if p.requires_grad}
    if set(params) != set(state["role"]):
        raise ValueError("Incomplete V6 character weights")
    for n, p in params.items():
        p.copy_(state["role"][n])
    bank = state["bank"].to(device).float()
    if diction is not None:
        tables = v65_transitions.load(bundle, info["checkpoint_sha256"], bank)
        print(
            "可检索角色音节", sum(key in tables for _, key in transitions), flush=True
        )

    def level(x):
        return np.sqrt(uniform_filter1d(x.astype(float) ** 2, 4410).clip(0))

    anchor = state.get("hum_anchor")
    if hum is not None and anchor is None and info:
        sidecar = bundle / ("hum-" + info["checkpoint_sha256"] + ".npy")
        if sidecar.is_file():
            arr = np.load(sidecar, allow_pickle=False)
            if arr.shape != (768,) or not np.isfinite(arr).all():
                raise ValueError("Invalid V6 hum anchor")
            anchor = torch.from_numpy(arr)
    if phrase_controls is not None:
        from . import v63_phrase

        projector = v63_phrase.projection(bank)
    out = np.zeros_like(dry)
    end = 0
    for offset, size, c, f, w, *extra in clips:
        if offset > end:
            raise ValueError("Gap in V6 content")
        if not len(c) or not len(f):
            part = np.zeros(size, dtype=dry.dtype)
        else:
            pitch, hold, strength = sustain.contour(f.numpy(), extra[0].numpy(), repair)
            start = offset // 441
            if jump_guard and repair:
                from .v62_contour import smooth

                mask = hum[start : start + len(f)] if hum is not None else None
                pitch = smooth(pitch, extra[0].numpy(), mask)
            hz = torch.from_numpy(pitch).to(device)
            if role_content:
                raw, ref, original = v6_content.align(c.to(device).float(), hz, bank)
                if lead_gain is not None:
                    from .v63_lead import hold_reference

                    ref = hold_reference(ref, pitch, lead_gain[start : start + len(f)])
                gate = torch.as_tensor(hold * (0.6 + 0.4 * strength), device=device)
            else:
                raw, ref = aligned(c.to(device).float(), hz, bank)
                ref, gate = sustain.reference(raw, ref, hz, hold, strength)
                ref = torch.lerp(raw, ref, retrieval)
            audio = torch.from_numpy(dry[offset : offset + size])
            dyn = prosody(hz.cpu(), extra[0], audio)
            hint = (
                guide[start : start + len(f)][None].to(device)
                if guide is not None
                else None
            )
            controls = (dyn[None].to(device), hint)
            focus = None
            if phrase_controls is not None and role_content:
                focus = torch.from_numpy(phrase_controls[0][start : start + len(f)]).to(
                    device
                )[None]

            if diction is not None:
                views = w.to(device).float()[None]
                predicted = diction.predict(views, net.role_units)
                active = hint[0, :, 1] > 0
                if lead_gain is not None:
                    active &= torch.as_tensor(
                        lead_gain[start : start + len(f)] > 0.2, device=device
                    )
                if hum is not None:
                    active &= torch.as_tensor(
                        hum[start : start + len(f)] < 0.01, device=device
                    )
                trajectory, amount = v65_transitions.retrieve(
                    predicted,
                    net.role_units.centre,
                    bank,
                    tables,
                    transitions,
                    start,
                    active,
                )
                w = views[0].reshape(len(w), 2, 768).mean(1)
            units, *_ = net(
                raw[None],
                w.to(device).float()[None],
                ref[None],
                hz[None],
                *controls,
                retrieval=retrieval,
                protection=focus,
            )
            if focus is not None:
                detailed = v63_phrase.detail(units, original, projector, focus)
                units = torch.lerp(units, detailed, 0.66)
                if diction is not None:
                    units = v65_diction.blend(units, predicted, hint)
                    units = torch.lerp(units, trajectory, amount * (0.87 * retrieval))
            if hum is not None:
                from .v6_hum import sustain as hum_units

                weight = torch.as_tensor(hum[start : start + len(f)], device=device)
                units = hum_units(units, weight, anchor)
            if focus is not None:
                state_rng = (
                    torch.cuda.get_rng_state(hz.device)
                    if hz.is_cuda
                    else torch.get_rng_state()
                )
            if v65:
                wav = (
                    net.onsets.render(decoder, units, hz[None], hint)[0][0]
                    .cpu()
                    .numpy()
                )
            else:
                wav = decode(decoder, units, hz[None])[0].cpu().numpy()
            if focus is not None:
                from .v63_review import retry

                region = slice(start, start + len(f))
                safe = lead_gain[region].copy()
                if hum is not None:
                    safe[hum[region] > 0.01] = 0

                def recondition():
                    # Preserve the same contour, reference, clock and decoder noise.
                    # Constrain the second pass to confident consonant neighbourhoods.
                    stronger = 1 + 0.65 * focus[..., None]
                    candidate = net(
                        raw[None],
                        w.to(device).float()[None],
                        ref[None],
                        hz[None],
                        *controls,
                        retrieval=retrieval * (1 - 0.45 * focus[..., None]),
                        protection=focus,
                        phone_strength=stronger,
                    )[0]
                    refined = v63_phrase.detail(candidate, original, projector, focus)
                    candidate = torch.lerp(candidate, refined, 0.66)
                    if diction is not None:
                        candidate = v65_diction.blend(candidate, predicted, hint, 1.15)
                        candidate = torch.lerp(
                            candidate, trajectory, amount * (0.92 * retrieval)
                        )
                    if hum is not None:
                        candidate = hum_units(candidate, weight, anchor)
                    return candidate

                def decode_retry(carrier, candidate, f0):
                    return net.onsets.render(
                        carrier, candidate, f0, hint, strength=1.4
                    )[0]

                wav = retry(
                    wav,
                    recondition if v64 else detailed,
                    hz,
                    decoder,
                    phrase_controls[1][region],
                    safe,
                    phrase_controls[2],
                    info.get("spectrum"),
                    decode_retry if v65 else decode,
                    state_rng,
                )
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
    humming=False,
    v62=False,
    v63=False,
    v64=False,
    v65=False,
    diction36=False,
    side=None,
    phrase=False,
):
    from scipy.signal import resample_poly
    from .v6_data import encoder, semantic
    from .articulation import features
    from .pitch import Pitch

    if diction36 and (not v65 or not (bundle / "diction36.pt").is_file()):
        raise ValueError("需要带 V3.6 咬字分支的 V6.5 角色")
    v64 = v64 or v65
    if v64:
        v63 = phrase = True
    common = models if (bundle / "base.json").is_file() else bundle
    tracker = Pitch(common / "rmvpe.onnx")
    from . import v6_pitch
    from .v6_lyrics import lyric_guide, save_alignment

    if lyrics:
        guide = lyric_guide(dry, lyrics, models / "ja/model_q4.onnx")
    if guide is not None and alignment_path is not None:
        save_alignment(guide, alignment_path)
    print("V6 主旋律追踪", flush=True)
    profile = bundle / "v6-role.json"
    use_filter = False
    settings = {}
    if profile.is_file():
        import json

        settings = json.loads(profile.read_text(encoding="utf8")).get("settings", {})
        use_filter = settings.get("content") == v6_content.FORMAT
    if settings.get("generator") != (v65_generator.FORMAT if v65 else None):
        raise ValueError("请匹配 V6.5 辅音生成器和角色包")
    if settings.get("articulation") != (v64_phone.FORMAT if v64 else None):
        raise ValueError("请选择与 V6.4 音素条件匹配的独立角色包")
    if v62 or v63:
        from .v62_lead import analyze

        if (
            not use_filter
            or (bundle / "whisper/voice.json").is_file()
            or not (bundle / "base.json").is_file()
        ):
            raise ValueError("V6.2 需要独立训练的角色 ContentVec 模型")
        source = dry
        dry, timeline, hum = analyze(
            dry, models, tracker, guide, repair=repair, v63=v63, side=side
        )
    else:
        timeline = v6_pitch.timeline(dry, tracker, competitors=use_filter)
        hum = None
        if humming:
            from .v6_hum import detect, trace

            hum = detect(dry, models, timeline, guide)
            trace(dry, timeline, hum)
        if use_filter:
            dry = v6_pitch.filter_harmony(dry, timeline)
            print(
                "V6 检出的竞争声部帧",
                int((timeline.get("competing", torch.zeros(0)) > 0).sum()),
                flush=True,
            )
    phrase_controls = None
    if phrase and v63 and "activity" in timeline:
        from .v63_phrase import controls

        guide, protection, centres = controls(
            source,
            timeline,
            hum,
            models / "ja/model_q4.onnx",
            guide,
            repair,
            v64=v64,
            v65=v65,
            diction36=diction36,
        )
        dry = v6_pitch.filter_harmony(source, timeline)
        phrase_controls = (protection, centres, models / "ja/model_q4.onnx")
    enc = encoder(common / "small.pt", device)

    def clips():
        from .articulation import content_session

        session = content_session(models / "vec-768-layer-12.onnx")
        unfiltered = None
        if phrase_controls is not None:
            unfiltered = features(
                source,
                models / "vec-768-layer-12.onnx",
                tracker,
                shift,
                repair,
                session=session,
                timeline=timeline,
            )
        for a, n, c, f, *extra in features(
            dry,
            models / "vec-768-layer-12.onnx",
            tracker,
            shift,
            repair,
            session=session,
            with_confidence=True,
            timeline=timeline,
        ):
            w = (
                semantic(
                    enc,
                    resample_poly(dry[a : a + n], 160, 441),
                    len(f),
                    separate=diction36,
                ).half()
                if len(f)
                else torch.empty(0, 768)
            )
            if unfiltered is not None:
                from .v63_phrase import merge

                _, _, original, _ = next(unfiltered)
                if len(f) and len(c):
                    control = protection[a // 441 : a // 441 + len(f)]
                    clean = semantic(
                        enc,
                        resample_poly(source[a : a + n], 160, 441),
                        len(f),
                        separate=diction36,
                    ).half()
                    c, w = merge(c, original, control), merge(w, clean, control)
            yield a, n, c, f, w, *extra

    primary = synthesize(
        dry,
        clips(),
        bundle,
        device,
        repair=repair,
        retrieval=retrieval,
        checkpoint=checkpoint,
        voice=voice,
        guide=guide,
        hum=hum,
        jump_guard=v62 or v63,
        lead_gain=timeline.get("lead_gain"),
        phrase_controls=phrase_controls,
        transitions=timeline.get("transitions", ()),
        diction36=diction36,
        v64=v64,
        v65=v65,
    )

    if (bundle / "whisper/voice.json").is_file():
        from .v6_diction import dual_decode

        del tracker, enc
        if device == "cuda":
            torch.cuda.empty_cache()
        secondary = dual_decode(primary, dry, bundle, models, device, shift, repair)
        if hum is None or not hum.any():
            return secondary
        from .v6_hum import resonance
        import numpy as np

        blend = np.interp(
            np.arange(len(primary)) / 441, np.arange(len(hum)), hum
        ).astype(primary.dtype)
        return resonance(secondary + (primary - secondary) * blend, hum)
    profile = bundle / "v6-role.json"
    if profile.is_file():
        import json
        from . import v6_tone

        spectrum = json.loads(profile.read_text(encoding="utf8")).get("spectrum")
        if spectrum is not None:
            primary = v6_tone.apply(primary, dry, spectrum, shift)
    if hum is not None and hum.any():
        from .v6_hum import resonance

        primary = resonance(primary, hum)
    if "lead_gain" in timeline:
        from .v63_lead import envelope

        primary = envelope(primary, timeline["lead_gain"])
    return primary
