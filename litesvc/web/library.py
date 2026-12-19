"""Resolve local voices and immutable run directories."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHONE_VERSIONS = ("6.4", "6.5")
LEAD_VERSIONS = ("6.2", "6.3", *PHONE_VERSIONS)
V6_VERSIONS = ("6", *LEAD_VERSIONS)
OUT = ROOT / "outputs"
RUNS = OUT / "studio"
AUDIO = {".ogg", ".mp3", ".wav", ".flac"}


def lead_ready():
    return (ROOT / "tools/checkpoints/lead-v62.pt").is_file()


def activity_ready():
    return (ROOT / "tools/checkpoints/lead-v63.pt").is_file()


def independent_content(voice):
    return bool(
        voice.get("independent")
        and voice.get("settings", {}).get("content") == "role-contentvec-v1"
        and not voice.get("dual")
    )


def compatible62(voice):
    return (
        independent_content(voice)
        and not voice["settings"].get("articulation")
        and not voice["settings"].get("generator")
    )


def has_phone_adapter(voice):
    return (
        independent_content(voice)
        and voice["settings"].get("articulation") == "role-phone-film-v1"
    )


def compatible64(voice):
    return has_phone_adapter(voice) and not voice["settings"].get("generator")


def compatible65(voice):
    return (
        has_phone_adapter(voice)
        and voice["settings"].get("generator") == "rvc-onset-v1"
    )


def can_initialize(voice, version, role):
    return (
        version in PHONE_VERSIONS
        and voice.get("role") == role
        and (
            compatible62(voice)
            or compatible64(voice)
            or (version == "6.5" and compatible65(voice))
        )
    )


def humming_ready():
    return all(
        (ROOT / "tools/checkpoints" / name).is_file()
        for name in ("yamnet.onnx", "ja/model_q4.onnx")
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def files(folder):
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO and not p.is_symlink()
    )


def publish(key, bundle, diffusion, style=None, labels=()):
    """Publish a complete independent inference bundle in one rename."""
    import shutil
    from tempfile import TemporaryDirectory

    root = ROOT / "model"
    root.mkdir(exist_ok=True)
    if not key or Path(key).name != key or key in (".", ".."):
        raise ValueError("Invalid model id")
    dest = root / key
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=root) as staging:
        folder = Path(staging) / "bundle"
        shutil.copytree(bundle, folder)
        shutil.copyfile(diffusion, folder / "diffusion.pt")
        if labels:
            shutil.copyfile(style, folder / "styles.pt")
            save(folder / "labels.json", list(labels))
        folder.rename(dest)


V6_SETTINGS = {
    "rvc_steps": ("独立 RVC 训练步数", 1, 30000, 320),
    "warm": ("融合预热步数", 0, 30000, 400),
    "joint": ("联合训练步数", 1, 30000, 320),
    "batch_size": ("RVC 和联合训练实际批大小", 1, 64, 2),
    "accumulate": ("联合生成器梯度累积次数", 1, 32, 2),
    "interval": ("验证间隔（步）", 1, 30000, 80),
    "fusion_lr": ("融合网络学习率", 0.00002, 0.01, 0.00035),
    "role_lr": ("角色基准学习率", 0.00002, 0.01, 0.00012),
    "edge_weight": ("联合音素边界权重", 0.0, 5.0, 0.2),
    "delta_weight": ("Mel 差分权重", 0.0, 5.0, 0.8),
    "seed": ("训练随机种子", 0, 2147483647, 51),
}


V6_EXTRA = {
    "phone_weight": ("音素分类权重", 0.0, 3.0, 0.30),
    "ctc_weight": ("生成音素 CTC 权重", 0.0, 1.0, 0.04),
    "harmonic_weight": ("F0 谐波最小池化对抗权重", 0.0, 0.3, 0.03),
    "adv_weight": ("音素对抗权重", 0.0, 0.3, 0.015),
    "pitch_weight": ("音高动态权重", 0.0, 3.0, 0.20),
    "energy_weight": ("能量包络权重", 0.0, 3.0, 0.25),
}


def v6_ready():
    tools = ROOT / "tools"
    rvc = tools / "rvc" if (tools / "rvc").is_dir() else tools / "rvc-rin"
    return all(
        (rvc / name).is_file()
        for name in (
            "f0G40k.pth",
            "f0D40k.pth",
            "configs/v1/40k.json",
            "infer/lib/infer_pack/models.py",
            "infer/lib/train/losses.py",
        )
    ) and all(
        (ROOT / "tools" / f).is_file()
        for f in (
            "checkpoints/small.pt",
            "checkpoints/rmvpe.onnx",
            "checkpoints/vec-768-layer-12.onnx",
            "checkpoints/ja/model_q4.onnx",
        )
    )


def voices():
    models = {}
    for profile in sorted((ROOT / "model").glob("*/voice.json")):
        bundle = profile.parent
        try:
            meta = read(profile)
            compact = meta["model"] == "nsf-weights-v1"
            if meta.get("version") == "7C":
                continue
            if not compact and meta["model"] != "nsf-v1":
                continue
            required = [
                "best.pt",
                "diffusion.pt",
                "small.pt",
                "rmvpe.onnx",
                "vocoder.oudep",
            ]
            if not compact:
                required.append("bank.pt")
            if not all((bundle / f).is_file() for f in required):
                continue
            style = bundle / "styles.pt"
            labels = (
                read(bundle / "labels.json") if style.is_file() and not compact else []
            )
            name = meta["voice"]
            if (
                not isinstance(name, str)
                or not isinstance(labels, list)
                or not all(isinstance(v, str) for v in labels)
            ):
                continue
            if compact:
                name += " · 精简包"
            elif name.casefold() != bundle.name.casefold():
                name += " · " + bundle.name[:15]
            models[bundle.name] = dict(
                name=name,
                bundle=bundle,
                diff=bundle / "diffusion.pt",
                style=style,
                labels=labels,
                compact=compact,
                v6=(bundle / "v6.pt").is_file()
                and (bundle / "consonants.ts").is_file()
                and (ROOT / "tools/checkpoints/vec-768-layer-12.onnx").is_file(),
            )
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return include_v6_voices(models)


def include_v6_voices(models):
    base = models.get("rin")
    if not (
        base
        and (base["bundle"] / "consonants.ts").is_file()
        and (ROOT / "tools/checkpoints/vec-768-layer-12.onnx").is_file()
    ):
        base = None
    for path in sorted((ROOT / "model").glob("*/v6-role.json")):
        try:
            info = read(path)
            role = info["voice"]
            independent = info.get("format") == "independent-v1"
            dual = info.get("diction") == "whisper-nsf-v1"
            if dual and not all(
                (path.parent / "whisper" / name).is_file()
                for name in ("voice.json", "bank.pt", "best.pt", "diffusion.pt")
            ):
                continue
            if independent:
                if not all(
                    (path.parent / f).is_file() for f in ("base.json", "generator.ts")
                ):
                    continue
            elif not base or "format" in info:
                continue
            checkpoint = path.with_name("v6.pt")
            if (
                isinstance(role, str)
                and checkpoint.is_file()
                and path.parent.name not in models
            ):
                models[path.parent.name] = dict(
                    name=role
                    + (
                        " · V6.5 "
                        if info.get("settings", {}).get("generator") == "rvc-onset-v1"
                        else " · V6.4 "
                        if info.get("settings", {}).get("articulation")
                        == "role-phone-film-v1"
                        else " · V6.2 "
                        if info.get("settings", {}).get("frontend") == "v6.2"
                        else " · 双解码 "
                        if info.get("diction")
                        else " · ContentVec "
                        if info.get("settings", {}).get("content")
                        else " · 蒸馏 "
                        if info.get("settings", {}).get("teacher")
                        else " · 独立 "
                        if independent
                        else " · 旧版 "
                    )
                    + path.parent.name[-6:],
                    role=role,
                    bundle=path.parent if independent else base["bundle"],
                    checkpoint=checkpoint,
                    independent=independent,
                    dual=dual,
                    diction36=independent and (path.parent / "diction36.pt").is_file(),
                    settings=info.get("settings", {}) if independent else {},
                    samples=info.get("samples"),
                    labels=[],
                    v6=True,
                )
        except (ValueError, OSError, KeyError, TypeError):
            continue
    return models


def options(data, models):
    action = data["action"]
    version = data["version"]
    if action not in (
        "train",
        "pipeline",
        "cover",
        "preview",
        "split",
    ) or version not in ("3.6", *V6_VERSIONS):
        raise ValueError("未知任务或版本")
    cfg = dict(action=action, version=version)
    if data.get("diction36") is True and action != "split":
        if version != "6.5":
            raise ValueError("V3.6 咬字分支仅适用于 V6.5")
        cfg["diction36"] = True
    for name, low, high, default in [
        ("steps", 1, 30000, 3000),
        ("diffSteps", 1, 10000, 1400),
        ("styleSteps", 1, 10000, 900),
        ("limit", 8, 5000, 160),
        ("shift", -12, 12, 0),
        ("start", 0, 7200, 0),
        ("iterations", 1, 32, 8),
        ("strength", 0, 1, 0.65),
        ("retrieve", 0, 1, 1.0),
        ("pitch", 0, 1, 1.0),
        ("energy", 0, 1, 1.0),
        ("timbre", 0, 1, 1.0),
        ("vocal", -24, 12, 0.0),
        ("backing", -60, 12, 0.0),
    ]:
        value = type(default)(data.get(name, default))
        if not low <= value <= high:
            raise ValueError("参数超出范围 " + name)
        cfg[name] = value
    cfg.update(
        vocal_only=data.get("vocal_only") is True and action != "split",
        separate=bool(data.get("separate", True)),
        repair=bool(data.get("repair", True)),
        expand=bool(data.get("expand", True)),
    )
    if version in V6_VERSIONS:
        from .stems import karaoke_ready

        if version in PHONE_VERSIONS:
            cfg["phrase"] = True
        elif version == "6.3":
            cfg["phrase"] = data.get("phrase", True) is True
        if version in LEAD_VERSIONS:
            if (
                version in ("6.3", *PHONE_VERSIONS)
                and action in ("cover", "preview", "pipeline")
                and not activity_ready()
            ):
                raise ValueError(
                    f"V{version} 需要先运行 python -m litesvc train-lead-v63"
                )
            if data.get("solo") or data.get("train_solo"):
                raise ValueError(f"V{version} 需要保留完整人声，请关闭 Karaoke")
            if action != "split" and (not lead_ready() or not humming_ready()):
                raise ValueError(
                    f"V{version} 需要通用主唱判别器、YAMNet 和日语 CTC，请查看 README"
                )
        cfg["humming"] = action in ("cover", "preview", "pipeline") and (
            version in LEAD_VERSIONS or data.get("humming") is True
        )
        if cfg["humming"] and data.get("solo") is True:
            raise ValueError("保留哼唱时请关闭 Karaoke 过滤")
        if cfg["humming"] and not humming_ready():
            raise ValueError("请安装 YAMNet 和日语音素识别模型")
        cfg["solo"] = action != "train" and data.get("solo") is True
        cfg["train_solo"] = (
            action in ("train", "pipeline")
            and data.get("kind") == "song"
            and data.get("train_solo") is True
        )
        if (cfg["solo"] or cfg["train_solo"]) and not karaoke_ready():
            raise ValueError(
                "过滤和声需要 tools/stems 下的 Karaoke 权重、配置和模型源码"
            )
    if action != "train":
        source = Path(data["source"]).resolve()
        if not source.is_file() or source.suffix.lower() not in AUDIO:
            raise ValueError("请选择有效音频")
        cfg["source"] = str(source)
    if (
        version in V6_VERSIONS
        and action in ("cover", "preview", "pipeline")
        and data.get("cover_align", True) is True
    ):
        cfg["cover_align"] = True
        selected = data.get("lyrics", "").strip()
        lyrics = Path(selected).resolve() if selected else None
        if not selected and data.get("cover_sidecar") is True:
            found = [
                source.with_suffix(ext)
                for ext in (".lrc", ".lab", ".txt")
                if source.with_suffix(ext).is_file()
            ]
            if len(found) > 1:
                raise ValueError("目标歌曲有多份同名歌词，请指定其中一份")
            if found:
                lyrics = found[0]
                cfg["cover_sidecar"] = True
        if lyrics is not None:
            if not lyrics.is_file() or lyrics.suffix.lower() not in {
                ".txt",
                ".lab",
                ".lrc",
            }:
                raise ValueError("请提供 TXT、LAB 或 LRC 歌词文件")
            cfg["lyrics"] = str(lyrics)
            cfg["cover_clean"] = (
                lyrics.suffix.lower() == ".lrc"
                and data.get("cover_clean", True) is True
            )
            cfg["cover_sync"] = (
                cfg["cover_clean"] and data.get("cover_sync", True) is True
            )
        elif data.get("cover_auto") is True:
            cfg["cover_auto"] = True
        if (lyrics or cfg.get("cover_auto")) and not (
            ROOT / "tools/checkpoints/ja/model_q4.onnx"
        ).is_file():
            raise ValueError("歌词对齐需要日语 CTC 模型")
    if version in V6_VERSIONS and action in ("train", "pipeline"):
        if not v6_ready():
            raise ValueError(
                "训练需要 RVC v2 源码和通用 G/D 权重、Whisper、RMVPE、ContentVec 和日语 CTC"
            )
        cfg["sidecars"] = bool(data.get("sidecars", False))
        cfg["clean_lrc"] = cfg["sidecars"] and data.get("clean_lrc", True) is True
        cfg["sync_lyrics"] = cfg["clean_lrc"] and data.get("sync_lyrics", True) is True
        cfg["auto_lyrics"] = cfg["sidecars"] and data.get("auto_lyrics") is True
        cfg["v6_settings"] = {}
        settings = {**V6_SETTINGS, **V6_EXTRA}
        for key, (title, low, high, default) in settings.items():
            raw = data.get(key, default)
            value = type(default)(raw)
            if not low <= value <= high or float(raw) != value:
                raise ValueError("参数超出范围 " + title)
            cfg["v6_settings"][key] = value
    if action in ("train", "pipeline"):
        folder = data.get("folder", "").strip()
        role = data.get("role", "").strip()
        kind = data.get("kind")
        if not role or len(role) > 50 or not folder or not Path(folder).is_dir():
            raise ValueError("请填写角色名并选择样本文件夹")
        if kind not in ("song", "dry", "speech") and not (
            kind == "mixed" and version in V6_VERSIONS
        ):
            raise ValueError("请指定样本类型")
        if version in V6_VERSIONS:
            cfg["expand"] = False
        if version in PHONE_VERSIONS and data.get("init_model"):
            key = data["init_model"]
            base = models.get(key, {})
            if not can_initialize(base, version, role):
                raise ValueError(f"V{version} 续训必须选择同名独立角色")
            cfg["init_model"] = key
        group = (
            data.get("group", "none")
            if kind != "speech" and version == "3.6"
            else "none"
        )
        if group not in ("none", "folder", "file"):
            raise ValueError("未知声线分组")
        cfg.update(
            folder=str(Path(folder).resolve()), role=role, kind=kind, group=group
        )
    elif action != "split":
        key = data["model"]
        if key not in models:
            raise ValueError("请选择已有模型")
        label = data.get("label", "") if version == "3.6" else ""
        if label and label not in models[key]["labels"]:
            raise ValueError("声线与当前模型不匹配")
        if version in V6_VERSIONS and not models[key].get("v6"):
            raise ValueError("请选择已训练的 V6 角色")
        if cfg.get("diction36") and not models[key].get("diction36"):
            raise ValueError("所选角色缺少 V3.6 咬字分支")
        if version == "6.5" and not compatible65(models[key]):
            raise ValueError("请选择含 V6.5 辅音生成器的独立角色")
        if version != "6.5" and models[key].get("settings", {}).get("generator"):
            raise ValueError("此角色仅支持 V6.5")
        if version == "6.4" and not compatible64(models[key]):
            raise ValueError("请选择带有 V6.4 音素条件的角色")
        if version in ("6", "6.2", "6.3") and models[key].get("settings", {}).get(
            "articulation"
        ):
            raise ValueError("此角色仅支持 V6.4")
        if version in ("6.2", "6.3") and not compatible62(models[key]):
            raise ValueError(f"V{version} 请选择独立训练的角色 ContentVec 模型")
        if version == "3.6" and models[key].get("checkpoint"):
            raise ValueError("请选择 V3.6 角色")
        cfg.update(model=key, label=label)
        if models[key].get("compact"):
            cfg["retrieve"] = 0.0
    return cfg
