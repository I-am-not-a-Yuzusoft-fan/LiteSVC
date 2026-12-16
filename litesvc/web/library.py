"""Resolve local voices and immutable run directories."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
RUNS = OUT / "studio"
AUDIO = {".ogg", ".mp3", ".wav", ".flac"}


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


def voices():
    models = {}

    def add(key, name, bundle, diff, style=None, labels=()):
        if (bundle / "voice.json").is_file() and diff.is_file():
            models[key] = dict(
                name=name,
                bundle=bundle,
                diff=diff,
                style=style,
                labels=list(labels) if style and style.exists() else [],
            )

    base = OUT / "setsuna35"
    add(
        "setsuna",
        "Setsuna",
        base / "range/bundle",
        base / "diffusion/best.pt",
        OUT / "setsuna36/model/styles.pt",
        ("03", "07"),
    )
    for role in ("Lan", "Sakura"):
        add(
            role.lower(),
            role,
            OUT / "rinne34" / role / "bundle",
            OUT / "v35" / role / "anchored/best.pt",
        )
    for profile in sorted((ROOT / "checkpoints").glob("*/voice.json")):
        bundle = profile.parent
        required = (
            "best.pt",
            "diffusion.pt",
            "small.pt",
            "rmvpe.onnx",
            "vocoder.oudep",
        )
        if not all((bundle / f).is_file() for f in required):
            continue
        meta = read(profile)
        if meta.get("model") == "nsf-weights-v1":
            key = "release-" + bundle.name
            add(key, meta["voice"] + " · V3.5 精简包", bundle, bundle / "diffusion.pt")
            models[key]["compact"] = True
    for p in sorted(RUNS.glob("*/voice-ready.json"), reverse=True):
        meta = read(p)
        d = p.parent
        add(
            d.name,
            meta["name"] + " · " + d.name[:15],
            d / "range/bundle",
            d / "diffusion/best.pt",
            d / "styles/styles.pt",
            meta["labels"],
        )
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
    ) or version not in ("3.5", "3.6"):
        raise ValueError("未知任务或版本")
    cfg = dict(action=action, version=version)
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
        separate=bool(data.get("separate", True)),
        repair=bool(data.get("repair", True)),
        expand=bool(data.get("expand", True)),
    )
    if action != "train":
        source = Path(data["source"]).resolve()
        if not source.is_file() or source.suffix.lower() not in AUDIO:
            raise ValueError("请选择有效音频")
        cfg["source"] = str(source)
    if action in ("train", "pipeline"):
        folder = data["folder"].strip()
        role = data["role"].strip()
        kind = data["kind"]
        if not role or len(role) > 50 or not folder or not Path(folder).is_dir():
            raise ValueError("请填写角色名并选择样本文件夹")
        if kind not in ("song", "dry", "speech"):
            raise ValueError("请指定样本类型")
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
        cfg.update(model=key, label=label)
        if models[key].get("compact"):
            cfg["retrieve"] = 0.0
    return cfg
