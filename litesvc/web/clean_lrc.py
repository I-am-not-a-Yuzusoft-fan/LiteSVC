"""Clean Japanese / translated LRC sidecars into per-run training artifacts."""

from collections import defaultdict
import json
from functools import lru_cache
import re
import unicodedata

import torch

from ..acoustic.v6_lyrics import (
    align,
    segment_logits,
    tokens,
    save_alignment,
    japanese_reader,
)

STAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
KANA = re.compile("[ぁ-ゖァ-ヺ]")
HAN = re.compile("[一-鿿々]")
CREDIT = re.compile(
    r"^(?:作[詞词曲]|編曲|编曲|歌手|歌唱|歌|唄|演唱|翻译|翻譯|収録元|制作|製作|词|曲|歌詞|歌名|原唱|混音|出品|专辑|lyrics|vocal|music)\s*[:∶]|^TVアニメ|^.*\s+-\s+.*$",
    re.I,
)
END = re.compile(
    r"^(?:end|おわり|[終终]わり|完|間奏|前奏|伴奏|纯音乐|instrumental|music|hm[~〜]*)$",
    re.I,
)


def clean(raw, title):
    groups = defaultdict(list)
    events = []
    for line in raw.splitlines():
        text = unicodedata.normalize("NFKC", re.sub(r"\[[^\]]+\]", "", line)).strip()
        for m, s in STAMP.findall(line):
            groups[int(m) * 6000 + round(float(s) * 100)].append(text)
    bilingual = (
        sum(
            any(KANA.search(x) for x in xs)
            and any(HAN.search(x) and not KANA.search(x) for x in xs)
            for xs in groups.values()
        )
        >= 2
    )
    rows = []
    for a, xs in sorted(groups.items()):
        choices = []
        for x in xs:
            t = x.strip("【】 ").strip()
            if not t or END.fullmatch(t):
                continue
            if CREDIT.search(t) or (a == 0 and t == title.split(" - ")[0]):
                events.append([a, "credit", x])
                continue
            if KANA.search(t):
                rank = 3
            elif re.search("[a-zA-Z]", t) and not HAN.search(t):
                rank = 2
            elif HAN.search(t) and not bilingual:
                rank = 1
            else:
                events.append([a, "translation_or_ambiguous", x])
                continue
            # Remove pronunciation glosses, keeping the kanji once.
            t = re.sub(r"(?<=[一-鿿々])\([ぁ-ゖァ-ヺー]+\)", "", t)
            choices.append((rank, t))
        if choices:
            best = max(choices, key=lambda item: item[0])
            choices.remove(best)
            events.extend([a, "duplicate", x] for _, x in choices)
            rows.append((a, best[1]))
        elif any(not x or END.fullmatch(x.strip("【】 ")) for x in xs):
            rows.append((a, ""))
    return rows, events


# A small pronunciation lexicon avoids spelling out common English words in Japanese.
LOANWORDS = {
    "i": "アイ",
    "you": "ユー",
    "you're": "ユア",
    "my": "マイ",
    "me": "ミー",
    "hope": "ホープ",
    "so": "ソー",
    "still": "スティル",
    "love": "ラブ",
    "only": "オンリー",
    "forever": "フォーエバー",
    "feeling": "フィーリング",
    "heart": "ハート",
    "once": "ワンス",
    "again": "アゲイン",
    "wait": "ウェイト",
    "for": "フォー",
}


def pronunciation(text):
    return re.sub(
        r"[A-Za-z]+(?:['’][A-Za-z]+)?",
        lambda m: LOANWORDS.get(m[0].lower().replace("’", "'"), m[0]),
        text,
    )


def reading(text, use_dictionary=False):
    if use_dictionary:
        return tokens(phones=japanese_reader().g2p(text, join=False))
    return tokens(text)


@lru_cache(maxsize=4096)
def encode(text):
    return reading(pronunciation(text), bool(re.search("[a-zA-Z]", text)))


def grams(text):
    try:
        seq = encode(text)
    except ValueError:
        return set()
    return {tuple(seq[i : i + 5]) for i in range(len(seq) - 4)}


def candidates(path, rows, segments):
    """Shortlist other lyrics only for a clearly mismatched same-name file."""
    from .lyric_sync import reliable

    heard = set()
    for seg in reliable(segments):
        heard.update(grams(seg["text"].strip()))
    if len(heard) < 40:
        return []

    def score(lines):
        keys = set()
        for _, line in lines:
            keys.update(grams(line))
        return len(keys & heard) / len(heard)

    base = score(rows)
    if base >= 0.22:
        return []
    choices = []
    for other in sorted(path.parent.glob("*.lrc")):
        if other == path or other.is_symlink() or not other.is_file():
            continue
        try:
            raw = other.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        if raw.startswith("[by:LiteSVC Whisper ja]"):
            continue
        lyrics, events = clean(raw, other.stem)
        value = score(lyrics)
        if value >= max(0.22, base + 0.15):
            choices.append((value, other, lyrics, events))
    return sorted(choices, reverse=True)[:2]


def process(path, audio, ctc, out, *, segments=None, allow_search=True):
    rows, events = clean(path.read_text(encoding="utf-8-sig"), path.stem)
    n = len(audio) // 441
    logits = segment_logits(audio, ctc) if segments else None
    return align_rows(
        path,
        rows,
        events,
        n,
        out,
        logits,
        segments,
        audio,
        ctc,
        allow_search=allow_search,
    )


def align_rows(
    path,
    rows,
    events,
    n,
    out,
    logits,
    segments,
    audio=None,
    ctc=None,
    *,
    allow_search=True,
):
    from .transcripts import timestamp
    from .lyric_sync import sync

    timing = [{} for _ in rows]
    source = path.name
    if segments:

        def evaluate(lines):
            labels = []
            for _, text in lines:
                try:
                    labels.append(encode(text) if text else [])
                except ValueError:
                    labels.append([])
            adjusted, details = sync(lines, labels, segments, logits, n, encode)
            verified = [r for r in details if r["timing"] == "verified"]
            return len(verified), adjusted, details

        best, adjusted, timing = evaluate(rows)
        if allow_search and best < max(3, len(rows) * 0.2):
            alternatives = []
            for score, other, lines, removed in candidates(path, rows, segments):
                count, alternative, details = evaluate(lines)
                if count >= max(4, best + 3, len(lines) * 0.25):
                    offsets = sorted(
                        r["offset"] for r in details if r["timing"] == "verified"
                    )
                    median = offsets[len(offsets) // 2]
                    spread = sum(min(10, abs(v - median)) for v in offsets) / count
                    alternatives.append(
                        (
                            score + count / len(lines) - 0.05 * spread,
                            other.name,
                            alternative,
                            details,
                            removed,
                        )
                    )
            alternatives.sort(reverse=True)
            if alternatives and (
                len(alternatives) == 1 or alternatives[0][0] - alternatives[1][0] > 0.05
            ):
                _, source, adjusted, timing, events = alternatives[0]
                print(
                    "Whisper 与 CTC 匹配到其他歌词", path.name, "→", source, flush=True
                )
        rows = adjusted
    out.mkdir(exist_ok=True, parents=True)
    (out / path.name).write_text(
        "".join(timestamp(a) + x + "\n" for a, x in rows), encoding="utf8"
    )
    guide = torch.zeros(n, 4)
    report = []
    for k, ((a, text), (stop, _)) in enumerate(zip(rows, rows[1:] + [(n, "")])):
        if not text:
            continue
        b = min(n, stop)
        row = dict(start=a / 100, end=b / 100, text=text, **timing[k])
        report.append(row)
        try:
            if b - a < 5:
                raise ValueError("时间窗过短或超出音频")
            english = bool(re.search("[a-zA-Z]", text))
            if english:
                row["reading"] = pronunciation(text)
            ids = encode(text)
            z = (
                segment_logits(audio[a * 441 : b * 441], ctc)
                if logits is None
                else logits[a // 2 : b // 2]
            )
            g = align(z, b - a, ids)
        except ValueError as exc:
            row.update(status="skipped", reason=str(exc))
            continue
        w = g[g[:, 3] > 0, 1]
        mean = float(w.mean())
        row.update(
            status="review"
            if mean < 0.5 or english or row.get("timing") == "inferred"
            else "aligned",
            weight=mean,
            phones=len(w),
        )
        guide[a:b] = g
    save_alignment(guide, out / path.with_suffix(".tsv").name)
    (out / path.with_suffix(".json").name).write_text(
        json.dumps(
            dict(source=source, lines=report, removed=events),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    count = sum(r["status"] != "skipped" for r in report)
    print(
        "LRC 清洗与对齐",
        path.name,
        count,
        "/",
        len(report),
        "待复核",
        sum(r["status"] == "review" for r in report),
        flush=True,
    )
    if not count:
        print("无有效对齐，使用弱监督", flush=True)
        return None
    return guide
