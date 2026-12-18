"""Japanese CTC labels. Human transcripts and acoustic pseudo-labels stay distinct."""

import os
from pathlib import Path
import re
from functools import lru_cache
import numpy as np
from scipy.special import log_softmax
import torch

SYMBOLS = "PAD UNK SOS EOS a i u e o I U k g s z t d n h b p m y r w f j v N cl sh ch ts ky gy hy by py my ny ry fy ty dy kw gw pau sil".split()
VOCAB = {v: i for i, v in enumerate(SYMBOLS)}


@lru_cache(maxsize=1)
def japanese_reader():
    try:
        import pyopenjtalk
    except ImportError as e:
        raise ValueError("含汉字的歌词需安装 pyopenjtalk 或先转为日语发音假名") from e
    directory = (
        Path(__file__).resolve().parents[2]
        / "tools/checkpoints/open_jtalk_dic_utf_8-1.11"
    )
    if not (directory / "sys.dic").is_file():
        directory = Path(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR))
    if not (directory / "sys.dic").is_file():
        raise ValueError("缺少 Open JTalk 词典，请按 README 配置或改用发音假名")
    try:
        local = os.path.relpath(directory)
    except ValueError:
        local = str(directory)
    return pyopenjtalk.OpenJTalk(os.fsencode(local))


def tokens(text="", phones=()):
    if phones:
        seq = phones.split() if isinstance(phones, str) else phones
    elif text:
        if re.search(r"[一-鿿々0-9]", text):
            seq = japanese_reader().g2p(text, join=False)
        else:
            seq = kana(text)
    else:
        return []
    if not seq or any(p not in VOCAB or VOCAB[p] < 4 for p in seq):
        raise ValueError(f"日语音素序列无效 {seq}")
    return [VOCAB[p] for p in seq]


def kana(text):
    """Offline kana transcription. For ambiguous readings supply explicit phones."""
    import unicodedata

    s = unicodedata.normalize("NFKC", text)
    s = "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in s)
    table = {}
    for consonant, letters in zip(
        ("", "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "r", "y", "w"),
        (
            "あいうえお",
            "かきくけこ",
            "がぎぐげご",
            "さしすせそ",
            "ざじずぜぞ",
            "たちつてと",
            "だぢづでど",
            "なにぬねの",
            "はひふへほ",
            "ばびぶべぼ",
            "ぱぴぷぺぽ",
            "まみむめも",
            "らりるれろ",
            "や_ゆ_よ",
            "わ___を",
        ),
        strict=True,
    ):
        for c, v in zip(letters, "aiueo"):
            if c != "_":
                table[c] = [consonant, v] if consonant else [v]
    table.update(
        {
            "し": ["sh", "i"],
            "じ": ["j", "i"],
            "ぢ": ["j", "i"],
            "ち": ["ch", "i"],
            "つ": ["ts", "u"],
            "づ": ["z", "u"],
            "ふ": ["f", "u"],
            "を": ["o"],
            "ん": ["N"],
            "っ": ["cl"],
            "ゔ": ["v", "u"],
        }
    )
    out = []
    for c in s:
        if c.isspace() or c in "。、，,.!?！？…・♪「」":
            continue
        if c in table:
            out.extend(table[c])
        elif c == "ー" and out and out[-1] in "aiueo":
            out.append(out[-1])
        elif c in "ゃゅょ" and len(out) >= 2 and out[-1] == "i":
            if out[-2] not in ("sh", "ch", "j"):
                out[-2] += "y"
            out[-1] = {"ゃ": "a", "ゅ": "u", "ょ": "o"}[c]
        elif c in "ぁぃぅぇぉ" and out:
            out[-1] = "aiueo"["ぁぃぅぇぉ".index(c)]
        else:
            raise ValueError("请将日语歌词转为发音假名，或直接填写空格分隔的音素")
    return out


def force(logp, ids):
    """Max-sum CTC alignment including mandatory blanks between duplicates."""
    symbols = np.zeros(2 * len(ids) + 1, dtype=int)
    symbols[1::2] = ids
    skip = (symbols != 0) & (symbols != np.roll(symbols, 2))
    skip[:2] = False
    scores = np.full(len(symbols), -np.inf)
    scores[0] = 0
    back = np.zeros((len(logp), len(scores)), dtype=np.uint8)
    for i, frame in enumerate(logp):
        options = np.stack(
            (
                scores,
                np.r_[-np.inf, scores[:-1]],
                np.where(skip, np.roll(scores, 2), -np.inf),
            )
        )
        back[i] = options.argmax(0)
        scores = options.max(0) + frame[symbols]
    state = len(scores) - 2 + scores[-2:].argmax()
    if not np.isfinite(scores[state]):
        raise ValueError("歌词音素数量超过可对齐帧数，请核对录音和文本")
    path = np.empty(len(logp), dtype=int)
    for i in reversed(range(len(logp))):
        path[i] = state
        state -= back[i, state]
    return np.array(
        [
            np.argmax(np.where(path == 2 * j + 1, logp[:, k], -np.inf))
            for j, k in enumerate(ids)
        ]
    )


def align(logits, n, ids=()):
    """Return frame phone, confidence, edge, and sparse token centres at 100 Hz."""
    if logits.shape[1] != len(SYMBOLS) or not np.isfinite(logits).all():
        raise ValueError("Expected finite 48-class Japanese CTC logits")
    lp = log_softmax(logits, axis=1)
    if ids:
        peaks = force(lp, ids)
        seq = np.asarray(ids)
        weight = 1.0
    else:
        best = lp.argmax(1)
        peaks = np.flatnonzero((best >= 4) & (best != np.r_[-1, best[:-1]]))
        seq = best[peaks]
        weight = 0.3
    result = np.zeros((n, 4), np.float32)
    if len(peaks):
        centres = np.minimum(peaks * 2 + 1, n - 1)
        strength = np.exp(lp[peaks, seq])
        if ids and (strength < 0.01).mean() > 0.5:
            raise ValueError("歌词与录音对齐置信度过低，请检查发音或时间范围")
        t = np.arange(n)
        edges = (centres[:-1] + centres[1:]) / 2
        idx = np.searchsorted(edges, t)
        result[:, 0] = seq[idx]
        distance = np.abs(t - centres[idx])
        result[:, 1] = (
            weight * strength[idx] ** 0.5 * np.clip((45 - distance) / 20, 0, 1)
        )
        result[centres, 3] = seq
        # Only adjacent cuts can supply the maximum Gaussian at this frame.
        if len(edges):
            left = edges[np.maximum(idx - 1, 0)]
            right = edges[np.minimum(idx, len(edges) - 1)]
            nearest = np.minimum(np.abs(t - left), np.abs(t - right))
            result[:, 2] = np.exp(-0.5 * (nearest / 1.5) ** 2)
    return torch.from_numpy(result)


def transcript(path):
    """Read one short sidecar. .lab = phones, .txt = sung reading."""
    value = path.read_text(encoding="utf-8-sig").strip()
    if not value:
        raise ValueError(f"空歌词文件 {path.name}")
    if path.suffix.lower() == ".lab":
        return tokens(phones=value)
    return tokens(value)


def segment_logits(audio, model):
    from .phones import phone_logits
    from scipy.signal import resample_poly

    # 20 ms grid with context on interior blocks. Pad only the final block.
    x = resample_poly(audio, 160, 441).astype(np.float32)
    frames = len(x) // 320
    if frames < 2:
        raise ValueError("歌词片段太短")
    pieces = []
    padded = np.pad(x, (0, 400))
    for i in range(0, frames, 500):
        start = max(0, i - 50)
        stop = min(frames, i + 500)
        z = phone_logits(padded[320 * start : 320 * (stop + 50)], model)
        pieces.append(z[i - start : stop - start])
    return np.concatenate(pieces)


def timed_phones(value, n):
    """Explicit half-open intervals in seconds, with zero guidance in gaps."""
    result = torch.zeros(n, 4)
    previous = 0
    for number, line in enumerate(value.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or fields[2] not in SYMBOLS[4:]:
            raise ValueError(f"LAB 第 {number} 行需要起始秒、结束秒、一个日语音素")
        start, end = map(float, fields[:2])
        if not 0 <= start < end <= (n + 1) / 100:
            raise ValueError(f"LAB 第 {number} 行时间超出音频范围，请使用秒")
        a, b = round(100 * start), min(n, round(100 * end))
        if a < previous or b - a < 2:
            raise ValueError(f"LAB 第 {number} 行重叠或不足两帧")
        phone = VOCAB[fields[2]]
        result[a:b, 0] = phone
        result[a:b, 1] = 1
        result[(a + b) // 2, 3] = phone
        # Mark only known boundaries. Unlabelled audio stays fully unguided.
        t = torch.arange(a, b)
        d = torch.minimum(t - a, b - t)
        result[a:b, 2] = torch.exp(-0.5 * (d / 1.5).square())
        previous = b
    return result


def lyric_guide(audio, path, model):
    """Align either a whole transcript or line-synced kana LRC, before cropping."""
    n = len(audio) // 441
    if path.suffix.lower() == ".lab":
        value = path.read_text(encoding="utf-8-sig").strip()
        if re.match(r"[+\d.\-]", value):
            return timed_phones(value, n)
    if path.suffix.lower() != ".lrc":
        return align(segment_logits(audio, model), n, transcript(path))
    result = torch.zeros((n, 4))
    lines = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stamps = re.findall(r"\[(\d+):(\d+(?:\.\d+)?)\]", line)
        text = re.sub(r"\[[^\]]+\]", "", line).strip()
        for m, s in stamps:
            lines.append((round((int(m) * 60 + float(s)) * 100), text))
    lines.sort()
    if not any(text and a < n for a, text in lines):
        raise ValueError("LRC 没有录音范围内的有效歌词")
    for i, (a, text) in enumerate(lines):
        if not text or a >= n:
            continue
        b = min(n, lines[i + 1][0]) if i + 1 < len(lines) else n
        logits = segment_logits(audio[a * 441 : b * 441], model)
        result[a:b] = align(logits, b - a, tokens(text))
    return result


def save_alignment(guide, output):
    """Store centres and conditioning strengths, not inferred exact durations."""
    lines = ["center_seconds\tphone\tguide_weight"]
    for t in guide[:, 3].nonzero().flatten().tolist():
        symbol = SYMBOLS[int(guide[t, 3])]
        lines.append(f"{t / 100:.2f}\t{symbol}\t{guide[t, 1]:.4f}")
    output.write_text("\n".join(lines) + "\n", encoding="utf8")
