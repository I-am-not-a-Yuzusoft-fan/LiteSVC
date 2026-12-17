"""Optional local Japanese transcription for V6 training sources."""

from pathlib import Path

import torch

from ..acoustic.v6_lyrics import align, lyric_guide, segment_logits, tokens

MARK = "[by:LiteSVC Whisper ja]"


def timestamp(frame):
    m, rest = divmod(frame, 6000)
    return f"[{m:02d}:{rest // 100:02d}.{rest % 100:02d}]"


def transcribe(net, audio, device):
    from scipy.signal import resample_poly

    return net.transcribe(
        resample_poly(audio, 160, 441).astype("float32"),
        language="ja",
        task="transcribe",
        temperature=0,
        condition_on_previous_text=False,
        fp16=device == "cuda",
        verbose=None,
    )["segments"]


class Transcripts:
    def __init__(
        self,
        models: Path,
        device,
        generate,
        *,
        clean_dir=None,
        root=None,
        sync_lyrics=False,
    ):
        self.sync_lyrics = sync_lyrics
        self.clean_dir = clean_dir
        self.root = root
        self.models = models
        self.ctc = models / "ja/model_q4.onnx"
        self.device = device
        self.generate = generate
        self.net = None

    def recognize(self, audio):
        if self.net is None:
            import whisper
            from ..acoustic.content import DIGEST
            from ..acoustic.features import verify

            path = self.models / "small.pt"
            verify(path, DIGEST)
            self.net = whisper.load_model(str(path), device=self.device).eval()
        return transcribe(self.net, audio, self.device)

    def create(self, path, audio):
        n = len(audio) // 441
        guide = torch.zeros(n, 4)
        end = 0
        lines = [MARK]
        segments = self.recognize(audio)
        for seg in segments:
            text = seg["text"].strip()
            if (
                not text
                or seg["avg_logprob"] < -1
                or seg["compression_ratio"] > 2.4
                or seg["no_speech_prob"] > 0.6
            ):
                continue
            a = max(end, round(seg["start"] * 100))
            b = min(n, round(seg["end"] * 100))
            if b - a < 10 or "[" in text or "]" in text:
                continue
            try:
                ids = tokens(text)
                guide[a:b] = align(
                    segment_logits(audio[a * 441 : b * 441], self.ctc), b - a, ids
                )
            except ValueError as exc:
                print(
                    "跳过无法对齐的自动歌词", path.name, timestamp(a), exc, flush=True
                )
                continue
            if end and end < a:
                lines.append(timestamp(end))
            lines.append(timestamp(a) + text)
            end = b
        if not end:
            print("没有可靠的日语转写，使用弱监督", path.name, flush=True)
            return None
        lines.append(timestamp(end))
        with path.open("x", encoding="utf8") as stream:
            stream.write("\n".join(lines) + "\n")
        print("已生成日语歌词", path.name, flush=True)
        return guide

    def guide(self, source, audio):
        files = [
            source.with_suffix(ext)
            for ext in (".lab", ".txt", ".lrc")
            if source.with_suffix(ext).is_file()
        ]
        if len(files) > 1:
            raise ValueError(f"{source.name} 请仅保留一个同名歌词文件")
        if not files:
            if not self.generate:
                return None
            path = source.with_suffix(".lrc")
            guide = self.create(path, audio)
            if guide is not None:
                guide[:, 1] *= 0.3
            return guide
        return self.from_file(files[0], audio)

    def from_file(self, path, audio, *, allow_search=True):
        auto = path.suffix.lower() == ".lrc" and path.read_text(
            encoding="utf-8-sig"
        ).startswith(MARK)
        if self.clean_dir is not None and path.suffix.lower() == ".lrc" and not auto:
            from .clean_lrc import process

            print(
                "Whisper 交叉校时与 CTC 强制对齐"
                if self.sync_lyrics
                else "清洗歌词与 CTC 强制对齐",
                path.name,
                flush=True,
            )
            return process(
                path,
                audio,
                self.ctc,
                self.clean_dir / path.parent.relative_to(self.root),
                segments=self.recognize(audio) if self.sync_lyrics else None,
                allow_search=allow_search,
            )
        print("强制音素对齐", path.name, flush=True)
        guide = lyric_guide(audio, path, self.ctc)
        if auto:
            guide[:, 1] *= 0.3
        return guide
