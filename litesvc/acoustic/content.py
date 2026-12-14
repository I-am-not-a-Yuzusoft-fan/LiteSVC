"""Frozen multilingual Whisper Small encoder, 20 ms per content frame."""

DIGEST = "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794"


class Content:
    def __init__(self, path):
        import torch
        import whisper

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = whisper.load_model(str(path), device="cpu").encoder
        self.encoder = encoder.eval().requires_grad_(False).to(self.device)

    def __call__(self, audio, time):
        import torch
        import whisper

        parts = []
        for chunk in audio.split(480000):
            valid = (len(chunk) + 319) // 320
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk))
            encoded = self.encoder(mel[None].to(self.device))
            parts.append(encoded[0, :valid].cpu())
        frames = torch.cat(parts)
        pos = torch.from_numpy(time * 50).clamp(max=len(frames) - 1)
        left = pos.long()
        right = (left + 1).clamp(max=len(frames) - 1)
        content = torch.lerp(frames[left], frames[right], (pos - left).float()[:, None])
        return dict(content=content.numpy())
