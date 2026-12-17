"""Independent BernardoTorres/singer-identity BYOL evaluation, 44.1 kHz mono."""

import torch
from torch.nn import functional as F


class SingerEvaluator:
    def __init__(self, path, device="cpu"):
        from torchvision.models import efficientnet_b0

        state = torch.load(path, map_location="cpu", weights_only=True)
        net = efficientnet_b0(weights=None)
        prefix = "encoder.net.2."
        net.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
        self.net = net.eval().to(device)
        self.mel = state["feature_extractor.spec_layer.mel_basis"].to(device)
        self.window = (
            state["feature_extractor.spec_layer.stft.window_mask"].flatten().to(device)
        )

    @torch.inference_mode()
    def __call__(self, wave):
        if wave.ndim != 2 or wave.shape[1] < 2048:
            raise ValueError("Expected mono batches of at least 2048 samples")
        result = []
        for batch in wave.split(12):
            x = batch.to(self.mel.device)
            x = x / x.abs().amax(1, keepdim=True).clamp_min(1e-4)
            spec = torch.stft(x, 2048, 512, window=self.window, return_complex=True)
            log = (self.mel @ spec.abs().square() + 1e-8).log()
            # Apply the reference Grey2Rgb transform independently per clip.
            gray = log / log.amax((1, 2), keepdim=True).clamp_min(1e-6)
            mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            result.append(
                F.normalize(self.net((gray[:, None] - mean) / std), dim=1).cpu()
            )
        return torch.cat(result).numpy()


def compare(reference, source, candidate, starts):
    """Compare 1.6 s clips pooled in 12 s intervals with a 2 s exclusion guard."""
    import numpy as np

    def center(batch):
        mean = batch.mean(0)
        return mean / max(float(np.linalg.norm(mean)), 1e-9)

    starts = np.asarray(starts)
    if (
        not len(reference)
        or not len(starts)
        or len(starts) != len(source)
        or source.shape != candidate.shape
    ):
        raise ValueError("Need references and aligned source and candidate windows")
    target = center(reference)
    rows = []
    for start in range(0, int(starts.max()) + 1, 12):
        keep = (starts >= start) & (starts < start + 12)
        outside = (starts < start - 2) | (starts >= start + 14)
        if keep.sum() < 2 or not outside.any():
            continue
        z = center(candidate[keep])
        rows.append([start, float(z @ target), float(z @ center(source[outside]))])
    if not rows:
        raise ValueError("Insufficient non-overlapping voiced intervals")
    return dict(rows=rows, scores=np.mean(rows, 0)[1:].tolist())
