def load_vocos(weights):
    import hashlib
    import torch

    with weights.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"
        ):
            raise ValueError(
                "incompatible weights: download charactr/vocos-mel-24khz pytorch_model.bin"
            )
    from vocos import Vocos
    from vocos.feature_extractors import MelSpectrogramFeatures
    from vocos.models import VocosBackbone
    from vocos.heads import ISTFTHead

    model = Vocos(
        MelSpectrogramFeatures(),
        VocosBackbone(input_channels=100, dim=512, intermediate_dim=1536, num_layers=8),
        ISTFTHead(512, 1024, 256, padding="center"),
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    return model


def reconstruct(args):
    if not args.weights.is_file():
        raise ValueError(
            "Download charactr/vocos-mel-24khz pytorch_model.bin and set --weights"
        )
    import numpy as np
    import soundfile as sf

    try:
        x, sr = sf.read(args.source, dtype="float32", always_2d=True)
    except RuntimeError as exc:
        raise ValueError("Choose decodable WAV, OGG or FLAC audio") from exc
    y = x.mean(1)
    if len(y) < sr * 0.05 or not np.isfinite(y).all() or abs(y).max() < 1e-5:
        raise ValueError("Use non-silent audio of at least 50 ms")
    import json
    import time

    start = time.perf_counter()
    import torch
    import torchaudio

    if (
        args.output.suffix.lower() != ".wav"
        or args.source.resolve() == args.output.resolve()
    ):
        raise ValueError("Choose a separate WAV output")
    model = load_vocos(args.weights)
    with torch.inference_mode():
        audio = torchaudio.functional.resample(torch.from_numpy(y)[None], sr, 24000)
        mel = model.feature_extractor(audio)
        result = model.decode(mel)[0].numpy()
    if (
        not np.isfinite(result).all()
        or np.std(result) < 1e-5
        or abs(len(result) - audio.shape[-1]) > 256
    ):
        raise ValueError("Invalid reconstruction: check input signal and duration")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    sf.write(args.output, result, 24000, subtype="FLOAT")
    log = dict(
        model="charactr/vocos-mel-24khz",
        sample_rate=24000,
        f_min=0,
        f_max=12000,
        n_fft=1024,
        hop_length=256,
        n_mels=100,
        normalization="ln(max(HTK Mel magnitude, 1e-7))",
        device="cpu",
        elapsed_seconds=time.perf_counter() - start,
        cpu_seconds=time.process_time(),
        input_seconds=len(y) / sr,
        output_seconds=len(result) / 24000,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(log, indent=2), encoding="utf8"
    )
