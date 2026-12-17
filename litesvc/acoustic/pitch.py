"""RMVPE ONNX frontend and local salience decoding."""

import numpy as np

DIGEST = "5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd"


class Pitch:
    def __init__(self, path):
        import onnxruntime as ort
        import torchaudio as ta

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.mel = ta.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=1024,
            hop_length=160,
            f_min=30,
            f_max=8000,
            n_mels=128,
            norm="slaney",
            mel_scale="htk",
            power=1,
        )

    def salience(self, audio):
        mel = self.mel(audio).clamp_min(1e-5).log().numpy()
        n = (len(audio) + 159) // 160
        x = np.pad(mel, ((0, 0), (0, -mel.shape[1] % 32)))
        name = self.session.get_inputs()[0].name
        return self.session.run(None, {name: x[None]})[0][0, :n]

    def __call__(self, audio, time, threshold):
        scores = self.salience(audio)
        return self.decode(scores, time, threshold)

    @staticmethod
    def decode(scores, time, threshold):
        n = len(scores)
        # Weighted average over +/- four 20-cent bins around the peak.
        bins = np.arange(scores.shape[1])
        local = np.where(abs(bins - scores.argmax(1)[:, None]) <= 4, scores, 0)
        cents = 1997.3794084376191 + 20 * (local @ bins) / np.maximum(
            local.sum(1), 1e-9
        )
        nearest = np.minimum(np.rint(time * 100).astype(int), n - 1)
        confidence = scores.max(1)[nearest]
        voiced = confidence > threshold
        f0 = np.where(voiced, 10 * 2 ** (cents[nearest] / 1200), 0)
        return dict(
            f0=f0.astype("float32"),
            voiced=voiced,
            confidence=confidence.astype("float32"),
        )
