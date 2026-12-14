import torch
import torchaudio
from utmos_pytorch import UTMOSScoreTorch
from src.metrics.base_metric import BaseMetric


class UTMOSMetric(BaseMetric):

    TARGET_SR = 16000

    def __init__(self, sample_rate, device="auto", *args, **kwargs):
        super().__init__(*args, **kwargs)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.sample_rate = sample_rate

        self.utmos = UTMOSScoreTorch(device=device)

    @torch.no_grad()
    def __call__(self, audio_fake, **batch):
        wav = audio_fake.to(self.device)
        if self.sample_rate != self.TARGET_SR:
            wav = torchaudio.functional.resample(wav, self.sample_rate, self.TARGET_SR)
        return self.utmos.score(wav).mean().item()
