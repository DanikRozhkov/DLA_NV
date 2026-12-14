from torch import nn


class HiFiGAN(nn.Module):

    def __init__(self, generator, discriminators, hop_length=None):
        super().__init__()

        if hop_length is not None:
            assert generator.total_upsample == hop_length, (
                f"generator's total upsample factor ({generator.total_upsample}) "
                f"does not match mel_spectrogram.hop_length ({hop_length}); "
            )

        self.generator = generator
        self.discriminators = discriminators

    def forward(self, mel, **batch):
        return {"audio_fake": self.generator(mel[:, :, :-1])}
