import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm, weight_norm


class PeriodDiscriminator(nn.Module):

    def __init__(self, period, kernel_size=5, stride=3, leaky_relu_slope=0.1):
        super().__init__()
        self.period = period
        self.leaky_relu_slope = leaky_relu_slope

        channels = [1, 32, 128, 512, 1024, 1024]
        strides = [stride, stride, stride, stride, 1]
        padding = (kernel_size - 1) // 2

        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        channels[i],
                        channels[i + 1],
                        kernel_size=(kernel_size, 1),
                        stride=(strides[i], 1),
                        padding=(padding, 0),
                    )
                )
                for i in range(5)
            ]
        )
        self.conv_post = weight_norm(
            nn.Conv2d(channels[-1], 1, kernel_size=(3, 1), padding=(1, 0))
        )

    def forward(self, audio):
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        b, c, t = audio.shape

        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            audio = F.pad(audio, (0, n_pad), mode="reflect")
            t = t + n_pad
        x = audio.view(b, c, t // self.period, self.period)

        feature_maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), self.leaky_relu_slope)
            feature_maps.append(x)
        x = self.conv_post(x)
        feature_maps.append(x)

        return x.flatten(1), feature_maps


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), leaky_relu_slope=0.1):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(p, leaky_relu_slope=leaky_relu_slope) for p in periods]
        )

    def forward(self, audio):
        scores, feature_maps = [], []
        for d in self.discriminators:
            score, feats = d(audio)
            scores.append(score)
            feature_maps.append(feats)
        return scores, feature_maps


class ScaleDiscriminator(nn.Module):

    def __init__(self, use_spectral_norm=False, leaky_relu_slope=0.1):
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope
        norm = spectral_norm if use_spectral_norm else weight_norm

        channels = [1, 16, 64, 256, 1024, 1024, 1024]
        kernel_sizes = [15, 41, 41, 41, 41, 5]
        strides = [1, 4, 4, 4, 4, 1]
        groups = [1, 4, 16, 64, 256, 1]

        self.convs = nn.ModuleList(
            [
                norm(
                    nn.Conv1d(
                        channels[i],
                        channels[i + 1],
                        kernel_size=kernel_sizes[i],
                        stride=strides[i],
                        groups=groups[i],
                        padding=kernel_sizes[i] // 2,
                    )
                )
                for i in range(6)
            ]
        )
        self.conv_post = norm(nn.Conv1d(channels[-1], 1, kernel_size=3, padding=1))

    def forward(self, audio):
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)

        x = audio
        feature_maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), self.leaky_relu_slope)
            feature_maps.append(x)
        x = self.conv_post(x)
        feature_maps.append(x)

        return x.flatten(1), feature_maps


class MultiScaleDiscriminator(nn.Module):

    def __init__(self, leaky_relu_slope=0.1):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                ScaleDiscriminator(
                    use_spectral_norm=True, leaky_relu_slope=leaky_relu_slope
                ),
                ScaleDiscriminator(
                    use_spectral_norm=False, leaky_relu_slope=leaky_relu_slope
                ),
                ScaleDiscriminator(
                    use_spectral_norm=False, leaky_relu_slope=leaky_relu_slope
                ),
            ]
        )
        self.pool = nn.AvgPool1d(kernel_size=4, stride=2, padding=2)

    def forward(self, audio):
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)

        scores, feature_maps = [], []
        x = audio
        for i, d in enumerate(self.discriminators):
            if i != 0:
                x = self.pool(x)
            score, feats = d(x)
            scores.append(score)
            feature_maps.append(feats)
        return scores, feature_maps


class Discriminators(nn.Module):

    def __init__(self, periods=(2, 3, 5, 7, 11), leaky_relu_slope=0.1):
        super().__init__()
        self.mpd = MultiPeriodDiscriminator(
            periods=periods, leaky_relu_slope=leaky_relu_slope
        )
        self.msd = MultiScaleDiscriminator(leaky_relu_slope=leaky_relu_slope)

    def forward(self, audio):
        mpd_scores, mpd_feats = self.mpd(audio)
        msd_scores, msd_feats = self.msd(audio)
        return mpd_scores + msd_scores, mpd_feats + msd_feats
