import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import remove_weight_norm, weight_norm


def _get_padding(kernel_size, dilation):
    return dilation * (kernel_size - 1) // 2


class ResBlock(nn.Module):

    def __init__(self, channels, kernel_size, dilations, leaky_relu_slope=0.1):
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope

        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        stride=1,
                        dilation=d,
                        padding=_get_padding(kernel_size, d),
                    )
                )
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        stride=1,
                        dilation=1,
                        padding=_get_padding(kernel_size, 1),
                    )
                )
                for _ in dilations
            ]
        )

    def forward(self, x):
        for conv1, conv2 in zip(self.convs1, self.convs2):
            residual = x
            x = F.leaky_relu(x, self.leaky_relu_slope)
            x = conv1(x)
            x = F.leaky_relu(x, self.leaky_relu_slope)
            x = conv2(x)
            x = x + residual
        return x

    def remove_weight_norm(self):
        for conv in self.convs1:
            remove_weight_norm(conv)
        for conv in self.convs2:
            remove_weight_norm(conv)


class MRFBlock(nn.Module):

    def __init__(self, channels, kernel_sizes, dilation_sizes, leaky_relu_slope=0.1):
        super().__init__()
        self.resblocks = nn.ModuleList(
            [
                ResBlock(channels, kernel_size, dilations, leaky_relu_slope)
                for kernel_size, dilations in zip(kernel_sizes, dilation_sizes)
            ]
        )

    def forward(self, x):
        out = self.resblocks[0](x)
        for resblock in self.resblocks[1:]:
            out = out + resblock(x)
        return out / len(self.resblocks)

    def remove_weight_norm(self):
        for resblock in self.resblocks:
            resblock.remove_weight_norm()


class Generator(nn.Module):

    def __init__(
        self,
        n_mels=80,
        upsample_rates=(8, 8, 2, 2),
        upsample_kernel_sizes=(16, 16, 4, 4),
        upsample_initial_channel=512,
        resblock_kernel_sizes=(3, 7, 11),
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        leaky_relu_slope=0.1,
    ):
        super().__init__()
        assert len(upsample_rates) == len(upsample_kernel_sizes)
        self.leaky_relu_slope = leaky_relu_slope
        self.total_upsample = 1
        for rate in upsample_rates:
            self.total_upsample *= rate

        self.conv_pre = weight_norm(
            nn.Conv1d(n_mels, upsample_initial_channel, kernel_size=7, padding=3)
        )

        self.ups = nn.ModuleList()
        self.mrfs = nn.ModuleList()
        channels = upsample_initial_channel
        for rate, kernel_size in zip(upsample_rates, upsample_kernel_sizes):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels,
                        channels // 2,
                        kernel_size,
                        stride=rate,
                        padding=(kernel_size - rate) // 2,
                    )
                )
            )
            channels //= 2
            self.mrfs.append(
                MRFBlock(
                    channels,
                    resblock_kernel_sizes,
                    resblock_dilation_sizes,
                    leaky_relu_slope,
                )
            )

        self.conv_post = weight_norm(nn.Conv1d(channels, 1, kernel_size=7, padding=3))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)

    def forward(self, mel):
        x = self.conv_pre(mel)
        for up, mrf in zip(self.ups, self.mrfs):
            x = F.leaky_relu(x, self.leaky_relu_slope)
            x = up(x)
            x = mrf(x)
        x = F.leaky_relu(x, self.leaky_relu_slope)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self):
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)
        for up in self.ups:
            remove_weight_norm(up)
        for mrf in self.mrfs:
            mrf.remove_weight_norm()
