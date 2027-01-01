"""MSVAE waveform decoder: BigVGAN with folded weight norm and polyphase anti-aliasing."""

import math

import torch
import torch.nn.functional as F
from torch import nn

import comfy.ops


def reach(c):
    """Latent frames on each side that can change a sample: the context a window needs to decode as if it were the whole song."""
    activation = 6  # up and down filter, 3 samples each
    samples = 3 + activation
    for rate, kernel in zip(reversed(c["rates"]), reversed(c["kernels"])):
        samples += sum(2 * activation + max(c["res_kernels"]) // 2 * (dilation + 1) for dilation in c["dilations"])
        samples = math.ceil((samples + kernel - 1 - (kernel - rate) // 2) / rate)
    return samples + 3


def polyphase(filter12):
    """The 12-tap half-band filter as (up [2, 1, 7], down [1, 2, 7]) kernels over pairs of samples."""
    f, zero = filter12.flatten(), filter12.new_zeros(1)
    up = torch.stack((torch.cat((2 * f[1::2].flip(0), zero)), torch.cat((zero, 2 * f[0::2].flip(0)))))
    down = torch.stack((torch.cat((zero, f[1::2])), torch.cat((f[0::2], zero))))
    return up[:, None], down[None]


class Activation(nn.Module):
    """2x upsample, SnakeBeta, 2x downsample.

    Upstream runs two padded depthwise convolutions at double rate. Here the two samples of a pair are two channels,
    so both filters are plain 7-tap convolutions at the original rate. Same numbers, edges included.
    """

    def __init__(self, channels, factory):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(channels, 1, 1, **factory))  # exp(alpha), folded
        self.gain = nn.Parameter(torch.empty(channels, 1, 1, **factory))  # 1 / exp(beta), folded

    def forward(self, x, up, down):
        _, c, t = x.shape
        x = F.conv1d(F.pad(x.view(c, 1, t), (3, 3), mode="replicate"), up)
        x = torch.addcmul(x, self.gain, torch.sin(self.alpha * x).square_())
        # Replicate padding at double rate repeats the very first and the very last sample into both channels.
        x = torch.cat((x[:, :1, :1].expand(-1, 2, 3), x, x[:, 1:, -1:].expand(-1, 2, 3)), dim=-1)
        return F.conv1d(x, down).view(1, c, t)


class ResBlock(nn.Module):
    def __init__(self, channels, kernel, dilations, factory, ops):
        super().__init__()
        self.convs1 = nn.ModuleList(ops.Conv1d(channels, channels, kernel, dilation=d, padding=(kernel - 1) * d // 2, **factory) for d in dilations)
        self.convs2 = nn.ModuleList(ops.Conv1d(channels, channels, kernel, padding=kernel // 2, **factory) for _ in dilations)
        self.acts = nn.ModuleList(Activation(channels, factory) for _ in range(2 * len(dilations)))

    def forward(self, x, up, down):
        for i, (conv1, conv2) in enumerate(zip(self.convs1, self.convs2)):
            h = conv1(self.acts[2 * i](x, up, down))
            x = conv2(self.acts[2 * i + 1](h, up, down)).add_(x)
        return x


class Decoder(nn.Module):
    """[1, 64, T] latents at 25 Hz to [1, 2, 1920 T] samples at 48 kHz.

    Runs in FP32. 127 anti-aliasing filters in series turn a rounded filter into a level error: 28 dB below the signal
    in BF16, 40 dB in FP16, against 67 dB for this one with its convolutions stored in FP16.
    """

    def __init__(self, config, device=None, dtype=None, operations=comfy.ops.disable_weight_init):
        super().__init__()
        c, ops, factory = config, operations, {"device": device, "dtype": dtype}
        width = c["channels"]
        self.hop, self.context = math.prod(c["rates"]), reach(c)
        self.conv_in = ops.Conv1d(c["latent"], width, 7, padding=3, **factory)
        self.ups, self.blocks = nn.ModuleList(), nn.ModuleList()
        for i, (rate, kernel) in enumerate(zip(c["rates"], c["kernels"])):
            self.ups.append(ops.ConvTranspose1d(width >> i, width >> i + 1, kernel, rate, padding=(kernel - rate) // 2, **factory))
            self.blocks.append(nn.ModuleList(ResBlock(width >> i + 1, k, c["dilations"], factory, ops) for k in c["res_kernels"]))
        last = width >> len(c["rates"])
        self.act_out = Activation(last, factory)
        self.conv_out = ops.Conv1d(last, 2, 7, padding=3, bias=False, **factory)
        self.filter = nn.Parameter(torch.empty(12, device=device, dtype=torch.float32))

    def forward(self, z):
        up, down = polyphase(self.filter)
        x = self.conv_in(z)
        for upsample, blocks in zip(self.ups, self.blocks):
            x = upsample(x)
            total = blocks[0](x, up, down)
            for block in blocks[1:]:
                total = total.add_(block(x, up, down))
            x = total.div_(len(blocks))
        return self.conv_out(self.act_out(x, up, down)).clamp_(-1, 1)

    def decode(self, latent, core=650, progress=None):
        """One song [T, 64] to FP32 stereo [2, samples] in RAM. Windows overlap by `context` frames, which are cut away again."""
        z = latent.T[None]
        frames, out = z.shape[-1], torch.empty(2, z.shape[-1] * self.hop)
        for start in range(0, frames, core):
            stop = min(start + core, frames)
            left = max(0, start - self.context)
            audio = self(z[..., left:stop + self.context])[0, :, (start - left) * self.hop:(stop - left) * self.hop]
            out[:, start * self.hop:stop * self.hop] = audio.float().cpu()
            if progress is not None:
                progress(stop - start)
        return out
