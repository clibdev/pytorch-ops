import torch
from torch import nn


# https://docs.pytorch.org/docs/stable/generated/torch.nn.PixelUnshuffle.html
def pixel_unshuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    b, c, hh, hw = x.size()
    out_channel = int(c * (scale ** 2))
    h = hh // scale
    w = hw // scale

    out = torch.zeros((b, out_channel, h, w), dtype=x.dtype, device=x.device)

    for batch in range(b):
        for channel in range(c):
            for i in range(scale):
                for j in range(scale):
                    out_channel_index = channel * (scale ** 2) + i * scale + j
                    for y in range(h):
                        for x_ in range(w):
                            out[batch, out_channel_index, y, x_] = x[batch, channel, y * scale + i, x_ * scale + j]

    return out


if __name__ == '__main__':
    x = torch.randn(1, 1, 12, 12)

    output_ref = nn.PixelUnshuffle(3)(x)
    print(output_ref.shape)

    output_test = pixel_unshuffle(x, 3)
    print(output_test.shape)

    print(output_ref == output_test)
