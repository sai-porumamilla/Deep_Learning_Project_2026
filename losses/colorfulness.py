"""B9: colorfulness (Hasler & Suesstrunk 2003), used as both the eval metric (A6) and a loss.

Loss as in DDColor (Kang et al. 2023): 1 - CF/100, so pushing it down makes the output more
colorful. Weight it small: DDColor notes it causes red artifacts when too strong.
"""


def colorfulness(rgb):
    """rgb [B, 3, H, W] in [0, 1] -> CF per image [B], 0-255 scale."""
    r, g, b = (rgb * 255).unbind(1)
    rg, yb = r - g, 0.5 * (r + g) - b
    std = (rg.flatten(1).std(1) ** 2 + yb.flatten(1).std(1) ** 2).sqrt()
    mean = (rg.flatten(1).mean(1) ** 2 + yb.flatten(1).mean(1) ** 2 + 1e-8).sqrt()  # eps: finite grad at gray
    return std + 0.3 * mean


def colorfulness_loss(rgb):
    return (1 - colorfulness(rgb) / 100).mean()
