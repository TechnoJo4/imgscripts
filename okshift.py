from base import *
import numpy as n

def smoothstep(e0, e1, x):
    t = n.clip((x - e0) / (e1 - e0), 0, 1)
    return t*t*(3 - 2*t)

def weight(lch, target, shift, width, sat):
    # a function of colour alone, so smooth gradients stay smooth: anything spatial
    # (flood fills, proximity) puts seams through gradients that cross its boundary

    # chroma relative to lightness separates eyes (~0.3) from skin shading (~0.1),
    # which has similar hue and often similar absolute chroma
    s = lch[1] / n.maximum(lch[0], 0.25)
    # near-greys have no meaningful hue, and rotating a large one reads as a tint
    g = smoothstep(0.5*sat, sat, s) * smoothstep(0.02, 0.05, lch[1])

    # at fixed L and C, h -> h + shift*g*k(h) must be monotone or gradients fold into bands.
    # only hues the shift moves towards can be overrun; there a linear ramp of 1.25|shift*g|
    # keeps the map's slope >= 0.2 while disturbing as few hues beyond the destination as it can
    d = n.angle(n.exp(1j*(lch[2] - 2*n.pi*target)))
    w, rot = 2*n.pi*width, 2*n.pi*abs(shift)*g
    lead = n.clip((w + n.maximum(w, 1.25*rot) - n.abs(d)) / n.maximum(w, 1.25*rot), 0, 1)
    return g * n.where(d*shift > 0, lead, smoothstep(2*w, w, n.abs(d)))

def region(shape, points, size):
    y, x = n.indices(shape)
    out = n.zeros(shape)
    for p in points:
        px, py, r = p if len(p) == 3 else (*p, size / 12)
        out = n.maximum(out, smoothstep(r, 0.5*r, n.hypot(x - px, y - py)))
    return out

def gamutmap(lch):
    # shrink chroma of out-of-gamut colours, keeping lightness and hue
    # lch is 3×N; base's conversions want images, hence the [..., None]
    rgb = lambda lch, c: lrgb_oklab(oklab_oklch(n.array([lch[0], c*lch[1], lch[2]])[..., None]))[..., 0]
    ingamut = lambda x: n.all((x >= -1e-4) & (x <= 1 + 1e-4), axis=0)
    out = rgb(lch, 1)
    bad = ~ingamut(out)
    lch = lch[:, bad]
    lo, hi = n.zeros_like(lch[1]), n.ones_like(lch[1])
    for _ in range(12):
        mid = (lo + hi) / 2
        ok = ingamut(rgb(lch, mid))
        lo, hi = n.where(ok, mid, lo), n.where(ok, hi, mid)
    out[:, bad] = rgb(lch, lo)
    return out

def shift(path, target, shift, width=0.08, sat=0.2, at=(), mask=False):
    img = pngr(path)
    A = img[3]
    rgb = lrgb(img[:3])
    lch = oklch_oklab(oklab_lrgb(rgb))

    size = max(n.shape(A))
    # texture noise near the thresholds would otherwise become hue noise
    r = max(1, size / 700)
    sel = gaussianblur(weight(lch, target, shift, width, sat), 2*round(3*r) + 1, r)
    sel[sel < 1e-3] = 0
    if at:
        sel *= region(n.shape(A), at, size)
    if mask:
        g = 255 * sel
        return pngw(path, n.array([g, g, g, A]))

    lch[2] += 2*n.pi*shift*sel
    out = rgb.copy()
    m = sel > 0
    out[:, m] = gamutmap(lch[:, m])

    pngw(path, n.array([*rgbl(out), A]))

if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('file', type=str)
    parser.add_argument('target', type=float)
    parser.add_argument('shift', type=float)
    parser.add_argument('--width', type=float, default=0.08)
    parser.add_argument('--sat', type=float, default=0.2)
    parser.add_argument('--at', type=lambda s: tuple(map(float, s.split(','))), action='append', default=[])
    parser.add_argument('--mask', action='store_true')
    args = parser.parse_args()

    shift(args.file, args.target, args.shift, args.width, args.sat, args.at, args.mask)
