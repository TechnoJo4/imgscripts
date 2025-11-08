from base import *
import numpy as n

def move(a, xs, ys):
    return n.roll(n.roll(n.ndarray.copy(a), xs, axis=2), ys, axis=1)

def xors(path, x, y, ops):
    img = pngr(path)
    img, A = img[:3], img[3]

    out = n.ndarray.copy(img)
    for i in range(1, ops+1):
        out ^= move(img, i*x, i*y)

    pngw(path, n.array([*out, A]))

if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('file', type=str)
    parser.add_argument('x', type=int)
    parser.add_argument('y', type=int)
    parser.add_argument('n', type=int)
    args = parser.parse_args()

    xors(args.file, args.x, args.y, args.n)
