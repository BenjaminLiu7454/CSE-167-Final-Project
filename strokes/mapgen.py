import argparse
import glob
import math
import os
import random

import numpy as np
from PIL import Image


# --------------------------------------------------------------------------
# Loading strokes
# --------------------------------------------------------------------------
def split_sheet(alpha, min_gap=3, thresh=8):
    rows = (alpha > thresh).any(axis=1)
    bands, start, gap = [], None, 0
    for y, filled in enumerate(rows):
        if filled:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                bands.append((start, y - gap + 1))
                start, gap = None, 0
    if start is not None:
        bands.append((start, len(rows)))
    return bands


def load_strokes(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.png")))
        else:
            files.append(p)

    strokes = []
    for f in files:
        im = Image.open(f).convert("RGBA")
        a = np.asarray(im, dtype=np.float32)
        alpha = a[..., 3]
        # If there's no real transparency, use darkness as alpha instead.
        if alpha.min() > 250:
            alpha = 255.0 - a[..., :3].mean(axis=2)
        else:
            # Combine alpha with ink darkness (handles white-ish pixels).
            ink = 1.0 - a[..., :3].mean(axis=2) / 255.0
            alpha = alpha * np.clip(ink * 1.5, 0, 1)

        for y0, y1 in split_sheet(alpha):
            band = alpha[y0:y1]
            cols = np.where((band > 8).any(axis=0))[0]
            if len(cols) < 4:
                continue
            band = band[:, cols[0]:cols[-1] + 1]
            strokes.append(band / 255.0)

    if not strokes:
        raise SystemExit("No strokes found in input.")
    return strokes


# Stroke transform + compositing
def make_stroke(src, size, rng, length_range, thickness, max_rot, angle):
    h, w = src.shape
    target_w = max(4, int(size * rng.uniform(*length_range)))
    target_h = max(1, int(round(target_w * h / w * thickness)))
    im = Image.fromarray((src * 255).astype(np.uint8), "L")
    im = im.resize((target_w, target_h), Image.LANCZOS)

    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)

    rot = angle + rng.uniform(-max_rot, max_rot)
    im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    return np.asarray(im, dtype=np.float32) / 255.0


def stamp(canvas, stroke, cx, cy, opacity):
    S = canvas.shape[0]
    sh, sw = stroke.shape
    x0, y0 = int(cx - sw / 2), int(cy - sh / 2)
    ys = (np.arange(sh) + y0) % S
    xs = (np.arange(sw) + x0) % S
    region = canvas[np.ix_(ys, xs)]
    canvas[np.ix_(ys, xs)] = 1.0 - (1.0 - region) * (1.0 - stroke * opacity)


def pick_spaced(existing, size, rng, candidates, jitter):
    if not existing:
        return rng.uniform(0, size)
    best, best_d = None, -1
    arr = np.array(existing)
    for _ in range(candidates):
        c = rng.uniform(0, size)
        d = np.abs(arr - c)
        d = np.minimum(d, size - d).min()
        if d > best_d:
            best, best_d = c, d
    return (best + rng.uniform(-jitter, jitter) * best_d) % size


# --------------------------------------------------------------------------
# TAM generation
# --------------------------------------------------------------------------
def generate_tam(strokes, size=256, tones=6, darkest=0.85, cross_from=3,
                 max_rot=4.0, length_range=(0.35, 0.8), thickness=1.0,
                 opacity=0.9, spacing_jitter=0.35, candidates=6, seed=None):
    rng = random.Random(seed)
    canvas = np.zeros((size, size), dtype=np.float32)  # 0 = white, 1 = black

    # Target mean darkness per tone (lightest -> darkest).
    # Eased curve so the lightest tones stay airy.
    targets = darkest * np.linspace(1.0 / tones, 1.0, tones) ** 1.4

    rows = {0.0: [], 90.0: []}   # used positions per direction
    results = []
    for t, target in enumerate(targets):
        directions = [0.0] if t < cross_from else [0.0, 90.0]
        guard = 0
        while canvas.mean() < target and guard < 5000:
            guard += 1
            angle = rng.choice(directions)
            src = rng.choice(strokes)
            s = make_stroke(src, size, rng, length_range, thickness,
                            max_rot, angle)
            # Spacing: perpendicular coordinate is chosen to be well spaced.
            perp = pick_spaced(rows[angle], size, rng, candidates,
                               spacing_jitter)
            rows[angle].append(perp)
            along = rng.uniform(0, size)
            cx, cy = (along, perp) if angle == 0.0 else (perp, along)
            stamp(canvas, s, cx, cy, opacity * rng.uniform(0.8, 1.0))
        results.append(canvas.copy())
        print(f"tone {t}: target {target:.2f}  actual {canvas.mean():.2f}")
    return results


def save(results, out_dir, size):
    os.makedirs(out_dir, exist_ok=True)
    tiles = []
    for i, d in enumerate(results):
        gray = Image.fromarray(((1.0 - d) * 255).astype(np.uint8), "L")
        gray.save(os.path.join(out_dir, f"tone_{i}.png"))
        # transparent version: black ink with alpha = darkness
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        rgba[..., 3] = (d * 255).astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(
            os.path.join(out_dir, f"tone_{i}_alpha.png"))
        tiles.append(gray)

    pad = 8
    strip = Image.new("L", (len(tiles) * (size + pad) + pad, size + 2 * pad),
                      200)
    for i, tile in enumerate(tiles):
        strip.paste(tile, (pad + i * (size + pad), pad))
    strip.save(os.path.join(out_dir, "tam_preview.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="stroke PNGs, folders, or sheets")
    ap.add_argument("-o", "--out", default="tam_out")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--tones", type=int, default=6)
    ap.add_argument("--darkest", type=float, default=0.85,
                    help="mean darkness of the darkest tone (0-1)")
    ap.add_argument("--cross-from", type=int, default=3,
                    help="tone index where cross-hatching starts")
    ap.add_argument("--max-rot", type=float, default=4.0,
                    help="max random rotation in degrees")
    ap.add_argument("--min-len", type=float, default=0.35,
                    help="min stroke length as fraction of tile")
    ap.add_argument("--max-len", type=float, default=0.8)
    ap.add_argument("--thickness", type=float, default=1.0,
                    help="thickness multiplier for strokes")
    ap.add_argument("--opacity", type=float, default=0.9)
    ap.add_argument("--spacing-jitter", type=float, default=0.35,
                    help="0 = very even spacing, 1 = loose")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    strokes = load_strokes(args.inputs)
    print(f"loaded {len(strokes)} strokes")
    results = generate_tam(
        strokes, size=args.size, tones=args.tones, darkest=args.darkest,
        cross_from=args.cross_from, max_rot=args.max_rot,
        length_range=(args.min_len, args.max_len), thickness=args.thickness,
        opacity=args.opacity, spacing_jitter=args.spacing_jitter,
        seed=args.seed)
    save(results, args.out, args.size)
    print(f"saved to {args.out}/")


if __name__ == "__main__":
    main()