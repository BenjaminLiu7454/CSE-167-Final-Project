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
    rows = (alpha > thresh).any(axis=1)                                         # Split an alpha mask into horizontal bands separated by empty rows.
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
    files = []                                                                  # Return a list of float32 alpha masks (0..1), cropped tight.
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
        if alpha.min() > 250:                                                   # If there's no real transparency, use darkness as alpha instead.
            alpha = 255.0 - a[..., :3].mean(axis=2)                             
        else:
            ink = 1.0 - a[..., :3].mean(axis=2) / 255.0
            alpha = alpha * np.clip(ink * 1.5, 0, 1)                            # Combine alpha with ink darkness (handles white-ish pixels).
 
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
 
 
# --------------------------------------------------------------------------
# Stroke transform + compositing
# --------------------------------------------------------------------------
def sample_stroke(strokes, rng, length_range, thickness, max_rot, angle, base_size): # Pick all random parameters of a stroke once, so the SAME stroke can be drawn at every mip level.
    src = rng.choice(strokes)
    h, w = src.shape
    length = rng.uniform(*length_range)                                         # fraction of tile width
    thick_px = max(1.0, length * base_size * h / w * thickness)                 # Thickness is fixed in PIXELS (measured at the base size). 
    return dict(src=src, length=length, thick_px=thick_px,                      # Key idea of real TAM mips: strokes don't get thinner on small levels.
            flip_x=rng.random() < 0.5, flip_y=rng.random() < 0.5,
            rot=angle + rng.uniform(-max_rot, max_rot))
 
 
def render_stroke(p, level_size):                                               # Rasterize a sampled stroke for a tile of size level_size.
    target_w = max(3, int(round(p["length"] * level_size)))                     
    target_h = max(1, int(round(p["thick_px"])))
    im = Image.fromarray((p["src"] * 255).astype(np.uint8), "L")
    im = im.resize((target_w, target_h), Image.LANCZOS)
    if p["flip_x"]:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if p["flip_y"]:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    im = im.rotate(p["rot"], resample=Image.BICUBIC, expand=True)
    return np.asarray(im, dtype=np.float32) / 255.0
 
 
def stamp(canvas, stroke, cx, cy, opacity):                                     # Multiply-blend stroke onto canvas (darkness map), wrapping at edges.
    S = canvas.shape[0]
    sh, sw = stroke.shape
    x0, y0 = int(cx - sw / 2), int(cy - sh / 2)
    ys = (np.arange(sh) + y0) % S                                               # Vertical & horizontal wrap around
    xs = (np.arange(sw) + x0) % S
    region = canvas[np.ix_(ys, xs)]
    canvas[np.ix_(ys, xs)] = 1.0 - (1.0 - region) * (1.0 - stroke * opacity)
 
 
def pick_spaced(existing, size, rng, candidates, jitter):                       #Pick a position that is far from existing ones (circular), with jitter.
                                                                                # Best-of-N candidate sampling gives even, but not regular, spacing.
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
# TAM generation (nested in tone AND in resolution)
# --------------------------------------------------------------------------
def generate_tam(strokes, size=256, tones=6, mips=3, darkest=0.85,              # Returns results[tone][mip] -> darkness array of size (size>>mip)^2.
                                                                                #instead of turning into grey mush.
                 cross_from=3, max_rot=1.0, length_range=(0.35, 0.8),           # Like Praun et al. 2001: for each tone, fill the COARSEST mip first.
                 thickness=1.0, opacity=0.9, spacing_jitter=0.35,               # A stroke added at level m is also drawn on every finer level (< m), so
                 candidates=6, seed=None):                                      # a darker tone contains all strokes of lighter tones, and
    rng = random.Random(seed)                                                   # a finer mip contains all strokes of coarser mips.
    sizes = [size >> m for m in range(mips)]                                    # Strokes keep their pixel width on every level, so small mips stay crisp
    canvases = [np.zeros((s, s), dtype=np.float32) for s in sizes]  
    targets = darkest * np.linspace(1.0 / tones, 1.0, tones) ** 1.4
 
    rows = {0.0: [], 90.0: []}                                                  # used positions (0..1) per direction
    results = []
    for t, target in enumerate(targets):
        directions = [0.0] if t < cross_from else [0.0, 90.0]
        for m in reversed(range(mips)):                                         # coarsest -> finest
            guard = 0
            while canvases[m].mean() < target and guard < 5000:
                guard += 1
                angle = rng.choice(directions)
                p = sample_stroke(strokes, rng, length_range, thickness,
                                  max_rot, angle, size)
                perp = pick_spaced(rows[angle], 1.0, rng, candidates,
                                   spacing_jitter)
                rows[angle].append(perp)
                along = rng.random()
                fx, fy = (along, perp) if angle == 0.0 else (perp, along)
                op = opacity * rng.uniform(0.8, 1.0)
                for k in range(m + 1):                                          # this level + finer ones
                    s = sizes[k]
                    stamp(canvases[k], render_stroke(p, s), fx * s, fy * s, op)
        results.append([c.copy() for c in canvases])
        print(f"tone {t}: target {target:.2f}  " + "  ".join(
            f"mip{m} {c.mean():.2f}" for m, c in enumerate(canvases)))
    return results
 
 
def to_gray(d):
    return Image.fromarray(((1.0 - d) * 255).astype(np.uint8), "L")
 
 
def save(results, out_dir, size):
    os.makedirs(out_dir, exist_ok=True)
    for t, levels in enumerate(results):
        for m, d in enumerate(levels):
            to_gray(d).save(os.path.join(out_dir, f"tone_{t}_mip{m}.png"))
        # mip 0 also under the old names, for backwards compatibility
        to_gray(levels[0]).save(os.path.join(out_dir, f"tone_{t}.png"))
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
 
    pad, n_t, n_m = 8, len(results), len(results[0])                            # Preview grid: one row per mip, each mip shown at its real pixel size
    grid = Image.new("L", (n_t * (size + pad) + pad,                            # (top) is hard to judge, so upscale with NEAREST to the base size.
                           n_m * (size + pad) + pad), 200)
    for t, levels in enumerate(results):
        for m, d in enumerate(levels):
            tile = to_gray(d).resize((size, size), Image.NEAREST)
            grid.paste(tile, (pad + t * (size + pad), pad + m * (size + pad)))
    grid.save(os.path.join(out_dir, "tam_preview.png"))
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="strong pngs")
    ap.add_argument("-o", "--out", default="tam_out")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--tones", type=int, default=6)
    ap.add_argument("--mips", type=int, default=3,
                    help="num of mip levels (256, 128, 64, ...)")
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
        strokes, size=args.size, tones=args.tones, mips=args.mips,
        darkest=args.darkest,
        cross_from=args.cross_from, max_rot=args.max_rot,
        length_range=(args.min_len, args.max_len), thickness=args.thickness,
        opacity=args.opacity, spacing_jitter=args.spacing_jitter,
        seed=args.seed)
    save(results, args.out, args.size)
    print(f"saved to {args.out}/")
 
 
if __name__ == "__main__":
    main()
 
