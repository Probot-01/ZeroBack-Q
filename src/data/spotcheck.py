"""Spot-check sheet: 20 tiles with their annotations, for checking by eye (plan 1.3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def _to_rgb(img: np.ndarray, kind: str) -> np.ndarray:
    if kind == "optical":  # (13, H, W) L1C: B4, B3, B2 = indices 3, 2, 1
        rgb = img[[3, 2, 1]].transpose(1, 2, 0).astype(np.float64)
        lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    else:
        rgb = np.repeat(img[..., None].astype(np.float64), 3, axis=-1)
        lo, hi = np.percentile(rgb, 1), np.percentile(rgb, 99)
    return (np.clip((rgb - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)


def sheet(df: pd.DataFrame, read_image, kind: str, out: Path, n: int = 20, seed: int = 0,
          thumb: int = 256) -> list[str]:
    pick = df.sample(n=min(n, len(df)), random_state=seed)
    cols = 5
    rows = int(np.ceil(len(pick) / cols))
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + 44)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, r in enumerate(pick.to_dict("records")):
        im = Image.fromarray(_to_rgb(read_image(r), kind))
        sx, sy = thumb / im.width, thumb / im.height
        im = im.resize((thumb, thumb))
        x, y = (k % cols) * thumb, (k // cols) * (thumb + 44)
        canvas.paste(im, (x, y))
        if kind == "sar":
            for b in r.get("boxes") or []:
                draw.rectangle([x + b[0] * sx, y + b[1] * sy, x + b[2] * sx, y + b[3] * sy],
                               outline="red")
            txt = (f"{r['tile_id'][-22:]}\ncv={r.get('clutter_cv', np.nan):.3f} "
                   f"{'in' if r.get('inshore') else 'off' if r.get('inshore') is False else '?'}")
        else:
            txt = (f"{r['tile_id'][-22:]}\naot={r.get('aot_mean', np.nan):.3f} "
                   f"sza={r.get('sza', np.nan):.1f} w={r.get('water_fraction', np.nan):.2f} "
                   f"c={r.get('cloud_fraction', np.nan):.2f}")
        draw.multiline_text((x + 2, y + thumb + 2), txt, fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return pick["tile_id"].tolist()
