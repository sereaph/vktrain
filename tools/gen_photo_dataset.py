#!/usr/bin/env python3
"""Generate a synthetic phone-photo dataset (JPEG + GPS EXIF + manifest.csv).

Nine 3x3 neighborhoods get distinct color palettes, so a tiny model can learn to
predict the grid cell from image statistics. ImageMagick and exiftool are only
needed for dataset generation, not by the app at runtime.
"""
import colorsys
import os
import random
import subprocess
import sys

BASE = (31.2304, 121.4737)
STEP = 0.02
JITTER = 0.0018


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "sample_data"
    os.makedirs(out, exist_ok=True)
    rng = random.Random(2024)
    lines = ["file,lat,lon"]
    n_cells = 9
    per_cell = 14
    for cell in range(n_cells):
        cy, cx = divmod(cell, 3)
        dlat = (cy - 1) * STEP
        dlon = (cx - 1) * STEP
        hue = (cell * 0.11) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.62, 0.82)
        base = (int(r * 255), int(g * 255), int(b * 255))
        for i in range(per_cell):
            lat = BASE[0] + dlat + rng.uniform(-JITTER, JITTER)
            lon = BASE[1] + dlon + rng.uniform(-JITTER, JITTER)
            path = os.path.join(out, f"cell{cell}_{i:02d}.jpg")
            jitter = lambda: rng.randint(-18, 18)
            col = "rgb({},{},{})".format(*[max(0, min(255, v + jitter())) for v in base])
            shade = "rgb({},{},{})".format(*[max(0, min(255, v // 2 + 40)) for v in base])
            subprocess.run(
                ["convert", "-size", "96x72", f"xc:{col}",
                 "-fill", shade,
                 "-draw", f"circle {rng.randint(20,76)},{rng.randint(18,54)} "
                          f"{rng.randint(80,110)},{rng.randint(58,84)}",
                 "-quality", "82", path],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(
                ["exiftool", "-overwrite_original", "-q",
                 f"-GPSLatitude={lat:.6f}", "-GPSLatitudeRef=N",
                 f"-GPSLongitude={lon:.6f}", "-GPSLongitudeRef=E",
                 "-DateTimeOriginal=2024:05:01 12:00:00", path],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            lines.append(f"{os.path.basename(path)},{lat:.6f},{lon:.6f}")
    with open(os.path.join(out, "manifest.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 1} images to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
