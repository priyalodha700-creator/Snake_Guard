"""assets/bg.jpg banata hai: 3D jaisa shaded saanp."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 1920, 1080
yy, xx = np.mgrid[0:H, 0:W]
dist = np.sqrt(((xx - W * 0.68) / W) ** 2 + ((yy - H * 0.5) / H) ** 2)
glow = np.clip(1 - dist * 1.5, 0, 1)
canvas = np.zeros((H, W, 3), dtype=np.float32)
canvas[..., 0] = 4 + 12 * glow
canvas[..., 1] = 14 + 58 * glow
canvas[..., 2] = 10 + 36 * glow

light = np.array([-0.45, -0.55, 0.70])
light = light / np.linalg.norm(light)
DARK = np.array([16, 86, 48], dtype=np.float32)
BRIGHT = np.array([88, 182, 98], dtype=np.float32)


def centre(t):
    x = W * 0.70 + 430 * math.sin(t * 4.4 * math.pi + 0.6) * (0.45 + 0.55 * t)
    y = H * 0.12 + t * H * 0.80 + 55 * math.sin(t * 11)
    return x, y


def radius(t):
    return 12 + 52 * (1 - t) ** 0.5


def sphere(cx, cy, r, t):
    x0, x1 = int(cx - r - 2), int(cx + r + 2)
    y0, y1 = int(cy - r - 2), int(cy + r + 2)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    gx, gy = np.meshgrid(np.arange(sx0, sx1), np.arange(sy0, sy1))
    dx, dy = (gx - cx) / r, (gy - cy) / r
    rr = dx * dx + dy * dy
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    shade = np.clip(dx * light[0] + dy * light[1] + nz * light[2], 0, 1)
    pattern = 0.5 + 0.5 * math.sin(t * 240) * np.cos(dx * 2.2)
    base = DARK * (1 - pattern[..., None]) + BRIGHT * pattern[..., None]
    lit = base * (0.22 + 0.95 * shade[..., None]) + (shade ** 14)[..., None] * 80
    alpha = np.clip((1 - np.sqrt(rr)) * r * 0.7, 0, 1)[..., None]
    region = canvas[sy0:sy1, sx0:sx1]
    canvas[sy0:sy1, sx0:sx1] = region * (1 - alpha) + np.clip(lit, 0, 255) * alpha


STEPS = 1100
for k in range(STEPS):
    t = 1 - k / STEPS
    cx, cy = centre(t)
    sphere(cx, cy, radius(t), t)

hx, hy = centre(0.0)
nx, ny = centre(0.03)
vx, vy = hx - nx, hy - ny
norm = math.hypot(vx, vy) or 1.0
vx, vy = vx / norm, vy / norm
for u in range(1, 9):
    sphere(hx + vx * u * 7, hy + vy * u * 7, 64 - u * 3.2, 0.0)

picture = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
draw = ImageDraw.Draw(picture)
px, py = -vy, vx
for side in (-1, 1):
    ex = hx + vx * 22 + px * 30 * side
    ey = hy + vy * 22 + py * 30 * side
    draw.ellipse((ex - 9, ey - 9, ex + 9, ey + 9), fill=(236, 206, 46))
    draw.ellipse((ex - 3, ey - 8, ex + 3, ey + 8), fill=(8, 8, 8))
sx, sy = hx + vx * 66, hy + vy * 66
tx, ty = sx + vx * 48, sy + vy * 48
draw.line((sx, sy, tx, ty), fill=(205, 28, 40), width=4)
for side in (-1, 1):
    draw.line((tx, ty, tx + vx * 16 + px * 14 * side, ty + vy * 16 + py * 14 * side),
              fill=(205, 28, 40), width=3)

out = Path("assets")
out.mkdir(exist_ok=True)
picture.save(out / "bg.jpg", quality=85)
print("bg.jpg ban gayi")