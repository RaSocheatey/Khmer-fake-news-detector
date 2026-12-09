"""Image forensics: re-used photos and edited regions.

Many fake posts recycle OLD photos with a NEW caption. Two classic
image-processing techniques help a human reviewer:

1. Perceptual hash (pHash): grayscale -> 32x32 -> 2-D DCT -> keep the 8x8
   lowest frequencies -> 64-bit fingerprint (bit = above/below median).
   Resizing, light cropping and re-compression barely change it, so the
   Hamming distance between fingerprints tells if two photos are the same.

2. Error Level Analysis (ELA): re-save the JPEG at a known quality and look
   at the difference. Regions pasted from another image often re-compress
   differently and show up as a bright outline or a darker block.
   ELA is a *hint for a human*, not proof: text and sharp edges also glow.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageChops, ImageOps

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


def _rgb(img: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(img).convert("RGB")


def fingerprint(img: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(_rgb(img))


@dataclass
class ImageIndex:
    names: list[str]
    hashes: list[imagehash.ImageHash]

    @classmethod
    def from_folder(cls, folder: str | Path) -> ImageIndex:
        names, hashes = [], []
        folder = Path(folder)
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in IMAGE_EXT:
                    try:
                        with Image.open(p) as im:
                            hashes.append(fingerprint(im))
                            names.append(p.name)
                    except OSError:
                        continue
        return cls(names, hashes)

    def __len__(self) -> int:
        return len(self.names)

    def search(self, img: Image.Image, max_distance: int = 10) -> list[tuple[str, int]]:
        """Known images within max_distance bits (of 64), closest first."""
        h = fingerprint(img)
        hits = sorted(((n, int(h - k)) for n, k in zip(self.names, self.hashes)),
                      key=lambda x: x[1])
        return [(n, d) for n, d in hits if d <= max_distance]


def ela(img: Image.Image, quality: int = 90, scale: float = 15.0) -> tuple[Image.Image, float]:
    """Return (heatmap, score). Score = 99th-percentile error / mean error;
    larger means more uneven compression (worth a closer look)."""
    rgb = _rgb(img)
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = np.asarray(ImageChops.difference(rgb, Image.open(buf)), dtype=float)
    gray = diff.mean(axis=2)
    score = float(np.percentile(gray, 99) / (gray.mean() + 1e-6))
    heat = Image.fromarray(np.clip(diff * scale, 0, 255).astype("uint8"))
    return heat, round(score, 2)
