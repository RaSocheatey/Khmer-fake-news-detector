import numpy as np
from PIL import Image, ImageDraw

from khmer_fakenews.vision import ImageIndex, ela, fingerprint


def make_image(seed: int, size=(320, 220)) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 255, (size[1] // 20, size[0] // 20, 3), dtype=np.uint8)
                          ).resize(size, Image.BICUBIC)
    d = ImageDraw.Draw(img)
    for _ in range(6):
        x, y = rng.integers(0, size[0] - 60), rng.integers(0, size[1] - 60)
        d.ellipse([x, y, x + 50, y + 40], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return img


def test_resized_copy_matches(tmp_path):
    original = make_image(1)
    original.save(tmp_path / "known.jpg", quality=85)
    index = ImageIndex.from_folder(tmp_path)
    repost = original.resize((240, 165)).convert("L").convert("RGB")
    hits = index.search(repost, max_distance=10)
    assert hits and hits[0][0] == "known.jpg"


def test_different_image_does_not_match(tmp_path):
    make_image(1).save(tmp_path / "known.jpg")
    assert ImageIndex.from_folder(tmp_path).search(make_image(99), max_distance=10) == []


def test_fingerprint_is_64_bits():
    assert len(fingerprint(make_image(3)).hash.flatten()) == 64


def test_ela_returns_heatmap_same_size():
    img = make_image(5)
    heat, score = ela(img)
    assert heat.size == img.size and score > 0


def test_missing_folder_gives_empty_index(tmp_path):
    assert len(ImageIndex.from_folder(tmp_path / "nope")) == 0
