"""
embedding.py — ImWaterLLM Encoder (64x64x3 RGB)
Reads 6 RGB images (64x64x3) from the current directory and embeds each into
LLMcover.txt (98,304 visible characters) at 1 bpc using Unicode Zero-Width Space (U+200B).
Produces LLMstego.txt (for the first image) and LLMstego_<image_stem>.txt for all 6 images.
"""

import os
import glob
import numpy as np
from PIL import Image

ZWS = "\u200B"
IMG_H, IMG_W, IMG_C = 64, 64, 3
PAYLOAD_BITS = IMG_H * IMG_W * IMG_C * 8  # 98,304 bits
COVER_FILE = "LLMcover.txt"
DEFAULT_STEGO_FILE = "LLMstego.txt"
SUPPORTED_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def load_rgb_image(image_path: str, size=(IMG_W, IMG_H)) -> np.ndarray:
    """Load an image as uint8 RGB and verify (or resize to) 64x64x3."""
    img = Image.open(image_path).convert("RGB")
    if img.size != size:
        img = img.resize(size, Image.Resampling.NEAREST)
    return np.array(img, dtype=np.uint8)


def image_to_bits(img: np.ndarray) -> np.ndarray:
    """Flatten an HxWxC uint8 RGB image in row-major order into a 1D bit array (MSB first)."""
    if img.dtype != np.uint8:
        raise ValueError("Image array must have dtype uint8.")
    return np.unpackbits(img.flatten())


def read_cover_text(cover_path: str = COVER_FILE, required_len: int = PAYLOAD_BITS) -> str:
    """Read LLMcover.txt, strip any pre-existing U+200B characters, and verify length >= 98,304."""
    if not os.path.exists(cover_path):
        raise FileNotFoundError(
            f"Cover text file '{cover_path}' not found in current directory: {os.getcwd()}"
        )
    with open(cover_path, "r", encoding="utf-8") as f:
        text = f.read()

    clean_text = text.replace(ZWS, "")
    if len(clean_text) < required_len:
        raise ValueError(
            f"Cover text in '{cover_path}' has {len(clean_text):,} visible characters, "
            f"but at least {required_len:,} characters are required for 64x64x3 at 1 bpc."
        )
    return clean_text[:required_len]


def embed_image_in_text(cover_text: str, img: np.ndarray) -> str:
    """
    Embed a 64x64x3 RGB image into cover_text at 1 bpc using U+200B presence/absence.
      bit = 1 -> visible_char + U+200B
      bit = 0 -> visible_char
    """
    bits = image_to_bits(img)
    n_bits = len(bits)
    clean_text = cover_text.replace(ZWS, "")
    if len(clean_text) < n_bits:
        raise ValueError(f"Cover text too short: {len(clean_text)} < {n_bits}")

    out = []
    for i in range(n_bits):
        if bits[i] == 1:
            out.append(clean_text[i] + ZWS)
        else:
            out.append(clean_text[i])
    if len(clean_text) > n_bits:
        out.append(clean_text[n_bits:])
    return "".join(out)


def find_input_images(directory: str = ".", limit: int = 6) -> list:
    """Find up to 6 input image files in the current directory (excluding extracted_* outputs)."""
    candidates = []
    for pattern in SUPPORTED_EXTS:
        candidates.extend(glob.glob(os.path.join(directory, pattern)))
    candidates = sorted(
        p for p in candidates
        if not os.path.basename(p).lower().startswith("extracted_")
        and not os.path.basename(p).lower().startswith("fig")
    )
    return candidates[:limit]


def main():
    cover_text = read_cover_text(COVER_FILE, PAYLOAD_BITS)
    image_paths = find_input_images(".", limit=6)

    if len(image_paths) < 6:
        print(f"Warning: Found {len(image_paths)} image(s) in current directory (expected 6).")
    if not image_paths:
        raise FileNotFoundError("No input images found in the current directory.")

    base_bytes = len(cover_text.encode("utf-8"))
    print(f"Loaded '{COVER_FILE}': {len(cover_text):,} visible chars ({base_bytes:,} UTF-8 bytes).\n")

    for idx, img_path in enumerate(image_paths, start=1):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        img = load_rgb_image(img_path)
        stego_text = embed_image_in_text(cover_text, img)

        stego_filename = f"LLMstego_{stem}.txt"
        with open(stego_filename, "w", encoding="utf-8") as f:
            f.write(stego_text)

        if idx == 1:
            with open(DEFAULT_STEGO_FILE, "w", encoding="utf-8") as f:
                f.write(stego_text)

        stego_bytes = len(stego_text.encode("utf-8"))
        overhead_bytes = stego_bytes - base_bytes
        overhead_pct = (overhead_bytes / base_bytes) * 100.0
        extra_note = f" (also saved as {DEFAULT_STEGO_FILE})" if idx == 1 else ""
        print(
            f"[{idx}/{len(image_paths)}] {os.path.basename(img_path):18s} -> {stego_filename:24s} "
            f"| Overhead: {overhead_bytes:7,} B ({overhead_pct:5.1f}%){extra_note}"
        )


if __name__ == "__main__":
    main()
