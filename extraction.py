"""
extraction.py — ImWaterLLM Blind Decoder (64x64x3 RGB)
Reads LLMstego.txt (and optionally all LLMstego_*.txt files in the current directory)
and blindly reconstructs the hidden 64x64x3 RGB image(s) without needing LLMcover.txt.
"""

import os
import glob
import numpy as np
from PIL import Image

ZWS = "\u200B"
IMG_H, IMG_W, IMG_C = 64, 64, 3
DEFAULT_STEGO_FILE = "LLMstego.txt"
DEFAULT_OUT_IMAGE = "extracted_image.png"


def bits_to_image(bits: np.ndarray, shape=(IMG_H, IMG_W, IMG_C)) -> np.ndarray:
    """Pack a 1D bit array into uint8 bytes and reshape into an HxWxC RGB image."""
    expected = int(np.prod(shape)) * 8
    if len(bits) < expected:
        padded = np.zeros(expected, dtype=np.uint8)
        padded[: len(bits)] = bits
        bits = padded
    else:
        bits = bits[:expected]
    return np.packbits(bits).reshape(shape)


def extract_image_from_text(stego_text: str, shape=(IMG_H, IMG_W, IMG_C)) -> np.ndarray:
    """
    Blindly extract an RGB image from stego_text by scanning U+200B presence/absence
    immediately after each visible character.
    """
    expected_bits = int(np.prod(shape)) * 8
    bits = np.zeros(expected_bits, dtype=np.uint8)
    n = len(stego_text)
    p = 0
    bit_idx = 0

    while p < n and bit_idx < expected_bits:
        if stego_text[p] == ZWS:
            p += 1
            continue
        if p + 1 < n and stego_text[p + 1] == ZWS:
            bits[bit_idx] = 1
            p += 2
        else:
            bits[bit_idx] = 0
            p += 1
        bit_idx += 1

    return bits_to_image(bits, shape=shape)


def extract_file(stego_path: str, out_image_path: str, shape=(IMG_H, IMG_W, IMG_C)) -> np.ndarray:
    """Read a stego text file, extract the hidden image, and save it as PNG."""
    if not os.path.exists(stego_path):
        raise FileNotFoundError(f"Stego file '{stego_path}' not found in {os.getcwd()}")
    with open(stego_path, "r", encoding="utf-8") as f:
        stego_text = f.read()

    img = extract_image_from_text(stego_text, shape=shape)
    Image.fromarray(img, mode="RGB").save(out_image_path)
    return img


def main():
    if os.path.exists(DEFAULT_STEGO_FILE):
        extract_file(DEFAULT_STEGO_FILE, DEFAULT_OUT_IMAGE)
        print(f"Extracted '{DEFAULT_STEGO_FILE}' -> '{DEFAULT_OUT_IMAGE}' (64x64x3 RGB)")
    else:
        print(f"Note: '{DEFAULT_STEGO_FILE}' not found.")

    batch_files = sorted(glob.glob("LLMstego_*.txt"))
    for stego_path in batch_files:
        stem = os.path.splitext(os.path.basename(stego_path))[0].replace("LLMstego_", "", 1)
        out_path = f"extracted_{stem}.png"
        extract_file(stego_path, out_path)
        print(f"Extracted '{stego_path}' -> '{out_path}' (64x64x3 RGB)")


if __name__ == "__main__":
    main()
