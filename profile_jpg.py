import numpy as np
import time
from PIL import Image
from jpg import JPG, ycbcr_to_rgb, rgb_to_ycbcr


def measure_time(func, *args, runs=10):
    """Точное измерение времени выполнения."""
    # warm-up
    for _ in range(3):
        func(*args)

    t0 = time.perf_counter()
    for _ in range(runs):
        func(*args)
    t1 = time.perf_counter()
    return (t1 - t0) / runs


def profile_block_operations(jpg: JPG):
    """Профилирование операций на одном N×N блоке."""
    N = jpg.block_size
    block = np.random.randint(0, 255, (N, N)).astype(np.float32)
    Q = jpg.quant_table.astype(np.float32)

    # --- shift ---
    t_shift = measure_time(lambda b: b - 128.0, block)

    # --- transform ---
    t_transform = measure_time(jpg.transform, block)

    # --- quantization ---
    t_quant = measure_time(lambda b, Q: np.round(b / Q), jpg.transform(block), Q)

    # --- zigzag ---
    t_zigzag = measure_time(jpg.zigzag_scan, np.round(jpg.transform(block) / Q).astype(np.int16))

    # --- RLE ---
    zig = jpg.zigzag_scan(np.round(jpg.transform(block) / Q).astype(np.int16))
    t_rle = measure_time(jpg.rle_encode, zig)

    total = t_shift + t_transform + t_quant + t_zigzag + t_rle

    print("\n========== ПРОФИЛИРОВАНИЕ ОДНОГО БЛОКА ==========")
    print(f"Размер блока: {N}×{N}")
    print(f"Shift:        {t_shift*1e6:.2f} μs")
    print(f"Hadamard:     {t_transform*1e6:.2f} μs")
    print(f"Quant:        {t_quant*1e6:.2f} μs")
    print(f"ZigZag:       {t_zigzag*1e6:.2f} μs")
    print(f"RLE:          {t_rle*1e6:.2f} μs")
    print("-----------------------------------")
    print(f"TOTAL:        {total*1e6:.2f} μs")
    print(f"Процент времени на матрицу: {100 * t_transform / total:.2f}%")

    return {
        "shift": t_shift,
        "transform": t_transform,
        "quant": t_quant,
        "zigzag": t_zigzag,
        "rle": t_rle,
        "total": total,
    }


def profile_full_image(jpg: JPG, image_path):
    """Профилирование полного кодирования изображения."""
    img = np.array(Image.open(image_path).convert("RGB"))

    Y, Cb, Cr = rgb_to_ycbcr(img)

    Q = jpg.quant_table * (100.0 / jpg.quality)

    # Measure each channel separately
    tY = measure_time(jpg.process_channel, Y, Q)
    tCb = measure_time(jpg.process_channel, Cb, Q)
    tCr = measure_time(jpg.process_channel, Cr, Q)

    total = tY + tCb + tCr

    print("\n========== ПРОФИЛИРОВАНИЕ ПОЛНОГО ИЗОБРАЖЕНИЯ ==========")
    print(f"Y  channel: {tY:.4f} s")
    print(f"Cb channel: {tCb:.4f} s")
    print(f"Cr channel: {tCr:.4f} s")
    print(f"TOTAL:      {total:.4f} s")

    return total


if __name__ == "__main__":
    jpg = JPG(block_size=8)

    # профилируем один блок
    profile_block_operations(jpg)

