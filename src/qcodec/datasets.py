"""Dataset contracts, stable image-level splits and pixel-preserving crops."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import stat
import struct
import zipfile
import zlib
import numpy as np
from PIL import Image


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(identifier, seed, namespace="split"):
    message = f"qcodec-data-v1\0{namespace}\0{seed}\0{identifier}".encode("utf-8")
    return hashlib.sha256(message).hexdigest()


def split_training_ids(identifiers, validation_count, seed):
    identifiers = list(identifiers)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate image IDs")
    if not 0 < validation_count < len(identifiers):
        raise ValueError("Invalid validation size")
    ranked = sorted(identifiers, key=lambda x: (stable_rank(x, seed), x))
    validation = set(ranked[:validation_count])
    return {
        identifier: ("validation" if identifier in validation else "train")
        for identifier in sorted(identifiers)
    }


def extract_png_archive(archive, destination, top_directory, expected_filenames):
    """Only extract explicitly expected paths; verify each member CRC, also on reuse."""
    archive, destination = Path(archive), Path(destination)
    if (
        Path(top_directory).is_absolute()
        or len(Path(top_directory).parts) != 1
        or top_directory in {".", ".."}
    ):
        raise ValueError("Invalid dataset directory")
    if any(Path(name).name != name or not name.endswith(".png") for name in expected_filenames):
        raise ValueError("Expected filenames must be flat PNG names")
    expected = {f"{top_directory}/{name}" for name in expected_filenames}
    with zipfile.ZipFile(archive) as source:
        infos = source.infolist()
        png_names = [i.filename for i in infos if i.filename.lower().endswith(".png")]
        if len(png_names) != len(set(png_names)) or set(png_names) != expected:
            raise ValueError("Archive PNG members differ from expected inventory")
        for info in infos:
            if info.filename not in expected:
                continue
            if stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1:
                raise ValueError("Symlink/encrypted dataset member is not supported")
            if info.file_size > 256 * 1024**2:
                raise ValueError("Unexpectedly large PNG member")
            # The exact expected path set excludes traversal and absolute members.
            target = destination / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != info.file_size:
                    raise ValueError(f"Changed raw image: {target}")
                crc = 0
                with target.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        crc = zlib.crc32(chunk, crc)
                if crc != info.CRC:
                    raise ValueError(f"Changed raw image CRC: {target}")
                continue
            partial = target.with_suffix(target.suffix + ".part")
            with source.open(info) as inp, partial.open("wb") as out:
                for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                    out.write(chunk)
            if partial.stat().st_size != info.file_size:
                raise ValueError("Incomplete extracted image")
            partial.replace(target)
    return [destination / name for name in sorted(expected)]


def load_rgb_png(path):
    """No silent 16->8-bit, palette, alpha, color-profile or orientation conversion."""
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(33)
    if len(header) != 33 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Expected a PNG image: {path}")
    if header[24] != 8 or header[25] != 2:
        raise ValueError(
            f"Expected truecolor RGB8 PNG, got bit_depth={header[24]}, color_type={header[25]}: {path}"
        )
    with Image.open(path) as image:
        if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected a single-frame RGB image")
        pixels = np.array(image)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Unexpected pixel tensor")
    return pixels


def pixel_sha256(pixels):
    pixels = np.asarray(pixels)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Expected RGB uint8")
    h, w, _ = pixels.shape
    digest = hashlib.sha256(b"RGB8\0" + struct.pack("<II", w, h))
    digest.update(np.ascontiguousarray(pixels).tobytes())
    return digest.hexdigest()


def inspect_png(path, root, **metadata):
    path, root = Path(path), Path(root)
    with Image.open(path) as image:
        image.verify()
    pixels = load_rgb_png(path)
    h, w, _ = pixels.shape
    # A diagnostic fingerprint only; neither stored pixels nor evaluation inputs change.
    thumb = np.asarray(
        Image.fromarray(pixels).convert("L").resize((17, 16), Image.Resampling.BILINEAR)
    )
    dhash = np.packbits(thumb[:, 1:] > thumb[:, :-1]).tobytes().hex()
    return dict(
        **metadata,
        path=path.relative_to(root).as_posix(),
        format="PNG",
        width=w,
        height=h,
        channels=3,
        bit_depth=8,
        file_bytes=path.stat().st_size,
        raw_bytes=int(pixels.nbytes),
        file_sha256=sha256_file(path),
        pixel_sha256=pixel_sha256(pixels),
        dhash256=dhash,
    )


def validate_partitions(records):
    seen = {}
    groups = {key: defaultdict(list) for key in ["file_sha256", "pixel_sha256"]}
    for row in records:
        if row["id"] in seen:
            raise ValueError(f"Duplicate ID: {row['id']}")
        seen[row["id"]] = row["split"]
        for key in groups:
            groups[key][row[key]].append(row)
    duplicates = {}
    for key, index in groups.items():
        duplicates[key] = [
            [r["id"] for r in values] for values in index.values() if len(values) > 1
        ]
        for values in index.values():
            if len({r["split"] for r in values}) > 1:
                raise ValueError(
                    f"Exact duplicate crosses splits ({key}): {[r['id'] for r in values]}"
                )
    return dict(
        images=len(records),
        unique_ids=len(seen),
        duplicates_within_splits=duplicates,
        cross_split_id_overlap=0,
        cross_split_file_duplicates=0,
        cross_split_pixel_duplicates=0,
    )


def near_duplicate_candidates(records, max_distance=8):
    """Cross-split 256-bit dHash candidates, not a proof of scene independence."""
    rows = [(r, int(r["dhash256"], 16)) for r in records]
    candidates = []
    for index, (a, ha) in enumerate(rows):
        for b, hb in rows[index + 1 :]:
            if a["split"] == b["split"]:
                continue
            distance = (ha ^ hb).bit_count()
            if distance <= max_distance:
                candidates.append(
                    dict(
                        first=a["id"],
                        first_split=a["split"],
                        second=b["id"],
                        second_split=b["split"],
                        distance=distance,
                    )
                )
    return candidates


def crop_window(
    height, width, size, alignment, *, identifier, seed, epoch=0, sample_index=0, center=False
):
    if size <= 0 or alignment <= 0 or size % alignment:
        raise ValueError("Crop size must be a positive multiple of alignment")
    if size > min(height, width):
        raise ValueError("Crop cannot fit without changing pixels")
    if center:
        y = ((height - size) // 2 // alignment) * alignment
        x = ((width - size) // 2 // alignment) * alignment
    else:
        key = f"{identifier}\0{epoch}\0{sample_index}"
        digest = bytes.fromhex(stable_rank(key, seed, "crop"))
        y = (int.from_bytes(digest[:16], "big") % ((height - size) // alignment + 1)) * alignment
        x = (int.from_bytes(digest[16:], "big") % ((width - size) // alignment + 1)) * alignment
    return dict(top=y, left=x, height=size, width=size, alignment=alignment)


def crop_pixels(pixels, window):
    y, x, h, w = (window[k] for k in ["top", "left", "height", "width"])
    if min(y, x) < 0 or min(h, w) < 1 or y + h > pixels.shape[0] or x + w > pixels.shape[1]:
        raise ValueError("Crop is out of bounds")
    return np.array(pixels[y : y + h, x : x + w], copy=True, order="C")


def load_training_crop(
    root, record, *, size=256, alignment=8, seed=20261202, epoch=0, sample_index=0
):
    if record.get("split") != "train":
        raise ValueError("Training loader accepts train records only")
    pixels = load_rgb_png(Path(root) / record["path"])
    if pixels.shape != (record["height"], record["width"], 3):
        raise ValueError("Image shape differs from manifest")
    window = crop_window(
        record["height"],
        record["width"],
        size,
        alignment,
        identifier=record["id"],
        seed=seed,
        epoch=epoch,
        sample_index=sample_index,
    )
    return crop_pixels(pixels, window), window


def load_test_image(root, record):
    if record.get("split") not in {"test_div2k", "test_kodak"}:
        raise ValueError("Test loader accepts test records only")
    pixels = load_rgb_png(Path(root) / record["path"])
    if pixels.shape != (record["height"], record["width"], 3):
        raise ValueError("Image shape differs from manifest")
    return pixels


def load_smoke_sample(root, record):
    if record.get("split") != "smoke":
        raise ValueError("Expected a smoke sample")
    pixels = load_rgb_png(Path(root) / record["source_path"])
    if record["window"] is not None:
        pixels = crop_pixels(pixels, record["window"])
    if pixel_sha256(pixels) != record["pixel_sha256"]:
        raise ValueError("Smoke sample pixels changed")
    return pixels


def read_manifest(path, expected_split=None):
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if expected_split is not None and any(r["split"] != expected_split for r in rows):
        raise ValueError("Manifest contains an unexpected split")
    return rows


def manifest_bytes(records):
    return (
        "".join(
            json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
            for r in records
        )
    ).encode("utf-8")


def write_frozen(path, data):
    path = Path(path)
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Frozen manifest differs: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)
