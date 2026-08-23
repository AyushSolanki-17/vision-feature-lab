"""Pure-Python image header parsing and corruption/duplicate inspection.

This module inspects local image files without third-party dependencies (Pillow,
OpenCV) by parsing raw header bytes for JPEG, PNG, GIF, BMP, and WebP. It
reports format, dimensions, aspect ratio, file size, MD5 hash, and readability
status, and supports batch directory scanning with duplicate detection via
content hashing.

This is used by :class:`vision_feature_lab.data.reconnaissance.analyzer.DatasetAnalyzer`
when a local image directory is available to validate readability and measure
dimension distributions.

Example:
    >>> from pathlib import Path
    >>> from vision_feature_lab.data.reconnaissance.image_inspector import inspect_image_file
    >>> result = inspect_image_file(Path("image.jpg"))  # doctest: +SKIP
    >>> result.is_readable  # doctest: +SKIP
    True
"""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass
from pathlib import Path

from vision_feature_lab.utils.logging import get_logger

logger = get_logger("data.reconnaissance.image_inspector")


@dataclass
class ImageInspectionResult:
    """Result of inspecting a single image file.

    Attributes:
        path: String path that was inspected.
        is_readable: Whether the file was successfully parsed as a valid image.
        is_corrupt: Whether the file is considered corrupt/unreadable.
        format: Detected image format (e.g. ``"JPEG"``, ``"PNG"``) if readable.
        width: Decoded image width in pixels, if readable.
        height: Decoded image height in pixels, if readable.
        aspect_ratio: ``width / height`` rounded to 4 decimals, if readable.
        file_size_bytes: File size in bytes.
        md5_hash: Hex MD5 hash of file contents, if computed.
        error_message: Human-readable error description, if corrupt.
    """

    path: str
    is_readable: bool
    is_corrupt: bool
    format: str | None = None
    width: int | None = None
    height: int | None = None
    aspect_ratio: float | None = None
    file_size_bytes: int = 0
    md5_hash: str | None = None
    error_message: str | None = None


def parse_image_dimensions(
    path: Path,
) -> tuple[str | None, int | None, int | None]:
    """Parse image format, width, and height directly from file header bytes.

    Supports JPEG, PNG, GIF, BMP, and WebP without third-party dependencies.
    JPEG parsing scans for SOF (Start-of-Frame) markers to extract dimensions.

    Args:
        path: Path to the image file.

    Returns:
        Tuple of ``(format_str, width, height)`` where ``format_str`` is one
        of ``"JPEG"``, ``"PNG"``, ``"GIF"``, ``"BMP"``, ``"WEBP"``. Returns
        ``(None, None, None)`` on failure or unsupported format.

    Example:
        >>> from pathlib import Path
        >>> parse_image_dimensions(Path("photo.png"))  # doctest: +SKIP
        ('PNG', 800, 600)
    """
    try:
        with open(path, "rb") as f:
            header = f.read(32)
            if len(header) < 10:
                return None, None, None

            # 1. PNG
            if header.startswith(b"\x89PNG\r\n\x1a\n"):
                # IHDR starts at byte 12, length 4 bytes, 'IHDR', then 4 bytes width, 4 bytes height
                f.seek(16)
                ihdr_data = f.read(8)
                if len(ihdr_data) == 8:
                    w, h = struct.unpack(">II", ihdr_data)
                    return "PNG", w, h

            # 2. GIF
            if header.startswith(b"GIF87a") or header.startswith(b"GIF89a"):
                f.seek(6)
                dim_data = f.read(4)
                if len(dim_data) == 4:
                    w, h = struct.unpack("<HH", dim_data)
                    return "GIF", w, h

            # 3. BMP
            if header.startswith(b"BM"):
                f.seek(18)
                dim_data = f.read(8)
                if len(dim_data) == 8:
                    w, h = struct.unpack("<II", dim_data)
                    return "BMP", w, abs(h)

            # 4. WebP
            if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
                # Check VP8, VP8L, VP8X
                f.seek(12)
                chunk_header = f.read(18)
                if chunk_header.startswith(b"VP8 "):
                    # Lossy VP8
                    if len(chunk_header) >= 14 and chunk_header[10:13] == b"\x9d\x01\x2a":
                        w, h = struct.unpack("<HH", chunk_header[13:17])
                        return "WEBP", w & 0x3FFF, h & 0x3FFF
                elif chunk_header.startswith(b"VP8L"):
                    # Lossless VP8L
                    if len(chunk_header) >= 9 and chunk_header[8] == 0x2F:
                        b0, b1, b2, b3 = chunk_header[9:13]
                        w = 1 + (((b1 & 0x3F) << 8) | b0)
                        h = 1 + (((b3 & 0xF) << 10) | (b2 << 2) | ((b1 & 0xC0) >> 6))
                        return "WEBP", w, h
                elif chunk_header.startswith(b"VP8X") and len(chunk_header) >= 16:
                    # Extended VP8X: 24-bit width-1, 24-bit height-1 at byte 12
                    w_bytes = chunk_header[12:15] + b"\x00"
                    h_bytes = chunk_header[15:18] + b"\x00"
                    w = 1 + struct.unpack("<I", w_bytes)[0]
                    h = 1 + struct.unpack("<I", h_bytes)[0]
                    return "WEBP", w, h

            # 5. JPEG
            if header.startswith(b"\xff\xd8"):
                f.seek(2)
                while True:
                    marker_bytes = f.read(2)
                    if len(marker_bytes) < 2:
                        break
                    # Skip 0xFF padding
                    while marker_bytes[0] == 0xFF and marker_bytes[1] == 0xFF:
                        next_b = f.read(1)
                        if not next_b:
                            break
                        marker_bytes = b"\xff" + next_b

                    if marker_bytes[0] != 0xFF:
                        break

                    marker = marker_bytes[1]
                    # Markers without length: SOI (D8), EOI (D9), TEM (01), RST0-7 (D0-D7)
                    if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                        continue

                    len_bytes = f.read(2)
                    if len(len_bytes) < 2:
                        break
                    (length,) = struct.unpack(">H", len_bytes)
                    if length < 2:
                        break

                    # SOF markers: SOF0 (C0) to SOF3 (C3), SOF5 (C5) to SOF7 (C7), SOF9 (C9) to SOF11 (CB), SOF13 (CD) to SOF15 (CF)
                    if marker in (
                        0xC0,
                        0xC1,
                        0xC2,
                        0xC3,
                        0xC5,
                        0xC6,
                        0xC7,
                        0xC9,
                        0xCA,
                        0xCB,
                        0xCD,
                        0xCE,
                        0xCF,
                    ):
                        sof_data = f.read(5)
                        if len(sof_data) == 5:
                            _precision, h, w = struct.unpack(">BHH", sof_data)
                            return "JPEG", w, h
                        break
                    else:
                        f.seek(length - 2, os.SEEK_CUR)

    except Exception:
        pass

    return None, None, None


def inspect_image_file(file_path: Path, compute_hash: bool = True) -> ImageInspectionResult:
    """Inspect a single image file for validity, dimensions, and MD5 hash.

    Checks existence, non-zero size, header parseability, and positive
    dimensions. Optionally computes an MD5 checksum for duplicate detection.

    Args:
        file_path: Path to the image file to inspect.
        compute_hash: Whether to compute an MD5 checksum of the file contents.
            Disable for faster batch scans when duplicate detection is not
            needed.

    Returns:
        :class:`ImageInspectionResult` describing readability, format,
        dimensions, and any error.

    Example:
        >>> from pathlib import Path
        >>> res = inspect_image_file(Path("missing.jpg"))  # doctest: +SKIP
        >>> res.is_corrupt  # doctest: +SKIP
        True
    """
    if not file_path.exists():
        return ImageInspectionResult(
            path=str(file_path),
            is_readable=False,
            is_corrupt=True,
            error_message="File does not exist",
        )

    try:
        file_size = file_path.stat().st_size
        if file_size == 0:
            return ImageInspectionResult(
                path=str(file_path),
                is_readable=False,
                is_corrupt=True,
                file_size_bytes=0,
                error_message="Zero-byte file",
            )

        fmt, w, h = parse_image_dimensions(file_path)
        if fmt is None or w is None or h is None or w <= 0 or h <= 0:
            return ImageInspectionResult(
                path=str(file_path),
                is_readable=False,
                is_corrupt=True,
                file_size_bytes=file_size,
                error_message="Failed to parse valid image header or dimensions",
            )

        aspect_ratio = round(w / h, 4) if h > 0 else 1.0

        md5_hash = None
        if compute_hash:
            h_obj = hashlib.md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h_obj.update(chunk)
            md5_hash = h_obj.hexdigest()

        return ImageInspectionResult(
            path=str(file_path),
            is_readable=True,
            is_corrupt=False,
            format=fmt,
            width=w,
            height=h,
            aspect_ratio=aspect_ratio,
            file_size_bytes=file_size,
            md5_hash=md5_hash,
        )

    except Exception as e:
        return ImageInspectionResult(
            path=str(file_path),
            is_readable=False,
            is_corrupt=True,
            error_message=str(e),
        )


def inspect_image_directory(
    image_dir: Path,
    max_images: int | None = None,
) -> dict[str, object]:
    """Scan and profile a directory of images.

    Recursively walks ``image_dir`` for files with image extensions and
    inspects each via :func:`inspect_image_file`. Tracks readable vs corrupt
    counts and duplicate count via MD5 hash equality.

    Args:
        image_dir: Directory containing images (searched recursively).
        max_images: Optional limit on number of images to inspect. Useful
            to bound runtime during reconnaissance.

    Returns:
        Dictionary with keys ``total_inspected`` (int), ``readable_count``
        (int), ``corrupt_count`` (int), ``duplicate_count`` (int), and
        ``results`` (list of :class:`ImageInspectionResult`).

    Example:
        >>> from pathlib import Path
        >>> stats = inspect_image_directory(Path("/data/nabirds/images"), max_images=100)  # doctest: +SKIP
        >>> stats["readable_count"]  # doctest: +SKIP
        98
    """
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
    image_paths: list[Path] = []

    for root, _, files in os.walk(image_dir):
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() in valid_extensions:
                image_paths.append(p)
                if max_images and len(image_paths) >= max_images:
                    break
        if max_images and len(image_paths) >= max_images:
            break

    if not image_paths:
        return {
            "total_inspected": 0,
            "readable_count": 0,
            "corrupt_count": 0,
            "duplicate_count": 0,
            "results": [],
        }

    results: list[ImageInspectionResult] = []
    seen_hashes: set[str] = set()
    duplicate_count = 0
    readable_count = 0
    corrupt_count = 0

    for path in image_paths:
        res = inspect_image_file(path, compute_hash=True)
        results.append(res)
        if res.is_readable and not res.is_corrupt:
            readable_count += 1
            if res.md5_hash:
                if res.md5_hash in seen_hashes:
                    duplicate_count += 1
                else:
                    seen_hashes.add(res.md5_hash)
        else:
            corrupt_count += 1

    return {
        "total_inspected": len(results),
        "readable_count": readable_count,
        "corrupt_count": corrupt_count,
        "duplicate_count": duplicate_count,
        "results": results,
    }
