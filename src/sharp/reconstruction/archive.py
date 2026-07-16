"""Safe reader for the streaming-friendly SHARP mobile scan container."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import struct

_MAGIC = b"SHARPSCN"
_VERSION = 1
_HEADER = struct.Struct("<8sII")
_ENTRY = struct.Struct("<IQ")
_MAX_ENTRIES = 4096
_MAX_PATH_BYTES = 1024
_MAX_TOTAL_BYTES = 8 * 1024**3


class ScanArchiveError(ValueError):
    """Raised when a scan archive violates its binary or path contract."""


def _safe_relative_path(raw: str) -> Path:
    path = PurePosixPath(raw)
    if not raw or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ScanArchiveError(f"Unsafe scan entry path: {raw!r}")
    return Path(*path.parts)


def extract_scan_archive(source: Path, destination: Path) -> list[Path]:
    """Extract a ``.sharpscan`` archive with strict traversal and size checks."""
    source = Path(source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total = 0

    with source.open("rb") as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ScanArchiveError("Scan archive header is truncated")
        magic, version, entry_count = _HEADER.unpack(header)
        if magic != _MAGIC:
            raise ScanArchiveError("Scan archive has invalid magic bytes")
        if version != _VERSION:
            raise ScanArchiveError(f"Unsupported scan archive version {version}")
        if entry_count == 0 or entry_count > _MAX_ENTRIES:
            raise ScanArchiveError(f"Invalid scan archive entry count {entry_count}")

        root = destination.resolve()
        for _ in range(entry_count):
            entry_header = stream.read(_ENTRY.size)
            if len(entry_header) != _ENTRY.size:
                raise ScanArchiveError("Scan archive entry header is truncated")
            path_length, byte_count = _ENTRY.unpack(entry_header)
            if path_length == 0 or path_length > _MAX_PATH_BYTES:
                raise ScanArchiveError(f"Invalid scan entry path length {path_length}")
            total += byte_count
            if total > _MAX_TOTAL_BYTES:
                raise ScanArchiveError("Scan archive exceeds the 8 GiB safety limit")
            path_bytes = stream.read(path_length)
            if len(path_bytes) != path_length:
                raise ScanArchiveError("Scan archive entry path is truncated")
            try:
                relative = _safe_relative_path(path_bytes.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise ScanArchiveError("Scan entry path is not UTF-8") from exc
            target = (destination / relative).resolve()
            if target == root or root not in target.parents:
                raise ScanArchiveError(f"Scan entry escapes extraction root: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            remaining = byte_count
            with target.open("xb") as output:
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ScanArchiveError(f"Scan entry is truncated: {relative}")
                    output.write(chunk)
                    remaining -= len(chunk)
            extracted.append(target)

        if stream.read(1):
            raise ScanArchiveError("Scan archive contains trailing bytes")
    return extracted


def write_scan_archive(source_directory: Path, destination: Path) -> Path:
    """Write the deterministic container used by tests and desktop tooling."""
    source_directory = Path(source_directory)
    files = sorted(path for path in source_directory.rglob("*") if path.is_file())
    if not files or len(files) > _MAX_ENTRIES:
        raise ScanArchiveError("A scan archive must contain 1...4096 files")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(_HEADER.pack(_MAGIC, _VERSION, len(files)))
            for path in files:
                relative = path.relative_to(source_directory).as_posix().encode("utf-8")
                size = path.stat().st_size
                stream.write(_ENTRY.pack(len(relative), size))
                stream.write(relative)
                with path.open("rb") as item:
                    while chunk := item.read(1024 * 1024):
                        stream.write(chunk)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


__all__ = ["ScanArchiveError", "extract_scan_archive", "write_scan_archive"]
