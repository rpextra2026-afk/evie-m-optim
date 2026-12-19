import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile


def encode(row):
    return json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(row):
    return hashlib.sha256(encode(row).encode()).hexdigest()


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        write(temp)
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def json_file(path, row):
    atomic(path, lambda temp: temp.write_text(encode(row) + "\n"))


def rows(path):
    path = Path(path)
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return []


def append(path, row):
    with Path(path).open("a") as out:
        out.write(encode(row) + "\n")


def zip_directory(root, destination):
    def write(temp):
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    out.write(path, path.relative_to(root))
    atomic(destination, write)
    atomic(str(destination) + ".sha256", lambda p: p.write_text(digest(destination) + "\n"))


def restore_zip(archive, destination):
    check = Path(str(archive) + ".sha256")
    if not check.exists() or digest(archive) != check.read_text().strip():
        raise ValueError(f"Archive checksum mismatch or missing sidecar: {archive}")
    root = Path(destination).resolve()
    with zipfile.ZipFile(archive) as file:
        for name in file.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError("Unsafe archive path")
        file.extractall(root)
