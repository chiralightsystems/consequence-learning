"""Verify the local tensor files without deserializing them."""
import argparse
import hashlib
from pathlib import Path

from .config import load_json_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("weights"))
    root = parser.parse_args().directory
    manifest = load_json_object(root / "manifest.json")
    failed = False
    for name, row in manifest.items():
        if Path(name).name != name or not name.endswith(".pt"):
            raise ValueError(f"Invalid filename {name}")
        path = root / name
        if not path.is_file():
            status = "missing"
        elif path.stat().st_size != row["bytes"]:
            status = "size mismatch"
        else:
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            status = "ok" if digest == row["sha256"] else "SHA-256 mismatch"
        print(f"{name}  {status}")
        failed |= status != "ok"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
