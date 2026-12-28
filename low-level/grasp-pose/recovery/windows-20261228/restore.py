"""Verify a Windows snapshot downloaded through Git LFS, or restore it."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    archives = json.loads((ROOT / "archives.json").read_text(encoding="utf-8"))
    files = json.loads((ROOT / "windows-snapshot-sha256.json").read_text(encoding="utf-8"))
    remaining = set(files)
    for filename, expected in archives.items():
        archive = ROOT / filename
        if archive.stat().st_size != expected["bytes"] or file_hash(archive) != expected["sha256"]:
            raise SystemExit(f"Archive hash or size mismatch: {filename}. Run git lfs pull first.")
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                name = member.filename
                if name not in remaining:
                    raise SystemExit(f"Unexpected or duplicate file: {name}")
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name:
                    raise SystemExit(f"Invalid archive path: {name}")
                with bundle.open(member) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                expected_file = files[name]
                if member.file_size != expected_file["bytes"] or digest != expected_file["sha256"]:
                    raise SystemExit(f"Source file hash or size mismatch: {name}")
                remaining.remove(name)
        print(f"Verified {filename}", flush=True)
    if remaining:
        raise SystemExit(f"{len(remaining)} file(s) missing from the archives")
    print(f"Verified {len(files):,} original files.")
    if args.extract:
        args.extract.mkdir(parents=True, exist_ok=False)
        for filename in archives:
            with zipfile.ZipFile(ROOT / filename) as bundle:
                for member in bundle.infolist():
                    target = args.extract.joinpath(*PurePosixPath(member.filename).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
        print(f"Restored to {args.extract.resolve()}")


if __name__ == "__main__":
    main()
