#!/usr/bin/env python3
"""Pack a cross-platform `nxb` CLI release ZIP and per-platform checksum list.

Usage:
  python3 -I tools/release-package-nxb.py TAG PLATFORM [--profile dist] [--target-dir target]

Supported platforms: linux-x86_64, windows-x86_64.
Output in dist/:
  nxb-TAG-PLATFORM.zip
  SHA256SUMS.PLATFORM
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PLATFORMS = {
    "linux-x86_64": ("linux", "x86_64", "nxb"),
    "windows-x86_64": ("windows", "x86_64", "nxb.exe"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def add_zip_file(zf: zipfile.ZipFile, src: Path, arcname: str, executable: bool) -> None:
    data = src.read_bytes()
    info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    mode = 0o100755 if executable else 0o100644
    info.external_attr = mode << 16
    zf.writestr(info, data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Release tag, e.g. v0.18.2")
    parser.add_argument("platform", choices=sorted(PLATFORMS), help="Target platform suffix")
    parser.add_argument("--profile", default=os.environ.get("PROFILE", "dist"))
    parser.add_argument(
        "--target-dir",
        default=os.environ.get("TARGET_DIR", os.environ.get("CARGO_TARGET_DIR", "target")),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)

    os_name, arch_name, bin_name = PLATFORMS[args.platform]
    version = args.tag.removeprefix("v")
    name = f"nxb-{args.tag}-{args.platform}"

    target_bin = Path(args.target_dir) / args.profile / bin_name
    if not target_bin.is_file():
        print(f"missing binary: {target_bin}", file=sys.stderr)
        return 1

    dist_dir = repo_root / "dist"
    stage_dir = dist_dir / name
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    staged_bin = stage_dir / bin_name
    shutil.copy2(target_bin, staged_bin)
    shutil.copy2(repo_root / "LICENSE", stage_dir / "LICENSE")
    shutil.copy2(repo_root / "THIRD_PARTY.md", stage_dir / "THIRD_PARTY.md")

    bin_sum = sha256_file(staged_bin)
    manifest = {
        "format": 1,
        "version": version,
        "platform": os_name,
        "arch": arch_name,
        "files": {bin_name: bin_sum},
    }
    manifest_path = stage_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    zip_name = f"{name}.zip"
    zip_path = dist_dir / zip_name
    zip_path.unlink(missing_ok=True)

    pack_order = [
        (bin_name, True),
        ("MANIFEST.json", False),
        ("LICENSE", False),
        ("THIRD_PARTY.md", False),
    ]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, is_exec in pack_order:
            add_zip_file(zf, stage_dir / fname, f"{name}/{fname}", executable=is_exec)

    sums_lines = [
        f"{sha256_file(zip_path)}  {zip_name}",
        f"{bin_sum}  {name}/{bin_name}",
        f"{sha256_file(manifest_path)}  {name}/MANIFEST.json",
    ]
    sums_path = dist_dir / f"SHA256SUMS.{args.platform}"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    # Verify the archive structure, checksums, and binary execution.
    with tempfile.TemporaryDirectory(prefix="nxb-zipcheck-") as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            expected = {f"{name}/{fname}" for fname, _ in pack_order}
            if set(names) != expected or len(names) != len(expected):
                print(f"zip check: unexpected entries {names}", file=sys.stderr)
                return 1
            for info in zf.infolist():
                if stat.S_ISLNK(info.external_attr >> 16):
                    print(f"zip check: symlink not allowed: {info.filename}", file=sys.stderr)
                    return 1
            zf.extractall(tmp_path)

        unpacked_bin = tmp_path / name / bin_name
        if os.name != "nt":
            unpacked_bin.chmod(0o755)
        if sha256_file(unpacked_bin) != bin_sum:
            print("zip check: unpacked binary checksum mismatch", file=sys.stderr)
            return 1
        if sha256_file(tmp_path / name / "MANIFEST.json") != sha256_file(manifest_path):
            print("zip check: unpacked manifest checksum mismatch", file=sys.stderr)
            return 1
        res = subprocess.run([str(unpacked_bin), "version"], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            print(f"zip check: {bin_name} version failed: {res.stderr}", file=sys.stderr)
            return 1

    print(sums_path.read_text(encoding="utf-8"), end="")
    print(f"release files for {args.platform} are in dist/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
