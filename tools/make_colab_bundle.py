#!/usr/bin/env python3
"""DeskCheck Colab training bundle packer - zips everything needed for the local training so that Colab can download it.

Why two bundles
--------------
- `code` bundle: tools/ + models/ + splits/ + data.yaml, about 7MB, **repacked whenever the
  code changes**, so it is fast.
- `data` bundle: data/images + data/labels, about 733MB, packed once while the data does not
  change.

In both bundles every absolute path is rewritten to the target path given by --root (in
Colab it is /content/deskcheck). That way, after the unzip on the Colab side the paths in
splits/*.txt and data.yaml work directly, with no need to run `make_splits.py` again
(that would introduce a different random split than the local one and break the
cross-comparison).

Input / Output
-----------
Input : --repo repository root; --data data directory; --out output directory; --root target path inside the bundle
Output : <out>/deskcheck_code.zip and <out>/deskcheck_data.zip, plus a printed sha256

Examples
----
    python3 tools/make_colab_bundle.py --out dist/colab --root /content/deskcheck
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Old path -> new path. The old path is the absolute path of the local repository; at
# packing time it is uniformly replaced by --root.
OLD_DATA = "/mnt/e/College_Projects/CV/data"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rewrite_text(text: str, old_root: str, new_root: str) -> str:
    """Replace the old root path inside the text with the new root path."""
    return text.replace(old_root, new_root)


def build_code_zip(repo: str, out_zip: str, root: str) -> None:
    """Pack tools/ + models/ + splits/ + data.yaml."""
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        # tools/*.py
        tools_dir = os.path.join(repo, "tools")
        for name in sorted(os.listdir(tools_dir)):
            if not name.endswith(".py"):
                continue
            z.write(os.path.join(tools_dir, name), arcname=f"deskcheck/tools/{name}")
        # models/*.pt
        models_dir = os.path.join(repo, "models")
        if os.path.isdir(models_dir):
            for name in sorted(os.listdir(models_dir)):
                if name.endswith(".pt"):
                    z.write(os.path.join(models_dir, name), arcname=f"deskcheck/models/{name}")
        # colab/*.sh - one-click script for the Colab side
        colab_dir = os.path.join(repo, "colab")
        if os.path.isdir(colab_dir):
            for name in sorted(os.listdir(colab_dir)):
                if name.endswith(".sh"):
                    z.write(os.path.join(colab_dir, name), arcname=f"deskcheck/colab/{name}")
        # splits/*.txt + split.csv - path rewriting
        splits_dir = os.path.join(repo, "splits")
        for name in sorted(os.listdir(splits_dir)):
            if not (name.endswith(".txt") or name.endswith(".csv")):
                continue
            src = os.path.join(splits_dir, name)
            if name.endswith(".txt"):
                with open(src, encoding="utf-8") as f:
                    body = rewrite_text(f.read(), OLD_DATA, f"{root}/data")
                z.writestr(f"deskcheck/splits/{name}", body)
            else:
                z.write(src, arcname=f"deskcheck/splits/{name}")
        # data.yaml - path rewriting
        with open(os.path.join(repo, "data.yaml"), encoding="utf-8") as f:
            body = rewrite_text(f.read(), OLD_DATA, f"{root}/data")
        body = body.replace("train: ../splits/train.txt", f"train: {root}/splits/train.txt")
        body = body.replace("val: ../splits/val.txt", f"val: {root}/splits/val.txt")
        body = body.replace("test: ../splits/test.txt", f"test: {root}/splits/test.txt")
        z.writestr("deskcheck/data.yaml", body)
        # readme file
        z.writestr("deskcheck/CODE_README.txt",                   "DeskCheck training code bundle\n"
                   f"target root: {root}\n"
                   "after unzipping into /content, the working directory is /content/deskcheck\n"
                   "run: python3 tools/run_experiment.py --arm baseline --member <your-name>\n")


def build_data_zip(data_dir: str, out_zip: str) -> None:
    """Pack data/images + data/labels. JPEG is already compressed, so ZIP_STORED is the fastest."""
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as z:
        for sub in ("images", "labels"):
            base = os.path.join(data_dir, sub)
            if not os.path.isdir(base):
                continue
            for dirpath, _dirnames, filenames in os.walk(base):
                for fn in sorted(filenames):
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, data_dir)
                    z.write(full, arcname=f"deskcheck/data/{rel}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack the zip files used for the Colab training")
    ap.add_argument("--repo", default=REPO, help="Repository root directory")
    ap.add_argument("--data", default=None, help="Data directory (default: <repo>/data)")
    ap.add_argument("--out", default=os.path.join(REPO, "dist", "colab"),
                    help="Output directory")
    ap.add_argument("--root", default="/content/deskcheck",
                    help="Target root path inside the bundle (in Colab it is /content/deskcheck)")
    ap.add_argument("--only", choices=["code", "data", "both"], default="both",
                    help="Which part to pack")
    args = ap.parse_args()

    data_dir = args.data or os.path.join(args.repo, "data")
    os.makedirs(args.out, exist_ok=True)

    if args.only in ("code", "both"):
        out = os.path.join(args.out, "deskcheck_code.zip")
        build_code_zip(args.repo, out, args.root)
        print(f"code bundle: {out}  {os.path.getsize(out)/1e6:.1f} MB  sha256={sha256(out)[:16]}")

    if args.only in ("data", "both"):
        out = os.path.join(args.out, "deskcheck_data.zip")
        build_data_zip(data_dir, out)
        print(f"data bundle: {out}  {os.path.getsize(out)/1e6:.1f} MB  sha256={sha256(out)[:16]}")

    # small file for Colab to verify the integrity
    with open(os.path.join(args.out, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for name in ("deskcheck_code.zip", "deskcheck_data.zip"):
            p = os.path.join(args.out, name)
            if os.path.exists(p):
                f.write(f"{sha256(p)}  {name}\n")


if __name__ == "__main__":
    main()
