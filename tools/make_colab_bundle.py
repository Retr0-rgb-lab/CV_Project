#!/usr/bin/env python3
"""DeskCheck Colab 训练包打包器 —— 把本地训练所需的东西打成 zip, 供 Colab 下载。

为什么分两个包
--------------
- `code` 包: tools/ + models/ + splits/ + data.yaml, 约 7MB, **代码一改就重打**, 快。
- `data` 包: data/images + data/labels, 约 733MB, 数据不变时只打一次。

两个包里所有绝对路径都改写成 `--root` 指定的目标路径(Colab 里是 /content/deskcheck)。
这样 Colab 端解压后, splits/*.txt 与 data.yaml 里的路径直接可用, 不需要再跑
`make_splits.py` 重新生成(那会引入与本地不同的随机切分, 破坏横向对比)。

输入 / 输出
-----------
输入 : --repo 仓库根; --data 数据目录; --out 输出目录; --root 包内目标路径
输出 : <out>/deskcheck_code.zip 与 <out>/deskcheck_data.zip, 并打印 sha256

示例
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

# 旧路径 -> 新路径。旧路径是本地仓库的绝对路径, 打包时统一替换成 --root。
OLD_DATA = "/mnt/e/College_Projects/CV/data"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rewrite_text(text: str, old_root: str, new_root: str) -> str:
    """把文本里的旧根路径换成新根路径。"""
    return text.replace(old_root, new_root)


def build_code_zip(repo: str, out_zip: str, root: str) -> None:
    """打包 tools/ + models/ + splits/ + data.yaml。"""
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
        # colab/*.sh —— Colab 端一键脚本
        colab_dir = os.path.join(repo, "colab")
        if os.path.isdir(colab_dir):
            for name in sorted(os.listdir(colab_dir)):
                if name.endswith(".sh"):
                    z.write(os.path.join(colab_dir, name), arcname=f"deskcheck/colab/{name}")
        # splits/*.txt + split.csv —— 路径改写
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
        # data.yaml —— 路径改写
        with open(os.path.join(repo, "data.yaml"), encoding="utf-8") as f:
            body = rewrite_text(f.read(), OLD_DATA, f"{root}/data")
        body = body.replace("train: ../splits/train.txt", f"train: {root}/splits/train.txt")
        body = body.replace("val: ../splits/val.txt", f"val: {root}/splits/val.txt")
        body = body.replace("test: ../splits/test.txt", f"test: {root}/splits/test.txt")
        z.writestr("deskcheck/data.yaml", body)
        # 说明文件
        z.writestr("deskcheck/CODE_README.txt",                   "DeskCheck 训练代码包\n"
                   f"目标根路径: {root}\n"
                   "解压到 /content 后, 工作目录是 /content/deskcheck\n"
                   "运行: python3 tools/run_experiment.py --arm baseline --member <你的名字>\n")


def build_data_zip(data_dir: str, out_zip: str) -> None:
    """打包 data/images + data/labels。JPEG 本身已压缩, 用 ZIP_STORED 最快。"""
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
    ap = argparse.ArgumentParser(description="打包 Colab 训练用的 zip")
    ap.add_argument("--repo", default=REPO, help="仓库根目录")
    ap.add_argument("--data", default=None, help="数据目录(默认 <repo>/data)")
    ap.add_argument("--out", default=os.path.join(REPO, "dist", "colab"),
                    help="输出目录")
    ap.add_argument("--root", default="/content/deskcheck",
                    help="包内目标根路径(Colab 里是 /content/deskcheck)")
    ap.add_argument("--only", choices=["code", "data", "both"], default="both",
                    help="只打哪部分")
    args = ap.parse_args()

    data_dir = args.data or os.path.join(args.repo, "data")
    os.makedirs(args.out, exist_ok=True)

    if args.only in ("code", "both"):
        out = os.path.join(args.out, "deskcheck_code.zip")
        build_code_zip(args.repo, out, args.root)
        print(f"代码包: {out}  {os.path.getsize(out)/1e6:.1f} MB  sha256={sha256(out)[:16]}")

    if args.only in ("data", "both"):
        out = os.path.join(args.out, "deskcheck_data.zip")
        build_data_zip(data_dir, out)
        print(f"数据包: {out}  {os.path.getsize(out)/1e6:.1f} MB  sha256={sha256(out)[:16]}")

    # 供 Colab 校验完整性的小文件
    with open(os.path.join(args.out, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for name in ("deskcheck_code.zip", "deskcheck_data.zip"):
            p = os.path.join(args.out, name)
            if os.path.exists(p):
                f.write(f"{sha256(p)}  {name}\n")


if __name__ == "__main__":
    main()
