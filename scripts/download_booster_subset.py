"""Download only the files we need from Booster's 19 GB labeled archive (booster_gt.zip).

The archive (AMS Acta eprint 6876) supports HTTP range requests, so we read the zip's central
directory remotely and extract just the train/balanced files listed in WANTED for each scene.
The monocular record (eprint 7161) has no ground truth, so the labeled stereo archive's left
camera (camera_00) is our monocular source. Resumable: existing files are skipped.

Usage: python scripts/download_booster_subset.py --out data/raw/booster [--limit N]
"""
import argparse
import io
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import zipfile

URL = "https://amsacta.unibo.it/id/eprint/6876/1/booster_gt.zip"
WANTED = re.compile(
    r"^train/balanced/[^/]+/(camera_00/im0\.png|disp_00\.npy|mask_00\.png|mask_cat\.png|"
    r"mask_cat_col\.png|mask_cls\.png|mask_cls_col\.png|calib_00-02\.xml)$"
)


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/booster")
    ap.add_argument("--limit", type=int, default=None, help="max number of scenes")
    ap.add_argument("--device", default="cpu", help="unused; accepted for CLI uniformity")
    ap.add_argument("--workers", type=int, default=6, help="parallel HTTP connections")
    args = ap.parse_args()

    z = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=8 << 20))
    members = [i for i in z.infolist() if WANTED.match(i.filename)]
    scenes = sorted({m.filename.split("/")[2] for m in members})
    if args.limit:
        scenes = scenes[: args.limit]
        members = [m for m in members if m.filename.split("/")[2] in scenes]
    total = sum(m.compress_size for m in members)
    print(f"{len(scenes)} scenes, {len(members)} files, {total / 1e9:.2f} GB compressed")
    local = threading.local()

    def fetch(m):
        dst = os.path.join(args.out, m.filename)
        if os.path.exists(dst) and os.path.getsize(dst) == m.file_size:
            return
        if not hasattr(local, "z"):  # one zip handle (and HTTP stream) per thread
            local.z = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=8 << 20))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        with local.z.open(m.filename) as src, open(tmp, "wb") as f:
            while chunk := src.read(8 << 20):
                f.write(chunk)
        os.replace(tmp, dst)  # zipfile checks the CRC when the member is read to the end
        print("ok", m.filename, m.file_size, flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(fetch, sorted(members, key=lambda m: -m.compress_size)))

if __name__ == "__main__":
    main()
