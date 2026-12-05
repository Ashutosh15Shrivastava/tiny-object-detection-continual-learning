"""Extract part of a zip archive gently (used by setup/02_download_dataset.sh).

On the DGX login node, processes that write very fast or run long get
killed (the plain 'unzip' of train.zip was killed). So the extraction is
split into many short processes: each call extracts at most --count members,
limits its write speed (--mb-per-s) and then exits. Files that already exist
with the right size are skipped, so any interruption is simply resumed.

  python extract_chunk.py ZIP TARGET --count-only        -> prints #members
  python extract_chunk.py ZIP TARGET --start 0 --count 1000 --mb-per-s 40
"""
import argparse
import os
import os.path as osp
import shutil
import sys
import time
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('zip')
    ap.add_argument('target')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=1000)
    ap.add_argument('--mb-per-s', type=float, default=40.0)
    ap.add_argument('--count-only', action='store_true')
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as z:
        members = z.infolist()
        if a.count_only:
            print(len(members))
            return 0
        rate = a.mb_per_s * 1024 * 1024
        t0 = time.time()
        written = done = skipped = 0
        for m in members[a.start:a.start + a.count]:
            dst = osp.join(a.target, m.filename)
            if m.is_dir():
                os.makedirs(dst, exist_ok=True)
                continue
            if osp.isfile(dst) and osp.getsize(dst) == m.file_size:
                skipped += 1
                continue
            os.makedirs(osp.dirname(dst), exist_ok=True)
            tmp = dst + '.part'
            with z.open(m) as src, open(tmp, 'wb') as out:
                shutil.copyfileobj(src, out, 4 * 1024 * 1024)
            os.replace(tmp, dst)
            written += m.file_size
            done += 1
            # throttle: never write faster than the allowed rate
            ahead = written / rate - (time.time() - t0)
            if ahead > 0:
                time.sleep(ahead)
    print(f'    members {a.start}-{a.start + a.count - 1}: {done} extracted, '
          f'{skipped} already there, {written / 1e6:.0f} MB in '
          f'{time.time() - t0:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
