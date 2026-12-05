"""AI-TOD download helper.

The download itself is done by setup/02_download_dataset.sh with wget (the
Python Hugging Face downloader was killed on the DGX); this file is used with
--verify-only to check that every annotated image exists. The full Python
path below is kept as a fallback.

Download, verify and extract the full AI-TOD dataset from Hugging Face.

Source: https://huggingface.co/datasets/jwwangchn/AI-TOD
  train.zip.part1..4 (-> train.zip), val.zip, test.zip.part1..4 (-> test.zip),
  annotations_v1.zip, annotations_v2.zip   (~24.7 GB download)
Everything is kept (zips + extracted folders) so the folder can be reused by
other projects. Safe to re-run: finished downloads / checks / extractions are
skipped, interrupted downloads resume.
"""
import argparse
import hashlib
import json
import os
import os.path as osp
import sys
import zipfile

REPO = 'jwwangchn/AI-TOD'
FILES = ['annotations_v1.zip', 'annotations_v2.zip', 'val.zip'] + \
    [f'train.zip.part{i}' for i in range(1, 5)] + \
    [f'test.zip.part{i}' for i in range(1, 5)]
SHA256 = {  # published on the dataset page
    'train.zip': 'c399cc32c39eba5fd0dacdcde1ec12408f862a52c20aa295b87faeb01fd9bb4d',
    'test.zip': 'f33fec10e24b07d13273299a434ffef30ca3ad20e39c2931466dc415b9d529ec',
}
EXPECTED_IMAGES = {'train': 11214, 'val': 2804, 'test': 14018}


def log(m):
    print(m, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def download(root):
    from huggingface_hub import hf_hub_download
    dl = osp.join(root, 'downloads')
    os.makedirs(dl, exist_ok=True)
    for f in FILES:
        dst = osp.join(dl, f)
        if osp.isfile(dst) and osp.isfile(dst + '.ok'):
            log(f'  have {f}')
            continue
        log(f'  downloading {f} ...')
        for attempt in range(1, 6):
            try:
                hf_hub_download(repo_id=REPO, repo_type='dataset',
                                filename=f, local_dir=dl,
                                local_dir_use_symlinks=False,
                                resume_download=True)
                break
            except Exception as e:  # network hiccup -> retry (resumes)
                log(f'    attempt {attempt} failed: {e}')
                if attempt == 5:
                    raise
        open(dst + '.ok', 'w').close()
    return dl


def join_parts(dl, name):
    out = osp.join(dl, name)
    if osp.isfile(out + '.sha_ok'):
        log(f'  {name} already joined and verified')
        return out
    parts = [osp.join(dl, f'{name}.part{i}') for i in range(1, 5)]
    log(f'  joining {len(parts)} parts -> {name}')
    tmp = out + '.tmp'
    with open(tmp, 'wb') as w:
        for p in parts:
            with open(p, 'rb') as r:
                while True:
                    b = r.read(1 << 24)
                    if not b:
                        break
                    w.write(b)
    os.replace(tmp, out)
    log(f'  checking SHA-256 of {name} ...')
    got = sha256(out)
    if got != SHA256[name]:
        os.replace(out, out + '.BAD')
        for p in parts:   # force re-download of the parts next time
            if osp.isfile(p + '.ok'):
                os.remove(p + '.ok')
        raise SystemExit(f'SHA-256 mismatch for {name} (got {got}). The parts '
                         'were marked for re-download; run the script again.')
    open(out + '.sha_ok', 'w').close()
    log(f'  {name}: SHA-256 OK')
    return out


def crc_test(path):
    if osp.isfile(path + '.crc_ok'):
        return
    log(f'  CRC test of {osp.basename(path)} ...')
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
    if bad is not None:
        raise SystemExit(f'{path} is corrupt (first bad member: {bad}). '
                         f'Delete {path} and {path}.ok and run again.')
    open(path + '.crc_ok', 'w').close()


def extract(path, root, split=None):
    """Extract into root; if the archive has no top folder named after the
    split (e.g. 'train/...'), extract into root/<split>/ to keep splits apart.
    """
    marker = osp.join(root, f'.extracted_{osp.basename(path)}')
    if osp.isfile(marker):
        log(f'  {osp.basename(path)} already extracted')
        return
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        target = root
        if split is not None:
            tops = {n.split('/')[0] for n in names if n.strip('/')}
            if tops != {split}:
                target = osp.join(root, split)
        log(f'  extracting {osp.basename(path)} ({len(names)} entries) -> '
            f'{target}')
        z.extractall(target)
    open(marker, 'w').close()


def verify(root):
    ann_dir = None
    for dp, _, fs in os.walk(root):
        if 'aitod_train_v2.json' in fs:
            ann_dir = dp
            break
    assert ann_dir, 'annotations not found after extraction'
    names = {}
    for dp, _, fs in os.walk(root):
        if osp.basename(dp) == 'downloads':
            continue
        for f in fs:
            if f.lower().endswith('.png'):
                names[f] = dp
    report = {}
    for split, ann in [('train', 'aitod_train_v1.json'),
                       ('val', 'aitod_val_v1.json'),
                       ('test', 'aitod_test_v1.json')]:
        imgs = json.load(open(osp.join(ann_dir, ann)))['images']
        miss = [im['file_name'] for im in imgs if im['file_name'] not in names]
        report[split] = {'images_in_annotations': len(imgs),
                         'missing_files': len(miss)}
        if len(imgs) != EXPECTED_IMAGES[split] or miss:
            raise SystemExit(f'{split}: {len(miss)} of {len(imgs)} images '
                             f'missing, e.g. {miss[:3]}')
        log(f'  {split}: all {len(imgs)} images present')
    report['annotation_folder'] = ann_dir
    json.dump(report, open(osp.join(root, 'AITOD_VERIFIED.json'), 'w'),
              indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--verify-only', action='store_true')
    a = ap.parse_args()
    root = a.root
    if a.verify_only:
        verify(root)
        log('== AI-TOD dataset READY')
        return 0
    os.makedirs(root, exist_ok=True)
    log(f'== AI-TOD -> {root}')
    log('== [1/4] download (resumable)')
    dl = download(root)
    log('== [2/4] join split archives + SHA-256')
    train_zip = join_parts(dl, 'train.zip')
    test_archive = join_parts(dl, 'test.zip')
    log('== [3/4] integrity test + extraction')
    for z, split in [(osp.join(dl, 'annotations_v1.zip'), None),
                     (osp.join(dl, 'annotations_v2.zip'), None),
                     (osp.join(dl, 'val.zip'), 'val'),
                     (train_zip, 'train'), (test_archive, 'test')]:
        if z.endswith(('annotations_v1.zip', 'annotations_v2.zip',
                       'val.zip')):
            crc_test(z)   # train/test zips are already checked by SHA-256
        extract(z, root, split)
    log('== [4/4] verify that every annotated image exists')
    verify(root)
    log('== AI-TOD dataset READY')
    return 0


if __name__ == '__main__':
    sys.exit(main())
