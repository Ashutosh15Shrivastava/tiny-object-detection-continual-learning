"""Download the trained BTP checkpoints for the live demo from Hugging Face.

    python download_models.py [--repo USER/NAME] [--dest ~/btp_live/live_pack]

The repository id is read from the file MODELS_REPO next to this script unless
--repo is given. The download is about 6.9 GB (23 checkpoints of ~273 MB, the
CLIP text model, model configs and sample images). Interrupted downloads resume
when the script is run again.
"""
import argparse
import glob
import os
import os.path as osp
import sys
import time

HERE = osp.dirname(osp.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=None, help='Hugging Face model repo id, e.g. USER/BTP-TinyOD-CL-models')
    ap.add_argument('--dest', default=osp.join(HERE, 'live_pack'))
    a = ap.parse_args()
    repo = a.repo or open(osp.join(HERE, 'MODELS_REPO')).read().split()[0].strip()
    if 'YOUR_HF_USERNAME' in repo:
        sys.exit('MODELS_REPO still holds the placeholder. Put the Hugging Face repo id of the models '
                 '(e.g. ashutosh/BTP-TinyOD-CL-models) in demo/live/MODELS_REPO, or pass --repo.')
    from huggingface_hub import snapshot_download
    print(f'   downloading {repo} -> {a.dest} (about 6.9 GB, resumable)', flush=True)
    for attempt in range(1, 6):
        try:
            snapshot_download(repo_id=repo, repo_type='model', local_dir=a.dest, max_workers=4)
            break
        except Exception as e:  # network hiccups: retry, finished files are kept
            print(f'   attempt {attempt} failed: {e}', flush=True)
            if attempt == 5:
                raise
            time.sleep(10 * attempt)
    n = len(glob.glob(osp.join(a.dest, '*.pth')))
    print(f'   done: {n} checkpoints in {a.dest}')
    if n < 23:
        sys.exit(f'   expected 23 checkpoints, found {n}: check the Hugging Face repo')


if __name__ == '__main__':
    main()
