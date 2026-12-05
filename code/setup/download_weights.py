"""Download the pre-trained weights into BTPYOLOAITOD/weights (fallback when
they cannot be copied from the v1 project, see setup/03_download_weights.sh).

  * YOLO-World v2 X stage-1 checkpoint used by YOLO-IOD:
      https://huggingface.co/wondervictor/YOLO-World-V2.1  x_stage1-62b674ad.pth
    (the "62b674ad" in the name is the start of its SHA-256 -> verified)
  * CLIP text encoder openai/clip-vit-base-patch32 (YOLO-World reads class
    names with it). Stored locally so training never needs internet.
"""
import hashlib
import os
import os.path as osp
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    from huggingface_hub import hf_hub_download, snapshot_download
    wdir = os.environ.get('WEIGHTS_DIR') or osp.join(
        osp.dirname(osp.dirname(osp.abspath(__file__))), 'weights')
    os.makedirs(wdir, exist_ok=True)

    ck = osp.join(wdir, 'x_stage1-62b674ad.pth')
    if not (osp.isfile(ck) and osp.isfile(ck + '.sha_ok')):
        print('downloading x_stage1-62b674ad.pth ...', flush=True)
        hf_hub_download(repo_id='wondervictor/YOLO-World-V2.1',
                        filename='x_stage1-62b674ad.pth', local_dir=wdir,
                        local_dir_use_symlinks=False, resume_download=True)
        h = sha256(ck)
        if not h.startswith('62b674ad'):
            os.replace(ck, ck + '.BAD')
            sys.exit(f'checksum mismatch for {ck} ({h[:8]}), run again')
        open(ck + '.sha_ok', 'w').close()
    print(f'YOLO-World checkpoint OK: {ck}', flush=True)

    clip = osp.join(wdir, 'clip-vit-base-patch32')
    print('downloading CLIP text model (openai/clip-vit-base-patch32) ...',
          flush=True)
    snapshot_download(repo_id='openai/clip-vit-base-patch32', local_dir=clip,
                      local_dir_use_symlinks=False, resume_download=True,
                      allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])
    from transformers import AutoTokenizer, CLIPTextModelWithProjection
    AutoTokenizer.from_pretrained(clip)
    CLIPTextModelWithProjection.from_pretrained(clip)
    print(f'CLIP OK: {clip}', flush=True)
    print('WEIGHTS READY', flush=True)


if __name__ == '__main__':
    main()
