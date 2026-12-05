"""Build the initial weights of an incremental model (CAKD dual teacher).

Same logic as YOLOIODDetector.parameter_reorganization in the original repo:
  target  = previous-stage model checkpoint
  target['state_dict']['ori_model.*'] = previous-stage model weights
  target['state_dict']['cur_model.*'] = current-stage teacher weights
Done once in a single process before the distributed job starts (the
original code wrote this file from every GPU process at the same time).
"""
import argparse
import os

import torch


def merge(ori_ckpt, cur_ckpt, out_path):
    target = torch.load(ori_ckpt, map_location='cpu')
    cur = torch.load(cur_ckpt, map_location='cpu')
    sd = target['state_dict']
    ori_items = list(sd.items())   # snapshot = previous-stage model weights
    for k, v in ori_items:
        sd[f'ori_model.{k}'] = v
    for k, v in cur['state_dict'].items():
        sd[f'cur_model.{k}'] = v
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + '.tmp'
    torch.save(target, tmp)
    os.replace(tmp, out_path)
    print(f'merged weights written to {out_path} '
          f'({len(ori_items)} ori keys, {len(cur["state_dict"])} cur keys)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ori-ckpt', required=True)
    ap.add_argument('--cur-ckpt', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    merge(a.ori_ckpt, a.cur_ckpt, a.out)


if __name__ == '__main__':
    main()
