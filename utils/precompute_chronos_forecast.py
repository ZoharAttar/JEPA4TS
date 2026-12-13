"""
Precompute Chronos (Chronos-2 / Chronos-3) forecasts as a regularization target.

Same role and cache format as precompute_timesfm_forecast.py, so the regularizer
reads it the same way (--vts_pred_source chronos | chronos_mv):

    {root}/chronos_forecast_{model}_{stem}_{pred_len}/{hash}.npy       # ci, [pred_len, N]
    {root}/chronos_mv_forecast_{model}_{stem}_{pred_len}/{hash}.npy    # mv, [pred_len, N]

model = short HF name (chronos-2, chronos-3-base, ...), so models never mix.
hash  = md5 of the student's float32 [seq_len, N] input window (as all teachers).
Point forecast = median; cross_learning OFF (see eval_chronos_baseline.py).
Only the TRAIN split is needed (the reg term is training-only); --splits to add more.

Usage (env with chronos-forecasting):
    python utils/precompute_chronos_forecast.py --dataset ETTh1 --pred_len 96 --mode ci
    python utils/precompute_chronos_forecast.py --dataset ETTh1 --pred_len 96 --mode mv \
        --model amazon/chronos-3-base
"""

import os
import sys
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.eval_timesfm_baseline import DATASET_CONFIGS
from utils.eval_chronos_baseline import load_chronos, forecast, DEVICE


def chronos_cache_dir(root_path, stem, pred_len, mode, model_short):
    """Shared with Exp_Long_Term_Forecast (sources 'chronos' / 'chronos_mv')."""
    prefix = "chronos_forecast" if mode == 'ci' else "chronos_mv_forecast"
    return os.path.join(root_path, f"{prefix}_{model_short}_{stem}_{pred_len}")


def main():
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="Precompute Chronos forecasts (reg target)")
    p.add_argument('--dataset', type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--model', type=str, default='amazon/chronos-2')
    p.add_argument('--mode', type=str, default='ci', choices=['ci', 'mv'])
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--splits', type=str, default='train', help='comma-separated: train,val,test')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--chronos_batch', type=int, default=256)
    p.add_argument('--save_fp16', action='store_true', help='halve disk (the trainer loads with .float())')
    args = p.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    stem = os.path.splitext(cfg['data_path'])[0]
    short = args.model.split('/')[-1]
    cache_dir = chronos_cache_dir(cfg['root_path'], stem, args.pred_len, args.mode, short)
    os.makedirs(cache_dir, exist_ok=True)

    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=args.seq_len, label_len=0, pred_len=args.pred_len,
        embed='timeF', freq=cfg['freq'], batch_size=args.batch_size, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    print(f"Dataset: {args.dataset}  pred_len: {args.pred_len}  mode: {args.mode}  model: {args.model}  device: {DEVICE}")
    print(f"Cache:   {cache_dir}")
    pipe = load_chronos(args.model, DEVICE)
    dtype = np.float16 if args.save_fp16 else np.float32

    existing = set(f[:-4] for f in os.listdir(cache_dir) if f.endswith('.npy'))
    for flag in [s.strip() for s in args.splits.split(',') if s.strip()]:
        _, loader = data_provider(data_args, flag)
        generated = skipped = 0
        for batch_x, _, _, _ in tqdm(loader, desc=flag):
            x = batch_x.float().numpy().astype(np.float32)          # [B, L, N]
            hashes = [hashlib.md5(x[b].tobytes()).hexdigest()[:16] for b in range(x.shape[0])]
            todo = [b for b, h in enumerate(hashes) if h not in existing]
            skipped += len(hashes) - len(todo)
            if not todo:
                continue
            fc = forecast(pipe, x[todo], args.pred_len, args.mode, args.chronos_batch)   # [b, P, N]
            for k, b in enumerate(todo):
                np.save(os.path.join(cache_dir, f"{hashes[b]}.npy"), fc[k].astype(dtype))
                existing.add(hashes[b])
                generated += 1
        print(f"  {flag}: generated {generated}, skipped {skipped}")
    print(f"Done. {len(existing)} forecasts in {cache_dir}")


if __name__ == '__main__':
    main()
