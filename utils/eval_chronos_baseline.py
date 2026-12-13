"""
Standalone (zero-shot) Chronos baseline on the TEST split (Chronos-2 / Chronos-3).

Same protocol as eval_timesfm_baseline.py / eval_visionts_baseline.py: test loader
from data_provider (StandardScaler fit on train), MSE/MAE in that scaled space,
point forecast = median (0.5 quantile).

Modes:
  ci : each variable forecast alone (univariate)
  mv : all variables of a window as ONE multivariate item (n_variates, L)

cross_learning is forced OFF: with it on, the windows of a batch share
information, and test windows overlap in time (later windows hold the future of
earlier ones) -> leakage. Chronos-3 defaults it to True; Chronos-2 to False.
For Chronos-3 clip_nonnegative / snap_integers are also turned off: the data is
standardized, so "non-negative" / "integer" contexts are accidental.

Setup (needs Python >= 3.10, torch >= 2.7 and transformers >= 5 for chronos-forecasting 3.x):
    pip install "chronos-forecasting>=3"      # Chronos-2 also works with >=2.0
Usage:
    python utils/eval_chronos_baseline.py --dataset ETTh1 --mode ci --pred_len 96
    python utils/eval_chronos_baseline.py --dataset ETTh1 --mode mv --model amazon/chronos-3-base
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.eval_timesfm_baseline import DATASET_CONFIGS  # same dataset wiring

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_chronos(model_id, device):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
    name = type(pipe).__name__
    if name not in ('Chronos2Pipeline', 'Chronos3Pipeline'):
        raise ValueError(f"{model_id} loads {name}; this script supports Chronos-2 / Chronos-3 only")
    return pipe


def forecast(pipe, x, pred_len, mode, batch_size):
    """x [B, L, N] float32 -> median forecast [B, pred_len, N]."""
    B, L, N = x.shape
    kw = dict(prediction_length=pred_len, quantile_levels=[0.5],
              batch_size=batch_size, cross_learning=False)
    if type(pipe).__name__ == 'Chronos3Pipeline':
        kw.update(clip_nonnegative=False, snap_integers=False)
    if mode == 'mv':
        inputs = [torch.from_numpy(np.ascontiguousarray(x[b].T)) for b in range(B)]   # [N, L]
        _, mean = pipe.predict_quantiles(inputs, **kw)
        return np.stack([m.float().cpu().numpy().reshape(N, pred_len).T for m in mean], 0)
    inputs = [torch.from_numpy(np.ascontiguousarray(x[b, :, n])) for b in range(B) for n in range(N)]
    _, mean = pipe.predict_quantiles(inputs, **kw)
    fc = np.stack([m.float().cpu().numpy().reshape(-1)[:pred_len] for m in mean], 0)   # [B*N, P]
    return fc.reshape(B, N, pred_len).transpose(0, 2, 1)


def main():
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="Zero-shot Chronos baseline (test split)")
    p.add_argument('--dataset', type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--model', type=str, default='amazon/chronos-2',
                   help='amazon/chronos-2 or amazon/chronos-3-{tiny,mini,small,base,large}')
    p.add_argument('--mode', type=str, default='ci', choices=['ci', 'mv'])
    p.add_argument('--seq_len', type=int, default=96, help='look-back (ILI: 36)')
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--batch_size', type=int, default=32, help='test windows per loader batch')
    p.add_argument('--chronos_batch', type=int, default=256, help='series per Chronos forward pass')
    p.add_argument('--results_file', type=str, default='result_chronos_baseline.txt')
    args = p.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=args.seq_len, label_len=0, pred_len=args.pred_len,
        embed='timeF', freq=cfg['freq'], batch_size=args.batch_size, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    short = args.model.split('/')[-1]
    tag = f"{short}_baseline_{args.dataset}_{args.mode}_{args.seq_len}_{args.pred_len}"
    print(f"{tag}  device={DEVICE}")

    pipe = load_chronos(args.model, DEVICE)
    print(f"Loaded {args.model} ({type(pipe).__name__})")
    _, loader = data_provider(data_args, 'test')
    se_sum = ae_sum = 0.0
    count = 0
    for batch_x, batch_y, _, _ in tqdm(loader):
        x = batch_x.float().numpy().astype(np.float32)                    # [B, L, N]
        y = batch_y.float().numpy()[:, -args.pred_len:, :].astype(np.float64)
        pred = forecast(pipe, x, args.pred_len, args.mode, args.chronos_batch)
        se_sum += float(((pred - y) ** 2).sum())
        ae_sum += float(np.abs(pred - y).sum())
        count += y.size

    mse, mae = se_sum / count, ae_sum / count
    print(f"\n{tag}\nmse:{mse}, mae:{mae}")
    with open(args.results_file, 'a') as fh:
        fh.write(f"{tag}\nmse:{mse}, mae:{mae}\n\n")
    print(f"Appended to {args.results_file}")


if __name__ == '__main__':
    main()
