"""
Diagnose the weak TimesFM3 long-horizon baseline (e.g. ETTh2 H720 MSE 1.19).

On a subset of test windows it prints:
  1. the TimesFM3Evaluator / ModelConfig / predict_batch settings (native horizon, context...)
  2. MSE of the H=720 forecast per 96-step block vs a naive last-value forecast
  3. whether the first 96 steps of the H=720 forecast match the H=96 forecast
     (if not, the long call is configured differently, e.g. autoregressive rollout)

Usage (tfm env, lab):
    python utils/diag_timesfm_long.py --dataset ETTh2 --mode ci
"""

import sys
import inspect
import argparse
from pathlib import Path

import numpy as np

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.eval_timesfm_baseline import DATASET_CONFIGS, DEVICE, load_timesfm, forecast_live  # noqa: E402


def main():
    from data_provider.data_factory import data_provider
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='ETTh2', choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--mode', default='ci', choices=['ci', 'mv'])
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--pred_len', type=int, default=720)
    p.add_argument('--n_windows', type=int, default=64)
    args = p.parse_args()

    model = load_timesfm(DEVICE, 32)
    print("== model ==")
    print(type(model), getattr(model, '__module__', ''))
    for name in ('config', 'cfg', 'model_config'):
        if hasattr(model, name):
            print(f"{name}: {getattr(model, name)}")
    print("predict_batch", inspect.signature(model.predict_batch))
    try:
        print("source file:", inspect.getsourcefile(type(model)))
    except Exception:
        pass

    cfg = DATASET_CONFIGS[args.dataset]
    P = args.pred_len
    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=args.seq_len, label_len=0, pred_len=P,
        embed='timeF', freq=cfg['freq'], batch_size=32, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    ds, _ = data_provider(data_args, 'test')
    idx = np.linspace(0, len(ds) - 1, min(args.n_windows, len(ds))).astype(int)
    x = np.stack([ds[i][0] for i in idx]).astype(np.float32)
    y = np.stack([ds[i][1][-P:] for i in idx]).astype(np.float64)

    f_long = forecast_live(model, x, P, args.mode)
    f_96 = forecast_live(model, x, 96, args.mode)
    naive = np.repeat(x[:, -1:, :], P, axis=1).astype(np.float64)
    print(f"\n== {args.dataset} {args.mode} L{args.seq_len} H{P}  ({len(idx)} test windows) ==")
    print(f"shape long {f_long.shape}  nan {np.isnan(f_long).sum()}  max|f| {np.abs(f_long).max():.2f}  max|y| {np.abs(y).max():.2f}")
    print("block\tTimesFM_MSE\tnaive_MSE")
    for s in range(0, P, 96):
        e = min(s + 96, P)
        print(f"{s}-{e}\t{np.mean((f_long[:, s:e] - y[:, s:e]) ** 2):.4f}\t{np.mean((naive[:, s:e] - y[:, s:e]) ** 2):.4f}")
    print(f"all\t{np.mean((f_long - y) ** 2):.4f}\t{np.mean((naive - y) ** 2):.4f}")
    d = np.abs(f_long[:, :96] - f_96)
    print(f"\nfirst 96 of H{P} vs H96 forecast: mean|diff| {d.mean():.4f}  max|diff| {d.max():.4f}")
    print(f"MSE first 96: H{P}-call {np.mean((f_long[:, :96] - y[:, :96]) ** 2):.4f}  H96-call {np.mean((f_96 - y[:, :96]) ** 2):.4f}")
    per_var = np.mean((f_long - y) ** 2, axis=(0, 1))
    print("per-variable MSE:", np.round(per_var, 3))


if __name__ == '__main__':
    main()
