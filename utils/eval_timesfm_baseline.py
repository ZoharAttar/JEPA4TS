"""
Standalone (zero-shot) TimesFM 3.0 baseline on the TEST split.

Same protocol as eval_visionts_baseline.py: the test loader from data_provider
(StandardScaler fit on train), MSE/MAE in that scaled space, so the numbers are
directly comparable to the students' results.

Forecasts come from the teacher cache when it exists (precompute_timesfm_forecast.py
also forecasts the test split, same md5 hash), otherwise TimesFM runs live.
With --seq_len other than 96 there is no cache, so it always runs live.

Modes (same as the teacher):
  ci : each variable forecast alone (univariate)
  mv : all variables as one joint (N, L) context

Usage (tfm env; with a complete cache zohar_env is enough):
    python utils/eval_timesfm_baseline.py --dataset ETTh1 --mode ci --pred_len 96
    python utils/eval_timesfm_baseline.py --dataset ETTh1 --mode mv --seq_len 512 --pred_len 336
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

DATASET_CONFIGS = {
    'ETTh1': {'data': 'ETTh1', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTh1.csv', 'freq': 'h'},
    'ETTh2': {'data': 'ETTh2', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTh2.csv', 'freq': 'h'},
    'ETTm1': {'data': 'ETTm1', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTm1.csv', 'freq': 't'},
    'ETTm2': {'data': 'ETTm2', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTm2.csv', 'freq': 't'},
    'weather': {'data': 'custom', 'root_path': './dataset/weather/', 'data_path': 'weather.csv', 'freq': 'h'},
    'electricity': {'data': 'custom', 'root_path': './dataset/electricity/', 'data_path': 'electricity.csv', 'freq': 'h'},
    'traffic': {'data': 'custom', 'root_path': './dataset/traffic/', 'data_path': 'traffic.csv', 'freq': 'h'},
    'exchange_rate': {'data': 'custom', 'root_path': './dataset/exchange_rate/', 'data_path': 'exchange_rate.csv', 'freq': 'd'},
    'national_illness': {'data': 'custom', 'root_path': './dataset/illness/', 'data_path': 'national_illness.csv', 'freq': 'h'},
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_timesfm(device, batch_size):
    """TimesFM 3.0 (PyTorch), same checkpoint as the teacher precompute."""
    try:
        from timesfm3 import TimesFM3Evaluator, ModelConfig
    except ImportError:
        from timesfm import TimesFM3Evaluator, ModelConfig
    cfg = ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch",
                      per_core_batch_size=batch_size, device=device)
    return TimesFM3Evaluator(cfg)


def ts_hash(x):
    return hashlib.md5(x.astype(np.float32).tobytes()).hexdigest()[:16]


def forecast_live(model, x, pred_len, mode):
    """x [B, L, N] float32 -> [B, pred_len, N]."""
    B, L, N = x.shape
    if mode == 'mv':
        ctx = [np.ascontiguousarray(x[b].T) for b in range(B)]                    # [N, L] each
        outs = list(model.predict_batch(ctx, horizon=pred_len, return_quantiles=False))
        return np.stack([np.asarray(o.forecast)[:, :pred_len].T for o in outs], 0)
    ctx = [x[b, :, n] for b in range(B) for n in range(N)]                         # [L] each
    outs = list(model.predict_batch(ctx, horizon=pred_len, return_quantiles=False))
    fc = np.stack([np.asarray(o.forecast)[:pred_len] for o in outs], 0)           # [B*N, P]
    return fc.reshape(B, N, pred_len).transpose(0, 2, 1)


def main():
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="Zero-shot TimesFM 3.0 baseline (test split)")
    p.add_argument('--dataset', type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--mode', type=str, default='ci', choices=['ci', 'mv'])
    p.add_argument('--seq_len', type=int, default=96, help='look-back (ILI: 36)')
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--tfm_batch', type=int, default=32)
    p.add_argument('--no_cache', action='store_true', help='ignore the teacher cache, always run live')
    p.add_argument('--results_file', type=str, default='result_timesfm_baseline.txt')
    args = p.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    stem = os.path.splitext(cfg['data_path'])[0]
    prefix = "timesfm_forecast" if args.mode == 'ci' else "timesfm_mv_forecast"
    cache_dir = os.path.join(cfg['root_path'], f"{prefix}_{stem}_{args.pred_len}")
    use_cache = (not args.no_cache) and args.seq_len == 96 and os.path.isdir(cache_dir)

    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=args.seq_len, label_len=0, pred_len=args.pred_len,
        embed='timeF', freq=cfg['freq'], batch_size=args.batch_size, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    tag = f"TimesFM3_baseline_{args.dataset}_{args.mode}_{args.seq_len}_{args.pred_len}"
    print(f"{tag}  device={DEVICE}  cache={'yes: ' + cache_dir if use_cache else 'no (live)'}")

    _, loader = data_provider(data_args, 'test')
    model = None
    se_sum = ae_sum = 0.0
    count = 0
    n_cached = n_live = 0
    for batch_x, batch_y, _, _ in tqdm(loader):
        x = batch_x.float().numpy().astype(np.float32)                    # [B, L, N]
        y = batch_y.float().numpy()[:, -args.pred_len:, :]                  # [B, P, N]
        B = x.shape[0]
        pred = np.full(y.shape, np.nan, dtype=np.float64)
        missing = []
        for b in range(B):
            f = os.path.join(cache_dir, f"{ts_hash(x[b])}.npy") if use_cache else None
            if f and os.path.exists(f):
                pred[b] = np.load(f).astype(np.float64)[:args.pred_len]
                n_cached += 1
            else:
                missing.append(b)
        if missing:
            if model is None:
                print("Loading TimesFM 3.0 ...")
                model = load_timesfm(DEVICE, args.tfm_batch)
            pred[missing] = forecast_live(model, x[missing], args.pred_len, args.mode)
            n_live += len(missing)
        se_sum += float(((pred - y) ** 2).sum())
        ae_sum += float(np.abs(pred - y).sum())
        count += y.size

    mse, mae = se_sum / count, ae_sum / count
    print(f"windows: {n_cached} from cache, {n_live} live")
    print(f"\n{tag}\nmse:{mse}, mae:{mae}")
    with open(args.results_file, 'a') as fh:
        fh.write(f"{tag}\nmse:{mse}, mae:{mae}\n\n")
    print(f"Appended to {args.results_file}")


if __name__ == '__main__':
    main()
