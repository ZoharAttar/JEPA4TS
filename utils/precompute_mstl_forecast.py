"""
Precompute the input-only MSTL FORECAST teacher (SOURCE=mstl_fc).

Unlike precompute_mstl_target.py (MSTL of the whole series -> sees the future), MSTL
is fit on the history ending where the student's input window ends, and only that:
    context = train_series[i+L-T : i+L]      T = --context (default = student seq_len L)
and extrapolated exactly as in utils/plot_mstl_forecast.py:
    forecast[h] = trend_last (+ slope*(h+1) if 'linear') + sum_k S_k_lastcycle[h mod p_k]
Periods with 2*p > T are dropped. Windows with less than T steps of history are
skipped (masked in training, as for the long VisionTS++ teacher).

The cache stores the forecast's COMPONENTS, not the forecast, so one file serves every
horizon and stays small (electricity, T=2880, stride 8: ~250 MB in fp16):
    trend [M, N], slope [M, N], seas_{p} [M, p, N] per period, hashes [M]
    {root}/mstl_fc_{stem}_sl{L}_T{T}_P{p1-p2}_s{stride}.npz
hash = md5 of the student's float32 [L, N] train window (same lookup as all teachers).
--stride k keeps every k-th window (the others are masked): needed for wide datasets.

Usage (zohar_env, CPU only):
    python utils/precompute_mstl_forecast.py --dataset ETTh1 --periods 24,168
    python utils/precompute_mstl_forecast.py --dataset electricity --periods 24,168 --context 2880 --stride 8
"""

import os
import sys
import argparse
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.precompute_mstl_target import DATASET_CONFIGS  # noqa: E402


def mstl_fc_cache_path(root_path, stem, seq_len, context, periods, stride):
    """Shared with Exp_Long_Term_Forecast (source 'mstl_fc')."""
    return os.path.join(root_path, f"mstl_fc_{stem}_sl{seq_len}_T{context}_"
                                   f"P{'-'.join(map(str, periods))}_s{stride}.npz")


_SERIES = None


def _init(series):
    global _SERIES
    _SERIES = series


def _fit_window(job):
    """One window, all variables -> (trend_last [N], slope [N], [seas_last_cycle [p, N]])."""
    end, T, periods, slope_window = job
    from statsmodels.tsa.seasonal import MSTL
    ctx = _SERIES[end - T:end]                                  # [T, N]
    N = ctx.shape[1]
    trend = np.zeros(N)
    slope = np.zeros(N)
    seas = [np.zeros((p, N)) for p in periods]
    w = max(2, min(slope_window, T))
    for n in range(N):
        x = ctx[:, n]
        if periods:
            res = MSTL(x, periods=periods, iterate=2).fit()
            S = res.seasonal if np.ndim(res.seasonal) == 2 else res.seasonal[:, None]
            tr = np.asarray(res.trend)
            for k, p in enumerate(periods):
                seas[k][:, n] = S[T - p:, k]
        else:
            from statsmodels.nonparametric.smoothers_lowess import lowess
            tr = lowess(x, np.arange(T), frac=0.3, return_sorted=False)
        trend[n] = tr[-1]
        slope[n] = np.polyfit(np.arange(w), tr[-w:], 1)[0]
    return trend, slope, seas


def main():
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="Precompute the input-only MSTL forecast teacher")
    p.add_argument('--dataset', type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--periods', type=str, required=True, help='e.g. 24,168')
    p.add_argument('--seq_len', type=int, default=96, help='student look-back (ILI: 36)')
    p.add_argument('--context', type=int, default=None, help='history MSTL sees (default = seq_len)')
    p.add_argument('--stride', type=int, default=1, help='keep every k-th train window')
    p.add_argument('--slope_window', type=int, default=None, help="'linear' trend slope points (default: largest period)")
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    p.add_argument('--save_fp16', action='store_true')
    args = p.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    L = args.seq_len
    T = args.context or L
    req = tuple(int(v) for v in args.periods.split(',') if v)
    periods = tuple(q for q in req if 2 * q <= T)
    if periods != req:
        print(f"[mstl_fc] context {T}: dropped periods {sorted(set(req) - set(periods))} (need 2*p <= {T})")
    slope_window = args.slope_window or (max(periods) if periods else T)
    stem = os.path.splitext(cfg['data_path'])[0]
    out_path = mstl_fc_cache_path(cfg['root_path'], stem, L, T, req, args.stride)

    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=L, label_len=0, pred_len=1,
        embed='timeF', freq=cfg['freq'], batch_size=32, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    train_set, _ = data_provider(data_args, 'train')
    series = np.asarray(train_set.data_x, dtype=np.float64)          # [T_train, N], scaled
    T_len, N = series.shape
    starts = [i for i in range(0, T_len - L + 1, args.stride) if i + L >= T]
    print(f"Dataset: {args.dataset}  train rows: {T_len}  vars: {N}  student L={L}  context T={T}  "
          f"periods={periods}  stride={args.stride}  windows={len(starts)}  workers={args.workers}")

    jobs = [(i + L, T, periods, slope_window) for i in starts]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(series,)) as ex:
            out = list(ex.map(_fit_window, jobs, chunksize=max(1, len(jobs) // (8 * args.workers))))
    else:
        _init(series)
        out = [_fit_window(j) for j in jobs]

    dt = np.float16 if args.save_fp16 else np.float32
    hashes = np.array([hashlib.md5(series[i:i + L].astype(np.float32).tobytes()).hexdigest()[:16]
                       for i in starts])
    arrays = {'trend': np.stack([o[0] for o in out]).astype(dt),
              'slope': np.stack([o[1] for o in out]).astype(dt)}
    for k, q in enumerate(periods):
        arrays[f'seas_{q}'] = np.stack([o[2][k] for o in out]).astype(dt)   # [M, p, N]
    np.savez(out_path, hashes=hashes, periods=np.array(periods), seq_len=L, context=T, **arrays)
    print(f"Saved {out_path}  ({len(starts)} windows, {os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == '__main__':
    main()
