"""
Precompute the MSTL-denoised regularizer target (trend + seasonal, residual dropped).

MSTL (statsmodels) is fit ONCE per variable on the whole continuous, scaled TRAIN split,
the same space the student is trained in:
    x = T + S_1 + ... + S_k + R      target = T + sum(S_i)   (R = "noise" dropped)
As with the wavelet source, the target is built from the TRUE series (the decomposition
is centered, so it uses the future), i.e. it tests "denoised truth", not a forecast.

The train split starts at row 0 for every horizon, so one decomposition serves all
horizons: the target of train window i is y_mstl[i+seq_len : i+seq_len+pred_len].
Training finds i from the md5 hash of the student's float32 [seq_len, N] input window
(same hash as the other cached teachers).

Cache: {root}/mstl_target_{stem}_sl{seq_len}_P{p1-p2}.npz
    y_mstl [T_train, N] float32, hashes [n_windows] (hash of window i), seq_len, periods

Usage (zohar_env, CPU):
    python utils/precompute_mstl_target.py --dataset ETTh1 --periods 24,168
    python utils/precompute_mstl_target.py --dataset electricity --periods 24,168 --workers 32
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


def mstl_cache_path(root_path, stem, seq_len, periods):
    """Shared with Exp_Long_Term_Forecast (source 'mstl')."""
    return os.path.join(root_path, f"mstl_target_{stem}_sl{seq_len}_P{'-'.join(map(str, periods))}.npz")


def _fit_one(args):
    """MSTL on one variable -> (trend + sum of seasonals, residual)."""
    series, periods, iterate = args
    from statsmodels.tsa.seasonal import MSTL
    if not periods:   # no period fits: trend only (STL needs a period, so use a LOESS-like fallback)
        from statsmodels.nonparametric.smoothers_lowess import lowess
        t = lowess(series, np.arange(len(series)), frac=0.05, return_sorted=False)
        return t, series - t
    res = MSTL(series, periods=periods, iterate=iterate).fit()
    seas = res.seasonal if np.ndim(res.seasonal) == 1 else np.sum(res.seasonal, axis=1)
    return res.trend + seas, res.resid


def compute_mstl_targets(train_data, periods, iterate=2, workers=1):
    """train_data [T, C] -> y_mstl [T, C] (trend + seasonal), resid [T, C].
    Periods longer than half the series are dropped (as in the reference mstl.py)."""
    T_len, C = train_data.shape
    valid = tuple(p for p in periods if p * 2 <= T_len)
    if valid != tuple(periods):
        print(f"[mstl] dropped periods too long for T={T_len}: {sorted(set(periods) - set(valid))}")
    jobs = [(train_data[:, c].astype(np.float64), valid, iterate) for c in range(C)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(_fit_one, jobs, chunksize=max(1, C // (4 * workers))))
    else:
        out = [_fit_one(j) for j in jobs]
    y = np.stack([o[0] for o in out], axis=1)
    r = np.stack([o[1] for o in out], axis=1)
    return y, r


def main():
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="Precompute MSTL (trend+seasonal) regularizer targets")
    p.add_argument('--dataset', type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--periods', type=str, required=True, help='comma-separated, e.g. 24,168')
    p.add_argument('--seq_len', type=int, default=96, help='student look-back (ILI: 36)')
    p.add_argument('--iterate', type=int, default=2)
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    args = p.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    periods = tuple(int(v) for v in args.periods.split(',') if v)
    stem = os.path.splitext(cfg['data_path'])[0]
    out_path = mstl_cache_path(cfg['root_path'], stem, args.seq_len, periods)

    # pred_len only sets how many windows the Dataset exposes; the train series
    # (data_x, scaled) is the same for every horizon. pred_len=1 -> all windows.
    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=args.seq_len, label_len=0, pred_len=1,
        embed='timeF', freq=cfg['freq'], batch_size=32, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    train_set, _ = data_provider(data_args, 'train')
    series = np.asarray(train_set.data_x, dtype=np.float64)       # [T_train, N], scaled
    T_len, N = series.shape
    print(f"Dataset: {args.dataset}  train rows: {T_len}  vars: {N}  periods: {periods}  workers: {args.workers}")

    y_mstl, resid = compute_mstl_targets(series, periods, args.iterate, args.workers)
    print(f"Variance share of the dropped residual: {resid.var() / series.var():.3f}")

    n_win = T_len - args.seq_len + 1
    hashes = np.array([hashlib.md5(series[i:i + args.seq_len].astype(np.float32).tobytes()).hexdigest()[:16]
                       for i in range(n_win)])
    np.savez(out_path, y_mstl=y_mstl.astype(np.float32), hashes=hashes,
             seq_len=args.seq_len, periods=np.array(periods))
    print(f"Saved {out_path}  ({n_win} windows, {os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == '__main__':
    main()
