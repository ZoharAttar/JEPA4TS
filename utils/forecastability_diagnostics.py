"""
Step 1 of the adaptive-lambda idea: how forecastable is each dataset's TRAIN horizon?
No training, CPU only. Computed on the same (X, Y) train windows the student sees.

All window metrics are in RevIN space (each window/channel normalized by ITS INPUT's
mean/std), so level drift between windows and channel scales do not count as "signal":
    Xz = (X - mu_x) / sd_x        Yz = (Y - mu_x) / sd_x       sd_x floored at SD_FLOOR
    flat_frac = share of window/channel pairs whose input std is below the floor

Data metrics (one row per dataset x horizon):
    S                 E[Var_h(Yz)]   within-horizon signal energy
    snr_persist_db    10 log10( S / MSE(Yz, last value) )
    snr_seas_db       10 log10( S / MSE(Yz, seasonal naive) )      (only if period <= seq_len)
    snr_best_db       max of the two  -> main "SNR" number
    skill_best        1 - MSE_best_naive / MSE(Yz, input mean)     (>0: naive beats the input mean)
    drift_ratio       E[mean_h(Yz)^2] / S    input-to-horizon level shift vs horizon variance
    var_step1/H, var_growth   Var_n(Yz[:, h]) at h=1 and h=H, and their ratio
    win_snr_p10/50/90 percentiles of the PER-WINDOW snr_best_db (what a per-window lambda would see)

Teacher metrics (one row per dataset x horizon x teacher cache found on disk):
    coverage          fraction of the sampled windows that have a cached forecast
    mse_scaled        MSE(teacher, Y) in the loader's scaled space (same scale as our results)
    mse_vs_naive      MSE_z(teacher) / MSE_z(best naive)   (<1: teacher beats seasonal/persistence)
    mse_vs_student    filled later by hand (no student here)
    snr_teacher_db    10 log10( E[Var_h(Tz)] / MSE_z(teacher) )
    resid_corr_xlast  corr(Yz - Tz, last input value)   (!=0: the teacher drops predictable signal)
Teachers are found automatically in root_path: timesfm[_mv]_forecast_{stem}_{H},
chronos[_mv]_forecast_{model}_{stem}_{H}, visionts_long_forecast_{stem}_T*_P*_{H}.
(VTS-96 is a live teacher with no cache, so it is not in this table.)

Usage (zohar_env, CPU):
    python utils/forecastability_diagnostics.py
    python utils/forecastability_diagnostics.py --datasets ETTh1 electricity --pred_lens 96 720
Output: printed tables + appended to forecastability_data.tsv / forecastability_teachers.tsv
"""

import os
import re
import sys
import argparse
import hashlib
from pathlib import Path

import numpy as np

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.eval_timesfm_baseline import DATASET_CONFIGS  # noqa: E402

# Daily period in steps (seasonal naive needs period <= seq_len; else skipped).
PERIOD = {'ETTh1': 24, 'ETTh2': 24, 'ETTm1': 96, 'ETTm2': 96, 'weather': 144,
          'electricity': 24, 'traffic': 24, 'exchange_rate': None, 'national_illness': 52}
EPS = 1e-8
# Floor for the per-window input std. The loader's data is standardized per channel (global
# std = 1), so 0.1 = 10% of the channel's scale. Without it, flat input windows (constant
# channels in ETTh2 / electricity / exchange) divide by ~1e-8 and blow every mean up.
SD_FLOOR = 0.1

DATA_COLS = ['dataset', 'seq_len', 'H', 'windows', 'channels', 'period', 'flat_frac', 'S',
             'snr_persist_db', 'snr_seas_db', 'snr_best_db', 'skill_best', 'drift_ratio',
             'var_step1', 'var_stepH', 'var_growth', 'win_snr_p10', 'win_snr_p50', 'win_snr_p90']
TEACH_COLS = ['dataset', 'seq_len', 'H', 'teacher', 'coverage', 'mse_scaled', 'mse_vs_naive',
              'snr_teacher_db', 'resid_corr_xlast']


def db(a, b):
    return float(10 * np.log10((a + EPS) / (b + EPS)))


def load_windows(ds_name, seq_len, H, max_windows, max_channels):
    """-> X [n, L, N] float32 (all channels, for hashing), Y [n, H, N], channel ids."""
    from data_provider.data_factory import data_provider
    cfg = DATASET_CONFIGS[ds_name]
    a = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=seq_len, label_len=0, pred_len=H,
        embed='timeF', freq=cfg['freq'], batch_size=32, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    ds, _ = data_provider(a, 'train')
    idx = np.unique(np.linspace(0, len(ds) - 1, min(max_windows, len(ds))).astype(int))
    X = np.stack([np.asarray(ds[i][0], dtype=np.float32) for i in idx])
    Y = np.stack([np.asarray(ds[i][1], dtype=np.float32)[-H:] for i in idx])
    N = X.shape[2]
    ch = np.unique(np.linspace(0, N - 1, min(max_channels, N)).astype(int))
    return X, Y, ch


def data_metrics(Xc, Yc, period):
    """Xc [n, L, C], Yc [n, H, C] (selected channels, float64) -> dict + per-window helpers."""
    n, L, C = Xc.shape
    H = Yc.shape[1]
    mu = Xc.mean(1, keepdims=True)
    sd_raw = Xc.std(1, keepdims=True)
    sd = np.maximum(sd_raw, SD_FLOOR)
    Xz, Yz = (Xc - mu) / sd, (Yc - mu) / sd

    S_w = Yz.var(1)                                              # [n, C]
    persist = np.repeat(Xz[:, -1:], H, 1)
    e_pers = ((Yz - persist) ** 2).mean(1)                        # [n, C]
    e_mean = (Yz ** 2).mean(1)                                    # input-mean forecast (=0 in z)
    e_seas = None
    if period and period <= L:
        reps = int(np.ceil(H / period))
        seas = np.tile(Xz[:, -period:], (1, reps, 1))[:, :H]
        e_seas = ((Yz - seas) ** 2).mean(1)
    e_best = e_pers if e_seas is None or e_pers.mean() <= e_seas.mean() else e_seas

    S = S_w.mean()
    var_h = Yz.var(0).mean(-1)                                    # [H]
    win_snr = 10 * np.log10((S_w.mean(1) + EPS) / (e_best.mean(1) + EPS))   # per window
    out = {
        'flat_frac': float((sd_raw < SD_FLOOR).mean()),
        'S': S,
        'snr_persist_db': db(S, e_pers.mean()),
        'snr_seas_db': db(S, e_seas.mean()) if e_seas is not None else float('nan'),
        'skill_best': float(1 - e_best.mean() / (e_mean.mean() + EPS)),
        'drift_ratio': float((Yz.mean(1) ** 2).mean() / (S + EPS)),
        'var_step1': float(var_h[0]), 'var_stepH': float(var_h[-1]),
        'var_growth': float(var_h[-1] / (var_h[0] + EPS)),
        'win_snr_p10': float(np.percentile(win_snr, 10)),
        'win_snr_p50': float(np.percentile(win_snr, 50)),
        'win_snr_p90': float(np.percentile(win_snr, 90)),
    }
    out['snr_best_db'] = max(out['snr_persist_db'], out['snr_seas_db']) \
        if e_seas is not None else out['snr_persist_db']
    return out, (mu, sd, Yz, Xz, e_best)


def find_teachers(root, stem, H):
    """{teacher_name: dir} for every hash-cache dir of this dataset/horizon."""
    found = {}
    if not os.path.isdir(root):
        return found
    pat = re.compile(rf"^(.*forecast.*?)_{re.escape(stem)}(_T\d+_P\d+)?_{H}$")
    for d in sorted(os.listdir(root)):
        m = pat.match(d)
        if m and os.path.isdir(os.path.join(root, d)):
            found[m.group(1) + (m.group(2) or '')] = os.path.join(root, d)
    return found


def teacher_metrics(cache_dir, X, Y, ch, helpers):
    mu, sd, Yz, Xz, e_best = helpers
    keep, T = [], []
    for i in range(X.shape[0]):
        h = hashlib.md5(X[i].astype(np.float32).tobytes()).hexdigest()[:16]
        f = os.path.join(cache_dir, f"{h}.npy")
        if os.path.exists(f):
            t = np.load(f).astype(np.float64)                     # [H, N]
            if t.shape[0] >= Y.shape[1]:
                keep.append(i); T.append(t[:Y.shape[1], ch])
    if not keep:
        return {'coverage': 0.0}
    k = np.array(keep)
    T = np.stack(T)                                               # [m, H, C]
    Tz = (T - mu[k]) / sd[k]
    err_z = ((Yz[k] - Tz) ** 2).mean(1)
    resid = (Yz[k] - Tz).ravel()
    xlast = np.repeat(Xz[k][:, -1:], Yz.shape[1], 1).ravel()
    return {
        'coverage': len(k) / X.shape[0],
        'mse_scaled': float(((Y[k][:, :, ch].astype(np.float64) - T) ** 2).mean()),
        'mse_vs_naive': float(err_z.mean() / (e_best[k].mean() + EPS)),
        'snr_teacher_db': db(Tz.var(1).mean(), err_z.mean()),
        'resid_corr_xlast': float(np.corrcoef(resid, xlast)[0, 1]) if resid.std() > EPS else float('nan'),
    }


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def append_tsv(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, 'a') as fh:
        if new:
            fh.write('\t'.join(cols) + '\n')
        for r in rows:
            fh.write('\t'.join(fmt(r.get(c, '')) for c in cols) + '\n')


def main():
    p = argparse.ArgumentParser(description="Forecastability / SNR diagnostics on train windows")
    p.add_argument('--datasets', nargs='+', default=list(DATASET_CONFIGS.keys()))
    p.add_argument('--pred_lens', nargs='+', type=int, default=[96], help='ILI always uses 24')
    p.add_argument('--seq_len', type=int, default=96, help='ILI always uses 36')
    p.add_argument('--max_windows', type=int, default=2000, help='evenly spaced train windows')
    p.add_argument('--max_channels', type=int, default=64, help='evenly spaced channels (wide sets)')
    p.add_argument('--no_teachers', action='store_true')
    p.add_argument('--out_prefix', type=str, default='forecastability')
    args = p.parse_args()

    data_rows, teach_rows = [], []
    for name in args.datasets:
        cfg = DATASET_CONFIGS[name]
        stem = os.path.splitext(cfg['data_path'])[0]
        ili = name == 'national_illness'
        L = 36 if ili else args.seq_len
        for H in ([24] if ili else args.pred_lens):
            X, Y, ch = load_windows(name, L, H, args.max_windows, args.max_channels)
            Xc, Yc = X[:, :, ch].astype(np.float64), Y[:, :, ch].astype(np.float64)
            period = PERIOD.get(name)
            m, helpers = data_metrics(Xc, Yc, period)
            row = {'dataset': name, 'seq_len': L, 'H': H, 'windows': X.shape[0],
                   'channels': len(ch), 'period': period if period and period <= L else '-', **m}
            data_rows.append(row)
            print('\t'.join(fmt(row[c]) for c in DATA_COLS), flush=True)
            if args.no_teachers:
                continue
            for tname, d in find_teachers(cfg['root_path'], stem, H).items():
                t = teacher_metrics(d, X, Y, ch, helpers)
                teach_rows.append({'dataset': name, 'seq_len': L, 'H': H, 'teacher': tname, **t})
                print('   teacher\t' + '\t'.join(fmt(teach_rows[-1].get(c, '')) for c in TEACH_COLS[3:]),
                      flush=True)

    print('\n== data ==\n' + '\t'.join(DATA_COLS))
    for r in data_rows:
        print('\t'.join(fmt(r[c]) for c in DATA_COLS))
    if teach_rows:
        print('\n== teachers ==\n' + '\t'.join(TEACH_COLS))
        for r in teach_rows:
            print('\t'.join(fmt(r.get(c, '')) for c in TEACH_COLS))
    append_tsv(f"{args.out_prefix}_data.tsv", DATA_COLS, data_rows)
    if teach_rows:
        append_tsv(f"{args.out_prefix}_teachers.tsv", TEACH_COLS, teach_rows)
    print(f"\nAppended to {args.out_prefix}_data.tsv" + (f" and {args.out_prefix}_teachers.tsv" if teach_rows else ''))


if __name__ == '__main__':
    main()
