"""
Plot the prediction-regularizer TARGETS against the ground truth on train windows.

For each chosen train window (student look-back 96), one figure with one subplot per
variable shows:
    input history (gray) | ground truth future, wav1, wav2, wav3 (wavelet-smoothed truth),
    VisionTS++ CI forecast, VisionTS++ MV forecast, TimesFM CI / MV forecasts,
    MSTL (trend + seasonal of the true series, residual dropped)
All series are in the same scaled space the student is trained in. Targets are built
exactly as in exp_long_term_forecasting.py (_wavelet_smooth_label / _vts_forecast /
_cached_forecast). TimesFM is not run here (it lives in the separate `tfm` env): its
forecasts are read from the precomputed teacher caches
({root}/timesfm_forecast_{stem}_{pred_len} and timesfm_mv_forecast_...) by the md5 hash
of the input window, as in training. A missing cache is skipped with a warning;
missing entries are NaN (gaps in the plot, ignored in the summary).
MSTL is read from the table written by utils/precompute_mstl_target.py (same lookup
as SOURCE=mstl in training); skipped with a warning if it was not precomputed.

Also prints, over many train windows, each target's MSE/MAE to the truth and its
roughness (mean |y[t+1]-y[t]|), to put numbers on what the plots show.

Usage (zohar_env; GPU optional):
    python utils/plot_reg_targets.py --dataset ETTh1 --pred_len 336
    python utils/plot_reg_targets.py --dataset exchange_rate --pred_len 720 --n_windows 3 --vars 7
Output: plots/reg_targets/{dataset}_{pred_len}_w{index}.png
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.eval_visionts_baseline import DATASET_CONFIGS, DEVICE, load_visionts_forecaster  # noqa: E402

COLORS = {'truth': 'black', 'wav1': '#9ecae1', 'wav2': '#4292c6', 'wav3': '#08306b',
          'VTS CI': '#e6550d', 'VTS MV': '#31a354', 'TFM CI': '#c51b8a', 'TFM MV': '#756bb1',
          'MSTL': '#bf9b00'}
# Same periods as get_mstl() in scripts/long_term_forecast/vts_pred_reg_multi.sh.
MSTL_PERIODS = {'ETTh1': '24,168', 'ETTh2': '24,168', 'electricity': '24,168', 'traffic': '24,168',
                'ETTm1': '96,672', 'ETTm2': '96,672', 'weather': '144,1008',
                'exchange_rate': '7,30', 'national_illness': '52'}
TFM_CACHES = {'TFM CI': 'timesfm_forecast', 'TFM MV': 'timesfm_mv_forecast'}


def wavelet_smooth(x, y, level, wavelet='sym5', mode='symmetric'):
    """Same as Exp_Long_Term_Forecast._wavelet_smooth_label. x: [B,L,N], y: [B,P,N] numpy."""
    import pywt
    full = np.concatenate([x, y], axis=1)
    coeffs = pywt.wavedec(full, wavelet, mode=mode, axis=1)
    k = min(level, len(coeffs) - 1)
    for i in range(1, k + 1):
        coeffs[-i] = np.zeros_like(coeffs[-i])
    smooth = pywt.waverec(coeffs, wavelet, mode=mode, axis=1)[:, :full.shape[1], :]
    return smooth[:, -y.shape[1]:, :]


@torch.no_grad()
def vts_forecast(model, x, pred_len, ci):
    """Same as Exp_Long_Term_Forecast._vts_forecast (N <= 21, so MV is one image)."""
    def fwd(inp):
        out = model.forward(inp)
        return out[0] if isinstance(out, (list, tuple)) else out
    B, L, N = x.shape
    if ci:
        y = fwd(x.permute(0, 2, 1).reshape(B * N, L, 1))[..., 0].reshape(B, N, -1).permute(0, 2, 1)
    else:
        y = fwd(x)
    return y[:, -pred_len:, :]


def cached_forecast(cache_dir, x, pred_len):
    """Precomputed teacher forecasts by md5 of the float32 [L, N] window, as in
    Exp_Long_Term_Forecast._cached_forecast. x: [B,L,N] -> ([B,P,N] with NaN where
    missing, number found)."""
    import hashlib
    B, _, N = x.shape
    y = np.full((B, pred_len, N), np.nan, dtype=np.float32)
    found = 0
    for b in range(B):
        h = hashlib.md5(np.ascontiguousarray(x[b], dtype=np.float32).tobytes()).hexdigest()[:16]
        path = os.path.join(cache_dir, f"{h}.npy")
        if os.path.exists(path):
            y[b] = np.load(path).astype(np.float32)[-pred_len:]
            found += 1
    return y, found


def load_mstl(path):
    """MSTL table -> (y_mstl [T, N], {window hash: start index})."""
    z = np.load(path)
    idx = {}
    for i, h in enumerate(z['hashes']):
        idx.setdefault(str(h), i)
    return z['y_mstl'].astype(np.float32), idx


def mstl_target(table, x, pred_len):
    """Same lookup as Exp_Long_Term_Forecast._mstl_target. x: [B,L,N] -> [B,P,N] (NaN if missing)."""
    import hashlib
    y_mstl, idx = table
    B, L, N = x.shape
    y = np.full((B, pred_len, N), np.nan, dtype=np.float32)
    for b in range(B):
        i = idx.get(hashlib.md5(np.ascontiguousarray(x[b], dtype=np.float32).tobytes()).hexdigest()[:16])
        if i is not None and i + L + pred_len <= y_mstl.shape[0]:
            y[b] = y_mstl[i + L:i + L + pred_len]
    return y


def build_targets(x, y, models, pred_len, batch_size, caches=None, mstl=None):
    """x: [B,L,N], y: [B,P,N] numpy -> dict name -> [B,P,N] numpy."""
    out = {'truth': y}
    for lvl in (1, 2, 3):
        out[f'wav{lvl}'] = wavelet_smooth(x, y, lvl)
    if mstl is not None:
        out['MSTL'] = mstl_target(mstl, x, pred_len)
    for name, (model, ci) in models.items():
        parts = []
        for s in range(0, x.shape[0], batch_size):
            xb = torch.from_numpy(x[s:s + batch_size]).float().to(DEVICE)
            parts.append(vts_forecast(model, xb, pred_len, ci).cpu().numpy())
        out[name] = np.concatenate(parts, axis=0)
    for name, cache_dir in (caches or {}).items():
        out[name], found = cached_forecast(cache_dir, x, pred_len)
        if found < x.shape[0]:
            print(f"[warn] {name}: {found}/{x.shape[0]} windows in {cache_dir}")
    return out


def main():
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="Plot truth vs wavelet / VisionTS++ regularizer targets")
    p.add_argument('--dataset', type=str, default='ETTh1', choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--pred_len', type=int, default=336)
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--n_windows', type=int, default=4, help='train windows to plot (evenly spaced)')
    p.add_argument('--indices', type=int, nargs='*', default=None, help='explicit train window indices')
    p.add_argument('--vars', type=int, nargs='*', default=None, help='variable indices (default: all)')
    p.add_argument('--n_stats', type=int, default=1024, help='train windows for the summary table')
    p.add_argument('--arch', type=str, default='mae_base')
    p.add_argument('--ckpt_dir', type=str, default='./hf_models/VisionTSpp')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--out_dir', type=str, default='./plots/reg_targets')
    p.add_argument('--mstl_periods', type=str, default=None,
                   help='MSTL periods of the precomputed target (default: per-dataset, as in training)')
    args = p.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cfg = DATASET_CONFIGS[args.dataset]
    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=args.seq_len, label_len=0, pred_len=args.pred_len,
        embed='timeF', freq=cfg['freq'], batch_size=args.batch_size, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    train_set, _ = data_provider(data_args, 'train')
    n = len(train_set)

    def get(idx):
        xs, ys = zip(*[(train_set[i][0], train_set[i][1][-args.pred_len:]) for i in idx])
        return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)

    models = {}
    for name, color, ci in (('VTS CI', False, True), ('VTS MV', True, False)):
        m = load_visionts_forecaster(args.arch, None, args.ckpt_dir, color, DEVICE)
        m.update_config(context_len=args.seq_len, pred_len=args.pred_len,
                        periodicity=cfg['periodicity'], norm_const=0.4, align_const=0.4)
        models[name] = (m, ci)

    caches = {}
    stem = os.path.splitext(cfg['data_path'])[0]
    for name, prefix in TFM_CACHES.items():
        d = os.path.join(cfg['root_path'], f"{prefix}_{stem}_{args.pred_len}")
        if os.path.isdir(d):
            caches[name] = d
        else:
            print(f"[warn] {name} skipped: no cache {d} (run utils/precompute_timesfm_forecast.py)")

    from utils.precompute_mstl_target import mstl_cache_path
    mp = args.mstl_periods or MSTL_PERIODS.get(args.dataset, '')
    mpath = mstl_cache_path(cfg['root_path'], stem, args.seq_len, tuple(int(v) for v in mp.split(',') if v))
    mstl = load_mstl(mpath) if os.path.exists(mpath) else None
    if mstl is None:
        print(f"[warn] MSTL skipped: no table {mpath} (run scripts/long_term_forecast/precompute_mstl.sh)")

    # ── Summary over many train windows ────────────────────────────────────────
    stat_idx = np.linspace(0, n - 1, min(args.n_stats, n)).astype(int)
    x, y = get(stat_idx)
    T = build_targets(x, y, models, args.pred_len, args.batch_size, caches, mstl)
    print(f"\n{args.dataset}  pred_len={args.pred_len}  train windows={len(stat_idx)} of {n}")
    print("target\tMSE_to_truth\tMAE_to_truth\troughness")
    for k, v in T.items():
        rough = np.nanmean(np.abs(np.diff(v, axis=1)))
        print(f"{k}\t{np.nanmean((v - y) ** 2):.4f}\t{np.nanmean(np.abs(v - y)):.4f}\t{rough:.4f}")

    # ── Plots ──────────────────────────────────────────────────────────────────
    idx = args.indices if args.indices else np.linspace(0, n - 1, args.n_windows + 2).astype(int)[1:-1]
    x, y = get(idx)
    T = build_targets(x, y, models, args.pred_len, args.batch_size, caches, mstl)
    cols = train_set.data_x.shape[1] if hasattr(train_set, 'data_x') else y.shape[2]
    names = None
    try:
        import pandas as pd
        names = list(pd.read_csv(os.path.join(cfg['root_path'], cfg['data_path']), nrows=0).columns[1:])
    except Exception:
        pass
    var_ids = args.vars if args.vars is not None else list(range(cols))
    os.makedirs(args.out_dir, exist_ok=True)
    L, P = args.seq_len, args.pred_len
    t_in, t_out = np.arange(-L, 0), np.arange(P)

    for b, wi in enumerate(idx):
        fig, axes = plt.subplots(len(var_ids), 1, figsize=(14, 2.6 * len(var_ids)), squeeze=False)
        for r, v in enumerate(var_ids):
            ax = axes[r, 0]
            ax.plot(t_in, x[b, :, v], color='gray', lw=1, label='input')
            for k, series in T.items():
                lw = 1.1 if k.startswith('wav') else 1.6
                ls = '--' if k.startswith('wav') else '-'
                ax.plot(t_out, series[b, :, v], color=COLORS[k], lw=lw, ls=ls, label=k)
            ax.axvline(0, color='gray', ls=':', lw=1)
            ax.set_ylabel(names[v] if names and v < len(names) else f'var {v}')
            if r == 0:
                ax.legend(ncol=9, fontsize=8, loc='upper left')
        axes[-1, 0].set_xlabel('time step (0 = forecast start)')
        fig.suptitle(f"{args.dataset}  train window {wi}  look-back {L}  horizon {P}")
        fig.tight_layout()
        path = os.path.join(args.out_dir, f"{args.dataset}_{P}_w{wi}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"saved {path}")


if __name__ == '__main__':
    main()
