"""
MSTL as a FORECASTER (input window only) vs VisionTS++.

Unlike precompute_mstl_target.py (MSTL of the whole series, i.e. it sees the future),
here MSTL is fit on each look-back window ALONE and extrapolated:
    seasonal : each seasonal component repeats its last cycle  S_k[L-p_k + (h mod p_k)]
    trend    : 'flat'   -> last trend value                    (default)
               'linear' -> last value + slope of the last --slope_window trend points
Two forecasts are compared with VisionTS++ (MV = the reg teacher, CI) and the truth:
    MSTL seasonal         (seasonal only; mean ~0, so it shows SHAPE, not level)
    MSTL trend+seasonal   (the full input-only MSTL forecast)
MSTL and VisionTS++ get the same look-back (--seq_len). Periods with 2*p > seq_len
cannot be estimated from the window and are dropped (e.g. 168 at look-back 96).

Per plotted window two figures:
    {ds}_L{seq}_H{pred}_w{i}_seasonal.png        truth, VTS MV, VTS CI, MSTL seasonal
    {ds}_L{seq}_H{pred}_w{i}_trend_seasonal.png  truth, VTS MV, VTS CI, MSTL trend+seasonal
and a table (MSE / MAE to the truth) over --n_stats windows x --stat_vars variables.

Usage (zohar_env, GPU for VisionTS++):
    python utils/plot_mstl_forecast.py --dataset electricity --seq_len 2880 --pred_len 336
    python utils/plot_mstl_forecast.py --dataset electricity --seq_len 96 --pred_len 336
"""

import os
import sys
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.eval_visionts_baseline import (DATASET_CONFIGS, DEVICE, load_visionts_forecaster,  # noqa: E402
                                          forecast_mv, forecast_ci)

DEFAULT_PERIODS = {'ETTh1': '24,168', 'ETTh2': '24,168', 'electricity': '24,168', 'traffic': '24,168',
                   'ETTm1': '96,672', 'ETTm2': '96,672', 'weather': '144,1008', 'exchange_rate': '7,30'}
COLORS = {'truth': 'black', 'VTS MV': '#2ca02c', 'VTS CI': '#e6550d',
          'MSTL seasonal': '#bf9b00', 'MSTL trend+seasonal': '#bf9b00'}


def mstl_forecast_1d(args):
    """x [L] -> (seasonal forecast [P], trend+seasonal forecast [P])."""
    x, periods, P, trend_mode, slope_window = args
    from statsmodels.tsa.seasonal import MSTL
    L = len(x)
    h = np.arange(P)
    if periods:
        res = MSTL(x, periods=periods, iterate=2).fit()
        S = res.seasonal if np.ndim(res.seasonal) == 2 else res.seasonal[:, None]
        trend = np.asarray(res.trend)
        seas = np.zeros(P)
        for k, p in enumerate(periods):
            seas += S[L - p + (h % p), k]
    else:  # no period fits the window: trend only
        from statsmodels.nonparametric.smoothers_lowess import lowess
        trend = lowess(x, np.arange(L), frac=0.3, return_sorted=False)
        seas = np.zeros(P)
    if trend_mode == 'linear':
        w = max(2, min(slope_window, L))
        slope = np.polyfit(np.arange(w), trend[-w:], 1)[0]
        tr = trend[-1] + slope * (h + 1)
    else:
        tr = np.full(P, trend[-1])
    return seas, tr + seas


def mstl_forecast(x, var_ids, periods, P, trend_mode, slope_window, workers):
    """x [B, L, N] -> dict name -> [B, P, len(var_ids)]."""
    B = x.shape[0]
    jobs = [(x[b, :, v].astype(np.float64), periods, P, trend_mode, slope_window)
            for b in range(B) for v in var_ids]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(mstl_forecast_1d, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    else:
        out = [mstl_forecast_1d(j) for j in jobs]
    s = np.stack([o[0] for o in out]).reshape(B, len(var_ids), P).transpose(0, 2, 1)
    ts = np.stack([o[1] for o in out]).reshape(B, len(var_ids), P).transpose(0, 2, 1)
    return {'MSTL seasonal': s, 'MSTL trend+seasonal': ts}


def vts_forecasts(models, x, var_ids, P, batch_size, mv_group):
    """VTS MV on all variables (grouped, as the teacher), VTS CI on var_ids only."""
    out = {}
    for name, (m, ci) in models.items():
        ys = []
        for s in range(0, x.shape[0], batch_size):
            xb = torch.from_numpy(x[s:s + batch_size]).to(DEVICE)
            if ci:
                ys.append(forecast_ci(m, xb[:, :, var_ids], P).float().cpu().numpy())
            else:
                ys.append(forecast_mv(m, xb, P, group=mv_group).float().cpu().numpy()[:, :, var_ids])
        out[name] = np.concatenate(ys, 0)
    return out


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="Input-only MSTL forecast vs VisionTS++")
    p.add_argument('--dataset', type=str, default='electricity', choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--seq_len', type=int, default=2880, help='look-back for BOTH MSTL and VisionTS++')
    p.add_argument('--pred_len', type=int, default=336)
    p.add_argument('--periods', type=str, default=None, help='MSTL periods, e.g. 24,168')
    p.add_argument('--periodicity', type=int, default=24, help='VisionTS++ periodicity P')
    p.add_argument('--trend', type=str, default='flat', choices=['flat', 'linear'])
    p.add_argument('--slope_window', type=int, default=None, help="'linear' trend: points for the slope (default: largest period)")
    p.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    p.add_argument('--n_windows', type=int, default=3, help='windows to plot (evenly spaced)')
    p.add_argument('--indices', type=int, nargs='*', default=None)
    p.add_argument('--vars', type=int, nargs='*', default=None, help='variables to plot (default: 6 evenly spaced, incl. the last)')
    p.add_argument('--n_stats', type=int, default=64, help='windows for the MSE table')
    p.add_argument('--stat_vars', type=int, default=32, help='variables for the MSE table (MSTL is per variable)')
    p.add_argument('--no_ci', action='store_true', help='skip VTS CI')
    p.add_argument('--mv_group', type=int, default=21)
    p.add_argument('--arch', type=str, default='mae_base')
    p.add_argument('--ckpt_dir', type=str, default='./hf_models/VisionTSpp')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    p.add_argument('--out_dir', type=str, default='./plots/mstl_forecast')
    args = p.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    L, P = args.seq_len, args.pred_len
    req = tuple(int(v) for v in (args.periods or DEFAULT_PERIODS.get(args.dataset, '')).split(',') if v)
    periods = tuple(q for q in req if 2 * q <= L)
    if periods != req:
        print(f"[mstl] look-back {L}: dropped periods {sorted(set(req) - set(periods))} (need 2*p <= {L})")
    slope_window = args.slope_window or (max(periods) if periods else L)

    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=L, label_len=0, pred_len=P,
        embed='timeF', freq=cfg['freq'], batch_size=args.batch_size, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )
    ds, _ = data_provider(data_args, args.split)
    n = len(ds)
    N = ds.data_x.shape[1]

    def get(idx):
        xs, ys = zip(*[(ds[i][0], ds[i][1][-P:]) for i in idx])
        return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)

    models = {}
    for name, color, ci in (('VTS MV', True, False), ('VTS CI', False, True)):
        if ci and args.no_ci:
            continue
        m = load_visionts_forecaster(args.arch, None, args.ckpt_dir, color, DEVICE)
        m.update_config(context_len=L, pred_len=P, periodicity=args.periodicity,
                        norm_const=0.4, align_const=0.4)
        models[name] = (m, ci)

    def all_forecasts(x, var_ids):
        F = vts_forecasts(models, x, var_ids, P, args.batch_size, args.mv_group)
        F.update(mstl_forecast(x, var_ids, periods, P, args.trend, slope_window, args.workers))
        return F

    # ── MSE table ─────────────────────────────────────────────────────────────
    stat_idx = np.linspace(0, n - 1, min(args.n_stats, n)).astype(int)
    stat_vars = list(np.linspace(0, N - 1, min(args.stat_vars, N)).astype(int))
    x, y = get(stat_idx)
    F = all_forecasts(x, stat_vars)
    yv = y[:, :, stat_vars]
    print(f"\n{args.dataset}  {args.split}  look-back={L}  horizon={P}  MSTL periods={periods}  "
          f"trend={args.trend}  windows={len(stat_idx)} of {n}  vars={len(stat_vars)} of {N}")
    print("forecast\tMSE_to_truth\tMAE_to_truth")
    for k, v in F.items():
        print(f"{k}\t{np.mean((v - yv) ** 2):.4f}\t{np.mean(np.abs(v - yv)):.4f}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    idx = args.indices if args.indices else np.linspace(0, n - 1, args.n_windows + 2).astype(int)[1:-1]
    var_ids = args.vars if args.vars is not None else sorted(set(np.linspace(0, N - 1, min(6, N)).astype(int)))
    x, y = get(idx)
    F = all_forecasts(x, var_ids)
    try:
        import pandas as pd
        names = list(pd.read_csv(os.path.join(cfg['root_path'], cfg['data_path']), nrows=0).columns[1:])
    except Exception:
        names = None
    os.makedirs(args.out_dir, exist_ok=True)
    show = min(L, max(3 * P, 2 * max(periods) if periods else P))   # input steps shown
    t_in, t_out = np.arange(-show, 0), np.arange(P)
    for b, wi in enumerate(idx):
        for kind, mkey in (('seasonal', 'MSTL seasonal'), ('trend_seasonal', 'MSTL trend+seasonal')):
            fig, axes = plt.subplots(len(var_ids), 1, figsize=(14, 2.6 * len(var_ids)), squeeze=False)
            for r, v in enumerate(var_ids):
                ax = axes[r, 0]
                ax.plot(t_in, x[b, -show:, v], color='gray', lw=1, label='input')
                ax.plot(t_out, y[b, :, v], color=COLORS['truth'], lw=1.4, label='truth')
                for k in [k for k in F if k.startswith('VTS')] + [mkey]:
                    ax.plot(t_out, F[k][b, :, r], color=COLORS[k], lw=1.6, label=k)
                ax.axvline(0, color='gray', ls=':', lw=1)
                ax.set_ylabel(names[v] if names and v < len(names) else f'var {v}')
                if r == 0:
                    ax.legend(ncol=6, fontsize=8, loc='upper left')
            axes[-1, 0].set_xlabel(f'time step (0 = forecast start; last {show} of {L} input steps shown)')
            fig.suptitle(f"{args.dataset}  {args.split} window {wi}  look-back {L}  horizon {P}  "
                         f"MSTL {kind.replace('_', '+')} (periods {periods}, trend {args.trend})")
            fig.tight_layout()
            path = os.path.join(args.out_dir, f"{args.dataset}_L{L}_H{P}_w{wi}_{kind}.png")
            fig.savefig(path, dpi=110)
            plt.close(fig)
            print(f"saved {path}")


if __name__ == '__main__':
    main()
