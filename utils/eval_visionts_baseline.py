"""
Standalone VisionTS++ baseline forecaster (NOT the teacher, NOT your JEPA model).

Runs the pretrained VisionTS++ model as a zero-shot forecaster on a dataset and
reports MSE/MAE in the SAME scaled space your JEPA runs use (data_provider applies
StandardScaler; VisionTS++ does its own internal instance-norm + denorm, so feeding
scaled data yields scaled predictions -> directly comparable to your JEPA numbers).

Two rendering modes (the ablation):
  --mode ci   : channel-INDEPENDENT. Each variable is rendered as its own full
                224x224 grayscale image and forecast separately (original-VisionTS
                style). Input folded to [B*N, L, 1].
  --mode mv   : colorized MULTIVARIATE. All variables packed into ONE RGB image,
                each variable on a color channel (VisionTS++'s native mode,
                color=True). Input kept as [B, L, N].

Both modes use the SAME frozen VisionTS++ weights and the SAME look-back, so the
only thing that changes is the rendering -> isolates "does the colorized
multivariate packing help?".

Setup (same as the teacher precompute):
    pip install git+https://github.com/Keytoyze/VisionTS.git

Usage:
    python utils/eval_visionts_baseline.py --dataset ETTh1 --mode mv \
        --seq_len 1728 --pred_len 96 --periodicity 24
    python utils/eval_visionts_baseline.py --dataset ETTh1 --mode ci \
        --seq_len 96 --pred_len 96 --periodicity 24
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import einops
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Per-dataset config: data_provider wiring + default periodicity for the image grid.
DATASET_CONFIGS = {
    'ETTh1': {'data': 'ETTh1', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTh1.csv',
              'freq': 'h', 'periodicity': 24},
    'ETTh2': {'data': 'ETTh2', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTh2.csv',
              'freq': 'h', 'periodicity': 24},
    'exchange_rate': {'data': 'custom', 'root_path': './dataset/exchange_rate/',
                      'data_path': 'exchange_rate.csv', 'freq': 'd', 'periodicity': 1},
    # Default periodicity = the one the look-back-96 reg teacher used (get_ds in
    # vts_pred_reg_multi.sh), so the default run measures that exact teacher.
    'ETTm1': {'data': 'ETTm1', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTm1.csv',
              'freq': 't', 'periodicity': 24},
    'ETTm2': {'data': 'ETTm2', 'root_path': './dataset/ETT-small/', 'data_path': 'ETTm2.csv',
              'freq': 't', 'periodicity': 24},
    'weather': {'data': 'custom', 'root_path': './dataset/weather/', 'data_path': 'weather.csv',
                'freq': 'h', 'periodicity': 24},
    'electricity': {'data': 'custom', 'root_path': './dataset/electricity/',
                    'data_path': 'electricity.csv', 'freq': 'h', 'periodicity': 24},
    'traffic': {'data': 'custom', 'root_path': './dataset/traffic/', 'data_path': 'traffic.csv',
                'freq': 'h', 'periodicity': 24},
    'national_illness': {'data': 'custom', 'root_path': './dataset/illness/',
                         'data_path': 'national_illness.csv', 'freq': 'h', 'periodicity': 4},
}

ARCH_DIM = {'mae_base': 768, 'mae_large': 1024, 'mae_huge': 1280}
DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")


def load_visionts_forecaster(arch, ckpt_path, ckpt_dir, color, device):
    """Load the full (encoder+decoder) VisionTS++ forecaster."""
    from visionts import VisionTSpp
    default_ckpt = ckpt_path or os.path.join(ckpt_dir, f"visiontspp_{arch.split('_')[1]}.ckpt")
    model = VisionTSpp(arch=arch, finetune_type='none', ckpt_path=default_ckpt, load_ckpt=True,
                       quantile=True, clip_input=0, complete_no_clip=False, color=color)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def forecast_mv(model, batch_x, pred_len, group=21, max_images=256):
    """Multivariate: all variables in one image -> [B, pred_len, N].

    Wide datasets (N > group, e.g. electricity 321 / traffic 862) are split into
    channel groups of `group` variables, one image each, exactly like the reg teacher
    (Exp_Long_Term_Forecast._vts_mv_grouped). N <= group is a single image (unchanged).
    """
    def fwd(inp):
        out = model.forward(inp)               # quantile=True -> [median, quantile_list]
        return out[0] if isinstance(out, (list, tuple)) else out
    B, L, N = batch_x.shape
    if N <= group:
        return fwd(batch_x)[:, -pred_len:, :]
    n_chunks = -(-N // group)
    pad = n_chunks * group - N
    x = batch_x
    if pad:  # replicate the last channel, dropped below
        x = torch.cat([x, x[..., -1:].expand(B, L, pad)], dim=-1)
    xc = x.reshape(B, L, n_chunks, group).permute(0, 2, 1, 3).reshape(B * n_chunks, L, group)
    y = torch.cat([fwd(xc[s:s + max_images])[:, -pred_len:, :]
                   for s in range(0, xc.shape[0], max_images)], dim=0)
    y = y.reshape(B, n_chunks, pred_len, group).permute(0, 2, 1, 3).reshape(B, pred_len, n_chunks * group)
    return y[..., :N]


@torch.no_grad()
def forecast_ci(model, batch_x, pred_len, var_chunk=64):
    """Channel-independent: fold variables into the batch, forecast each alone.

    batch_x: [B, L, N] -> [B, pred_len, N].
    """
    B, L, N = batch_x.shape
    x = einops.rearrange(batch_x, 'b l n -> (b n) l 1')      # [B*N, L, 1]
    outs = []
    for s in range(0, x.shape[0], var_chunk):
        xi = x[s:s + var_chunk]
        yi = model.forward(xi)
        if isinstance(yi, (list, tuple)):
            yi = yi[0]
        outs.append(yi[:, -pred_len:, :])                    # [chunk, pred_len, 1]
    y = torch.cat(outs, dim=0)                               # [B*N, pred_len, 1]
    return einops.rearrange(y, '(b n) p 1 -> b p n', b=B)    # [B, pred_len, N]


def main():
    from data_provider.data_factory import data_provider

    p = argparse.ArgumentParser(description="VisionTS++ standalone baseline forecaster")
    p.add_argument('--dataset', type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--mode', type=str, required=True, choices=['ci', 'mv', 'mvgray'],
                   help="ci = channel-independent (per-var grayscale), mv = colorized multivariate, "
                        "mvgray = all vars in ONE grayscale image (the repo's zero-shot LTSF "
                        "scripts default: color=0)")
    p.add_argument('--arch', type=str, default='mae_base', choices=list(ARCH_DIM.keys()))
    p.add_argument('--ckpt_path', type=str, default=None)
    p.add_argument('--ckpt_dir', type=str, default='./hf_models/VisionTSpp')
    p.add_argument('--seq_len', type=int, default=96, help='look-back / context length')
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--periodicity', type=int, default=0, help='0 = dataset default')
    p.add_argument('--norm_const', type=float, default=0.4)
    p.add_argument('--align_const', type=float, default=0.4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--var_chunk', type=int, default=64, help='CI mode: max var-images per encoder call')
    p.add_argument('--mv_group', type=int, default=21,
                   help='MV modes: max variables per image (same as the reg teacher)')
    p.add_argument('--results_file', type=str, default='result_visionts_baseline.txt')
    p.add_argument('--test_noise', type=float, default=None,
                   help='Robustness eval: Gaussian noise on the test INPUT window only, std = '
                        '(test_noise/100) * per-variable std over the test split (same definition '
                        'as exp_basic._make_noise_ctx). When given, the tag gets a _noise<n> suffix.')
    p.add_argument('--seed', type=int, default=2021, help='seed for the noise generator')
    args = p.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    periodicity = args.periodicity if args.periodicity > 0 else cfg['periodicity']
    color = (args.mode == 'mv')   # colorized only for 'mv'; grayscale for 'ci' and 'mvgray'

    data_args = argparse.Namespace(
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', seq_len=args.seq_len, label_len=0, pred_len=args.pred_len,
        embed='timeF', freq=cfg['freq'], batch_size=args.batch_size, num_workers=0,
        seasonal_patterns='Monthly', augmentation_ratio=0, task_name='long_term_forecast',
    )

    tag = f"VisionTSpp_baseline_{args.dataset}_{args.mode}_{args.seq_len}_{args.pred_len}"
    if periodicity != cfg['periodicity']:        # non-default period -> in the tag (default tags unchanged)
        tag += f"_P{periodicity}"
    if args.test_noise is not None:
        tag += f"_noise{args.test_noise:g}"
    print(f"{'='*60}\n{tag}\n{'='*60}")
    print(f"mode={args.mode}  color={color}  periodicity={periodicity}  device={DEVICE}")

    model = load_visionts_forecaster(args.arch, args.ckpt_path, args.ckpt_dir, color, DEVICE)
    model.update_config(context_len=args.seq_len, pred_len=args.pred_len,
                        periodicity=periodicity, norm_const=args.norm_const,
                        align_const=args.align_const)

    test_data, loader = data_provider(data_args, 'test')

    # Test-input noise, mirroring exp_basic._make_noise_ctx / _apply_noise.
    noise_pct = float(args.test_noise or 0.0)
    if noise_pct > 0:
        std = np.std(np.asarray(test_data.data_x, dtype=np.float32), axis=0)
        std_vec = torch.tensor(std, dtype=torch.float32, device=DEVICE).view(1, 1, -1)
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(args.seed)
        print(f"Test-input noise ENABLED: std = {noise_pct:g}% of per-variable std (seed={args.seed})")

    se_sum, ae_sum, count = 0.0, 0.0, 0   # running sums for MSE / MAE in scaled space
    for batch_x, batch_y, _, _ in tqdm(loader, desc=tag):
        batch_x = batch_x.float().to(DEVICE)
        if noise_pct > 0:
            noise = torch.randn(batch_x.shape, generator=gen, device=DEVICE, dtype=batch_x.dtype)
            batch_x = batch_x + (noise_pct / 100.0) * std_vec * noise
        true = batch_y[:, -args.pred_len:, :].float().to(DEVICE)
        if args.mode in ('mv', 'mvgray'):   # all variables packed into one image
            pred = forecast_mv(model, batch_x, args.pred_len, group=args.mv_group)
        else:
            pred = forecast_ci(model, batch_x, args.pred_len, var_chunk=args.var_chunk)
        diff = (pred - true)
        se_sum += torch.sum(diff ** 2).item()
        ae_sum += torch.sum(torch.abs(diff)).item()
        count += diff.numel()

    mse = se_sum / count
    mae = ae_sum / count
    rmse = mse ** 0.5
    print(f"\n{tag}\nmse:{mse}, mae:{mae}, rmse:{rmse}")

    with open(args.results_file, 'a') as f:
        f.write(f"{tag}\nmse:{mse}, mae:{mae}, rmse:{rmse}\n\n")
    print(f"Appended to {args.results_file}")


if __name__ == '__main__':
    main()
