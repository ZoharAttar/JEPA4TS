import argparse
import os
import torch
import torch.backends
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_jepa_vts_long_term_forecasting import Exp_JEPA_VTS_Long_Term_Forecast
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_jepa_vts_anomaly_detection import Exp_JEPA_VTS_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from exp.exp_jepa_vts_classification import Exp_JEPA_VTS_Classification
from exp.exp_imputation import Exp_Imputation
from exp.exp_jepa_vts_imputation import Exp_JEPA_VTS_Imputation
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--percent', type=int, default=100,
                        help='few-shot: percent of the TRAIN split to use (val/test unchanged); '
                             '100 = full data, 10 = few-shot 10%%')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--transfer_checkpoint', type=str, default='',
                        help='Zero-shot cross-dataset transfer: path to a checkpoint trained on a '
                             'SOURCE dataset. When set together with --is_training 0, the model is '
                             'evaluated on the (target) --data without retraining, loading weights '
                             'from this path instead of the setting-derived checkpoint.')
    parser.add_argument('--test_noise', type=float, default=0.0,
                        help='Test-time input robustness: additive Gaussian noise injected into the '
                             'test input window (x_enc) only. Value is a PERCENT: the noise std for '
                             'each variable = (test_noise/100) * that variable\'s std over the test '
                             'split. Ground-truth targets stay clean. 0 = no noise (default). '
                             'Deterministic given --seed. Only affects --is_training 0 evaluation.')

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2021,
                        help="Global randomization seed (python/numpy/torch). Vary for multi-seed runs.")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # JEPA-VTS specific arguments
    parser.add_argument('--student_model', type=str, default='PatchTST',
                        help='Student TS model: PatchTST, TimeMixer, TimesNet, DLinear, iTransformer, Transformer')
    parser.add_argument('--jepa_weight', type=float, default=1.0,
                        help='Weight for JEPA alignment loss')
    parser.add_argument('--jepa_hidden_dim', type=int, default=512,
                        help='Hidden dimension for JEPA predictor')
    parser.add_argument('--jepa_num_layers', type=int, default=2,
                        help='Number of layers in JEPA predictor')
    parser.add_argument('--jepa_loss_type', type=str, default='mse', choices=['mse', 'cosine'],
                        help='JEPA loss type: mse or cosine')
    parser.add_argument('--use_dual_encoder', action='store_true', default=False,
                    help='Use dual encoder architecture (one for prediction, one for JEPA)')
    parser.add_argument('--no_dino', action='store_true', default=False,
                    help='NO-DINO ablation: dual student encoders fused, task loss only '
                         '(no teacher / no JEPA / no vision). Capacity control for '
                         '--use_dual_encoder; needs no precomputed embeddings.')
    parser.add_argument('--dino_direct', action='store_true', default=False,
                    help='DINO-DIRECT ablation (single encoder): inject the frozen DINO '
                         'embedding directly into the fusion/forecast head (no JEPA '
                         'distillation, task loss only). DINO is a live input, so it is '
                         'required at BOTH train and inference (needs embeddings for the '
                         'evaluated dataset too).')
    parser.add_argument('--fusion_type', type=str, default='mlp',
                        choices=['add', 'weighted', 'mlp','transformer'],
                        help='How to fuse dual encoders: add, weighted, or mlp')
    parser.add_argument('--vit_model', type=str, default='vit_base_patch16_224',
                    help='Vision Transformer model for teacher encoder')
    parser.add_argument('--learned_loss_weights', action='store_true', default=False,
                    help='Use uncertainty-based learnable loss weights')
    
    # Multi-rendering JEPA
    parser.add_argument('--rendering_methods', type=str, nargs='+', default=None,
                        help='List of rendering methods for multi-rendering JEPA, e.g. --rendering_methods RP GAF. '
                             'Expects precomputed embeddings at dino_embeddings_{data}_{method}/')
    parser.add_argument('--multi_rendering_alpha_mode', type=str, default='same',
                        choices=['same', 'divided', 'per_method'],
                        help='How to weight the JEPA losses across renderings: '
                             'same = alpha * sum(L2_i), '
                             'divided = (alpha/k) * sum(L2_i), '
                             'per_method = alpha_i * L2_i for each rendering')
    parser.add_argument('--per_method_alphas', type=float, nargs='+', default=None,
                        help='Per-rendering alpha values when --multi_rendering_alpha_mode=per_method, '
                             'e.g. --per_method_alphas 0.5 1.0')
    parser.add_argument('--multi_predictor', action='store_true', default=False,
                        help='Use a separate JEPA predictor per rendering method (requires --rendering_methods). '
                             'Each predictor produces its own z\'_x_i paired with the corresponding z_x_i.')
    parser.add_argument('--multi_encoder', action='store_true', default=False,
                        help='Use a separate student encoder per rendering method '
                             '(requires --rendering_methods). Encodings are fused via mean. '
                             'Combine with --multi_predictor for per-rendering predictors, '
                             'or use alone for a shared predictor on the fused encoding.')
    parser.add_argument('--per_var_teacher', action='store_true', default=False,
                        help='Use per-variable DINO teacher embeddings [B, N, 768] instead of '
                             'averaged [B, 768]. Requires precomputed per-var embeddings '
                             '(run precompute_embeddings_pervar.py first).')
    parser.add_argument('--timemixer_jepa_scale', type=str, default='fine',
                        choices=['fine', 'coarse'],
                        help='TimeMixer scale for JEPA branch: fine=enc_out_list[0], '
                             'coarse=enc_out_list[-1]. Requires down_sampling_layers>0 for coarse.')

    parser.add_argument('--masked_horizon', action='store_true', default=False,
                        help='Add a frozen MAE masked-horizon teacher: VisionTS-style image '
                             '(lookback on the left, zeros on the right). Student predicts '
                             'mean-pooled decoder latents of the masked future patches. '
                             'Training only; no extra cost at inference. Does not reuse DINO caches.')
    parser.add_argument('--horizon_weight', type=float, default=1.0,
                        help='Weight for the masked-horizon alignment loss (used with --masked_horizon).')
    parser.add_argument('--horizon_periodicity', type=int, default=1,
                        help='VisionTS periodicity for folding the lookback into a 2D canvas.')
    parser.add_argument('--horizon_align_const', type=float, default=0.4,
                        help='VisionTS align_const: fraction of the image reserved for lookback patches.')
    parser.add_argument('--horizon_norm_const', type=float, default=0.4,
                        help='VisionTS norm_const for instance-normalising the lookback before rendering.')
    parser.add_argument('--horizon_chunk_size', type=int, default=32,
                        help='MAE forward chunk over (batch * nvars) images to limit VRAM.')
    parser.add_argument('--mae_ckpt_dir', type=str, default='./ckpt/',
                        help='Directory for the MAE-base visualize checkpoint '
                             '(downloaded on first --masked_horizon run).')

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate(channel) individually')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    # VisionTS++ prediction regularizer (output-space distillation for a plain
    # student like PatchTST): L = MSE(student, y_true) + w * MSE(student, vts++ forecast).
    # Frozen VisionTS++, colorized-multivariate (MV), same look-back as the student.
    parser.add_argument('--vts_pred_reg', action='store_true',
                        help='Add VisionTS++ forecast as an MSE regularizer (output distillation)')
    parser.add_argument('--vts_pred_reg_weight', type=float, default=1.0,
                        help='Weight on the VisionTS++ prediction-regularizer MSE term')
    parser.add_argument('--vts_pred_render', type=str, default='mv', choices=['mv', 'ci'],
                        help='Teacher forecast rendering: mv (colorized multivariate) | ci (per-variable)')
    parser.add_argument('--vts_pred_source', type=str, default='visionts',
                        choices=['visionts', 'timesfm', 'timesfm_mv', 'chronos', 'chronos_mv',
                                 'visionts_long', 'visionts_long_live', 'wavelet', 'mstl', 'mstl_fc'],
                        help='Reg teacher: visionts (VisionTS++, on-the-fly) | timesfm (precomputed, '
                             'univariate/CI) | timesfm_mv (precomputed, joint multivariate) | '
                             'visionts_long (precomputed VisionTS++ MV with a longer teacher look-back)')
    parser.add_argument('--chronos_model', type=str, default='chronos-2',
                        help="chronos / chronos_mv source: short HF name of the cached teacher "
                             "(chronos-2, chronos-3-base, ...)")
    parser.add_argument('--wavelet', type=str, default='sym5',
                        help="wavelet source: PyWavelets wavelet name (e.g. sym5, db4, haar)")
    parser.add_argument('--wavelet_level', type=int, default=2,
                        help='wavelet source: number of finest detail levels zeroed (more = smoother)')
    parser.add_argument('--wavelet_mode', type=str, default='symmetric',
                        help='wavelet source: PyWavelets signal-extension mode')
    parser.add_argument('--mstl_fc_context', type=int, default=0,
                        help='mstl_fc source: history MSTL sees (0 = student seq_len)')
    parser.add_argument('--mstl_fc_stride', type=int, default=1,
                        help='mstl_fc source: stride of the precomputed windows (others masked)')
    parser.add_argument('--mstl_fc_trend', type=str, default='flat', choices=['flat', 'linear'],
                        help='mstl_fc source: trend extrapolation')
    parser.add_argument('--mstl_periods', type=str, default='',
                        help="mstl source: comma-separated MSTL periods of the precomputed target, e.g. '24,168'")
    parser.add_argument('--vts_teacher_seq_len', type=int, default=0,
                        help="visionts_long only: teacher look-back (e.g. 2304 for ETTm1); the "
                             "student keeps --seq_len")
    parser.add_argument('--vts_pred_mv_group', type=int, default=21,
                        help='MV teacher: max variables per colorized image; wider datasets '
                             '(electricity/traffic) are split into channel groups of this size')
    parser.add_argument('--vts_pred_periodicity', type=int, default=24,
                        help='Periodicity for VisionTS++ image rendering (ETT hourly=24)')
    parser.add_argument('--vts_pred_arch', type=str, default='mae_base',
                        help='VisionTS++ backbone: mae_base | mae_large | mae_huge')
    parser.add_argument('--vts_pred_ckpt_dir', type=str, default='./hf_models/VisionTSpp',
                        help='Dir with visiontspp_*.ckpt (auto-download if absent)')
    # Adaptive reg weight: per window, lambda_eff = vts_pred_reg_weight * w, w in [0, 1]
    # from the window's forecastability (see Exp_Long_Term_Forecast._adaptive_weight).
    parser.add_argument('--adaptive_lambda', type=str, default='none',
                        choices=['none', 'snr', 'gate', 'snr_gate'],
                        help='none = fixed lambda | snr = low-SNR windows get more reg | '
                             'gate = reg off where the teacher is worse than naive | snr_gate = both')
    parser.add_argument('--al_granularity', type=str, default='channel', choices=['channel', 'window'],
                        help='adaptive weight per window x channel, or per window (pooled over channels)')
    parser.add_argument('--al_period', type=int, default=0,
                        help='seasonal-naive period for the SNR (0 or > seq_len = last-value persistence)')
    parser.add_argument('--al_snr_lo', type=float, default=-4.0, help='SNR (dB) at/below which w_snr = 1')
    parser.add_argument('--al_snr_hi', type=float, default=2.0, help='SNR (dB) at/above which w_snr = 0')
    parser.add_argument('--al_gate_lo', type=float, default=1.0,
                        help='teacher/naive MSE ratio at/below which gate = 1')
    parser.add_argument('--al_gate_hi', type=float, default=1.5,
                        help='teacher/naive MSE ratio at/above which gate = 0')
    parser.add_argument('--al_sd_floor', type=float, default=0.1,
                        help='floor on the per-window input std (RevIN space; data is standardized)')

    # VTSDecoderProbe (--model VTSDecoderProbe): PatchTST encoder -> MLP -> frozen
    # VisionTS++ pixel decoder -> forecast. Trains encoder+MLP with forecast MSE.
    parser.add_argument('--vts_render_mode', type=str, default='ci', choices=['ci', 'mv'],
                        help='VTSDecoderProbe rendering: ci (per-variable) | mv (colorized multivariate)')
    parser.add_argument('--vts_arch', type=str, default='mae_base',
                        help='VisionTS++ backbone for the frozen decoder')
    parser.add_argument('--vts_ckpt_dir', type=str, default='./hf_models/VisionTSpp',
                        help='Dir with visiontspp_*.ckpt for VTSDecoderProbe')
    parser.add_argument('--vts_periodicity', type=int, default=24,
                        help='Periodicity for VisionTS++ image rendering (ETT hourly=24, FX=1)')
    parser.add_argument('--vts_mlp_hidden', type=int, default=2048,
                        help='Hidden width of the MLP mapping student features -> decoder latent')

    args = parser.parse_args()

    # Seed everything from --seed so multi-seed experiments are reproducible.
    fix_seed = args.seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    # if args.task_name == 'long_term_forecast':
    #     Exp = Exp_Long_Term_Forecast
    if args.task_name == 'long_term_forecast':
      if args.model == 'JEPAVTS':
          Exp = Exp_JEPA_VTS_Long_Term_Forecast
      else:
          Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'anomaly_detection':
        if args.model == 'JEPAVTS':
            Exp = Exp_JEPA_VTS_Anomaly_Detection
        else:
            Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        if args.model == 'JEPAVTS':
            Exp = Exp_JEPA_VTS_Classification
        else:
            Exp = Exp_Classification
    elif args.task_name == 'imputation':
        if args.model == 'JEPAVTS':
            Exp = Exp_JEPA_VTS_Imputation
        else:
            Exp = Exp_Imputation
    else:
        Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)
            if args.model == 'JEPAVTS':
                setting = setting + '_' + args.student_model

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            if args.gpu_type == 'mps':
                torch.backends.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)
        if args.model == 'JEPAVTS':
            setting = setting + '_' + args.student_model

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.gpu_type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.gpu_type == 'cuda':
            torch.cuda.empty_cache()