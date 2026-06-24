from ModelConv import RefNet_Scattering_Sim
from Perf_FV_Block import save_radio_map_figure
from TrainModel_Scatter_FV_Block import (
    SavedScatterDataset,
    prepare_fv_scatter_data,
    _normalize_block_layout_for_export,
)
from torch.utils.data import DataLoader
import os
import re
import numpy as np
import torch
import torch.nn as nn
from scipy.io import savemat


def _unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        return checkpoint['state_dict']
    return checkpoint


def _resolve_local_path(file_path):
    if file_path is None:
        return None
    if not isinstance(file_path, str):
        return file_path
    if os.path.isabs(file_path):
        return file_path
    cwd_path = os.path.abspath(file_path)
    if os.path.exists(cwd_path):
        return cwd_path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), file_path)


def _resolve_local_prefix(save_prefix):
    if save_prefix is None:
        return None
    if os.path.isabs(save_prefix):
        return save_prefix
    cwd_prefix = os.path.abspath(save_prefix)
    if os.path.isdir(os.path.dirname(cwd_prefix)):
        return cwd_prefix
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), save_prefix)


def _find_latest_scatter_checkpoint(save_prefix='model_ref/MIMO_Scatter_FV'):
    resolved_prefix = _resolve_local_prefix(save_prefix)
    directory = os.path.dirname(resolved_prefix) or '.'
    prefix = os.path.basename(resolved_prefix)
    if not os.path.isdir(directory):
        return None

    pattern = re.compile(r'^' + re.escape(prefix) + r'_(\d+)\.pth$')
    candidates = []
    for name in os.listdir(directory):
        match = pattern.match(name)
        if match:
            candidates.append((int(match.group(1)), os.path.join(directory, name)))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _fill_rows(rows, start, end, RadioMap, value):
    rows[start:end, 0:6] = RadioMap[:, 0:6].detach().cpu().numpy()
    rows[start:end, 6] = value.squeeze(1).detach().cpu().numpy()
    rows[start:end, 7] = RadioMap[:, 9].detach().cpu().numpy()
    rows[start:end, 8] = RadioMap[:, 12].detach().cpu().numpy()


def _make_ground_truth_rows(RadioMap_all):
    rows = np.zeros([RadioMap_all.shape[0], 10])
    rows[:, 0:6] = RadioMap_all[:, 0:6]
    rows[:, 6] = RadioMap_all[:, 7]
    rows[:, 7] = RadioMap_all[:, 9]
    rows[:, 8] = RadioMap_all[:, 12]
    return rows


def load_scatter_net(scatter_checkpoint_path=None, save_prefix='model_ref/MIMO_Scatter_FV', device=None):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if scatter_checkpoint_path is None:
        scatter_checkpoint_path = _find_latest_scatter_checkpoint(save_prefix)
    if scatter_checkpoint_path is None:
        raise FileNotFoundError(f'No scatter checkpoint found for prefix: {save_prefix}')
    scatter_checkpoint_path = _resolve_local_path(scatter_checkpoint_path)
    if not os.path.exists(scatter_checkpoint_path):
        raise FileNotFoundError(f'Cannot find scatter_checkpoint_path: {scatter_checkpoint_path}')

    net = RefNet_Scattering_Sim().to(device)
    checkpoint = torch.load(scatter_checkpoint_path, map_location=device)
    net.load_state_dict(_unwrap_state_dict(checkpoint), strict=True)
    net.eval()
    return net, scatter_checkpoint_path


def perf_scatter_fv_block(
        scatter_checkpoint_path=None,
        scatter_save_prefix='model_ref/MIMO_Scatter_FV',
        block_checkpoint_path=None,
        model_type='dense_m',
        pretrain_path=None,
        height_pretrain_path=None,
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        export_dir='model_ref/scatter_data',
        test_result_mat=None,
        train_result_mat=None,
        output_dir='model_ref/scatter_out',
        output_mat=None,
        phase='test',
        batch_size=100,
        tx_idx=None,
        beam_idx=None,
        clip_threshold=-130.0,
        overwrite_export=False,
        train_fraction=0.3,
        train_seed=1,
        height_mask_mode='legacy',
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        block_layout='simple4',
        theta_init_source='manual',
        theta_random_seed=None,
        show=False,
        device=None):
    """Evaluate the scatter network on saved FV-block predictions.

    The FV prediction data is generated first if the expected train/test mat
    files are missing. RSS values are not clipped.
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    block_layout = _normalize_block_layout_for_export(block_layout)

    os.makedirs(output_dir, exist_ok=True)
    if output_mat is None:
        layout_suffix = '' if block_layout == 'manual9' else f'_{block_layout}'
        output_mat = f'ReRadioMapScatter_FV_Block{layout_suffix}.mat'

    print("*************************************")
    print(device, "is available")
    print("block layout:", block_layout)
    print("*************************************")

    train_result_mat, test_result_mat, export_metrics = prepare_fv_scatter_data(
        block_checkpoint_path=block_checkpoint_path,
        model_type=model_type,
        pretrain_path=pretrain_path,
        height_pretrain_path=height_pretrain_path,
        data_path=data_path,
        export_dir=export_dir,
        train_result_mat=train_result_mat,
        test_result_mat=test_result_mat,
        overwrite_export=overwrite_export,
        train_fraction=train_fraction,
        train_seed=train_seed,
        batch_size=batch_size,
        height_mask_mode=height_mask_mode,
        use_soft_reflection_mask=use_soft_reflection_mask,
        reflection_mask_slope=reflection_mask_slope,
        block_layout=block_layout,
        theta_init_source=theta_init_source,
        theta_random_seed=theta_random_seed,
        device=device,
    )

    if phase == 'train':
        result_mat = train_result_mat
    elif phase == 'test':
        result_mat = test_result_mat
    else:
        raise ValueError("phase must be either 'train' or 'test'.")

    dataset = SavedScatterDataset(result_mat)
    scatter_net, scatter_checkpoint_path = load_scatter_net(
        scatter_checkpoint_path=scatter_checkpoint_path,
        save_prefix=scatter_save_prefix,
        device=device,
    )

    criterion_l1 = nn.L1Loss(reduction='sum').to(device)
    criterion_mse = nn.MSELoss(reduction='sum').to(device)

    data_len = len(dataset)
    RSS_pre = np.zeros([data_len, 10])
    RSS_scatter = np.zeros([data_len, 10])
    RSS = _make_ground_truth_rows(dataset.RadioMap)

    running_l1 = 0.0
    running_mse = 0.0
    running_base_l1 = 0.0
    running_base_mse = 0.0
    running_l1_clip = 0.0
    running_mse_clip = 0.0
    running_base_l1_clip = 0.0
    running_base_mse_clip = 0.0
    running_len = 0
    start = 0

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for idx, data in enumerate(loader, 0):
            RadioMap, RadioMap_rss, RadioMap_ref, Scatter_gate, S_HeiMaps, RotAngle, Transl, Scalr = data

            HMatrix = RadioMap[:, 7].unsqueeze(1).to(device)
            Radio_rss = RadioMap_rss[:, 6].unsqueeze(1).to(device)
            Radio_ref = RadioMap_ref[:, 6].unsqueeze(1).to(device)
            isLos = RadioMap_rss[:, 9].unsqueeze(1).to(device)

            pre_rss, scatter_rss = scatter_net(
                Radio_rss,
                Radio_ref,
                S_HeiMaps.to(device),
                RotAngle.to(device),
                Transl.to(device),
                Scalr.to(device),
                Scatter_gate.to(device),
                isLos,
            )

            batch_len = HMatrix.shape[0]
            end = start + batch_len
            _fill_rows(RSS_pre, start, end, RadioMap, pre_rss)
            _fill_rows(RSS_scatter, start, end, RadioMap, scatter_rss)
            start = end

            running_l1 += criterion_l1(pre_rss, HMatrix).item()
            running_mse += criterion_mse(pre_rss, HMatrix).item()
            running_base_l1 += criterion_l1(Radio_rss, HMatrix).item()
            running_base_mse += criterion_mse(Radio_rss, HMatrix).item()
            if clip_threshold is not None:
                pre_clip = torch.clamp(pre_rss, min=clip_threshold)
                base_clip = torch.clamp(Radio_rss, min=clip_threshold)
                target_clip = torch.clamp(HMatrix, min=clip_threshold)
                running_l1_clip += criterion_l1(pre_clip, target_clip).item()
                running_mse_clip += criterion_mse(pre_clip, target_clip).item()
                running_base_l1_clip += criterion_l1(base_clip, target_clip).item()
                running_base_mse_clip += criterion_mse(base_clip, target_clip).item()
            running_len += batch_len

            if idx % 20 == 0:
                message = (
                    'idx: %d, scatter MAE: %.5f, scatter RMSE: %.5f, FV MAE: %.5f, FV RMSE: %.5f'
                    % (
                        idx,
                        running_l1 / running_len,
                        np.sqrt(running_mse / running_len),
                        running_base_l1 / running_len,
                        np.sqrt(running_base_mse / running_len),
                    )
                )
                if clip_threshold is not None:
                    message += (
                        ', scatter clip@%.1f MAE: %.5f, scatter clip@%.1f RMSE: %.5f'
                        % (
                            clip_threshold,
                            running_l1_clip / running_len,
                            clip_threshold,
                            np.sqrt(running_mse_clip / running_len),
                        )
                    )
                print(message)

    mae = running_l1 / running_len
    rmse = float(np.sqrt(running_mse / running_len))
    base_mae = running_base_l1 / running_len
    base_rmse = float(np.sqrt(running_base_mse / running_len))
    mae_clip = running_l1_clip / running_len if clip_threshold is not None else np.nan
    rmse_clip = float(np.sqrt(running_mse_clip / running_len)) if clip_threshold is not None else np.nan
    base_mae_clip = running_base_l1_clip / running_len if clip_threshold is not None else np.nan
    base_rmse_clip = float(np.sqrt(running_base_mse_clip / running_len)) if clip_threshold is not None else np.nan

    output_mat_path = os.path.join(output_dir, output_mat)
    savemat(output_mat_path, mdict={
        'RSS_pre': RSS_pre,
        'RSS': RSS,
        'RSS_base': dataset.RadioMap_rss,
        'RSS_ref': dataset.RadioMap_ref,
        'RSS_scatter': RSS_scatter,
        'RadioMap': dataset.RadioMap,
        'ScatterCheckpoint': scatter_checkpoint_path,
        'FVResultMat': result_mat,
        'BlockLayout': block_layout,
        'MAE': mae,
        'RMSE': rmse,
        'Base_MAE': base_mae,
        'Base_RMSE': base_rmse,
        'ClipThreshold': clip_threshold if clip_threshold is not None else np.nan,
        'MAE_clip': mae_clip,
        'RMSE_clip': rmse_clip,
        'Base_MAE_clip': base_mae_clip,
        'Base_RMSE_clip': base_rmse_clip,
        'ExportMetrics': str(export_metrics),
    })

    radio_fig_path = save_radio_map_figure(RSS_pre, RSS, output_dir, tx_idx=tx_idx, beam_idx=beam_idx, show=show)

    metrics = {
        'mae': mae,
        'rmse': rmse,
        'base_mae': base_mae,
        'base_rmse': base_rmse,
        'clip_threshold': clip_threshold,
        'mae_clip': mae_clip,
        'rmse_clip': rmse_clip,
        'base_mae_clip': base_mae_clip,
        'base_rmse_clip': base_rmse_clip,
        'mat_path': output_mat_path,
        'radio_fig_path': radio_fig_path,
        'scatter_checkpoint_path': scatter_checkpoint_path,
        'fv_result_mat': result_mat,
        'block_layout': block_layout,
    }

    print('ALL, scatter MAE: %.5f' % metrics['mae'])
    print('ALL, scatter RMSE: %.5f' % metrics['rmse'])
    print('ALL, FV MAE: %.5f' % metrics['base_mae'])
    print('ALL, FV RMSE: %.5f' % metrics['base_rmse'])
    if clip_threshold is not None:
        print('ALL, scatter clipped MAE: %.5f' % metrics['mae_clip'])
        print('ALL, scatter clipped RMSE: %.5f' % metrics['rmse_clip'])
        print('ALL, FV clipped MAE: %.5f' % metrics['base_mae_clip'])
        print('ALL, FV clipped RMSE: %.5f' % metrics['base_rmse_clip'])
    print('Saved:', output_mat_path)
    print('Saved:', radio_fig_path)

    return metrics


if __name__ == '__main__':
    perf_scatter_fv_block()
