from ModelConv import RssNet_Dense, RssNet_Dense_m, RefNet_Dense_block, RefNet_Dense_m_block
from DealDataSet import LargeDataset, Gen_Beam_with_idx, Gen_obs_angle_with_idx
from TrainModel_FV_Block import (
    build_reflection_height_mask,
    copy_pretrained_los_weights,
    load_los_height_map,
    make_grid_tensors,
)
from TrainModel_FV_Block_Plus import build_plus_block_config, normalize_plus_block_layout
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import savemat
import os


def _unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        return checkpoint['state_dict']
    return checkpoint


def _looks_like_ref_block_checkpoint(state_dict):
    return isinstance(state_dict, dict) and any(
        key in state_dict
        for key in ('theta_blocks', 'alpha_r')
    )


def _resolve_local_path(file_path):
    if file_path is None or os.path.isabs(file_path):
        return file_path
    if os.path.exists(file_path):
        return file_path
    local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_path)
    if os.path.exists(local_path):
        return local_path
    return file_path


def load_refnet_dense_block(
        block_checkpoint_path=None,
        model_type='dense',
        pretrain_path=None,
        height_pretrain_path=None,
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        block_layout='manual9',
        theta_init_source='manual',
        theta_random_seed=None,
        device=None):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_type = model_type.lower()
    if model_type in ('dense_m', 'm'):
        ref_model_cls = RefNet_Dense_m_block
        default_los_model_cls = RssNet_Dense_m
        default_los_pretrain_path = './models/MNet_Dense_LOS_Map_03_2950.pth'
    elif model_type == 'dense':
        ref_model_cls = RefNet_Dense_block
        default_los_model_cls = RssNet_Dense
        default_los_pretrain_path = './models/MIMO_MTX_All_Dense_540.pth'
    else:
        raise ValueError("model_type must be one of: 'dense', 'dense_m', 'm'.")

    if pretrain_path is not None:
        pretrain_path = _resolve_local_path(pretrain_path)
        if not os.path.exists(pretrain_path):
            raise FileNotFoundError(f"Cannot find pretrain_path: {pretrain_path}")
        pretrain_checkpoint = torch.load(pretrain_path, map_location=device)
        pretrain_state_dict = _unwrap_state_dict(pretrain_checkpoint)
        if _looks_like_ref_block_checkpoint(pretrain_state_dict):
            block_checkpoint_path = pretrain_path
            pretrain_path = None
        else:
            pretrain_path = pretrain_checkpoint

    if pretrain_path is None and block_checkpoint_path is None:
        resolved_default_los_pretrain_path = _resolve_local_path(default_los_pretrain_path)
        if os.path.exists(resolved_default_los_pretrain_path):
            pretrain_path = resolved_default_los_pretrain_path
        else:
            print("default LOS pretrain not found; continue without loading:", default_los_pretrain_path)

    block_layout = normalize_plus_block_layout(block_layout)
    block_id_map, init_theta, init_height = build_plus_block_config(
        random_theta=(theta_init_source == 'random'),
        theta_seed=theta_random_seed,
        block_layout=block_layout,
    )
    if theta_init_source not in ('manual', 'random'):
        raise ValueError("theta_init_source must be either 'manual' or 'random' in Perf_FV_Block.py.")
    rnet = ref_model_cls(
        block_id_map=block_id_map.to(device),
        init_theta=init_theta.to(device),
        init_height=init_height.to(device),
        use_soft_reflection_mask=use_soft_reflection_mask,
        reflection_mask_slope=reflection_mask_slope,
    ).to(device)
    print("block layout:", block_layout, "num_blocks:", rnet.num_blocks)

    if pretrain_path:
        lnet = default_los_model_cls().to(device)
        if isinstance(pretrain_path, dict):
            los_state_dict = _unwrap_state_dict(pretrain_path)
        else:
            los_state_dict = _unwrap_state_dict(torch.load(pretrain_path, map_location=device))
        lnet.load_state_dict(los_state_dict)
        height_map = None
        if height_pretrain_path is not None:
            height_map = load_los_height_map(_resolve_local_path(height_pretrain_path), device=device)
        copy_pretrained_los_weights(rnet, lnet, freeze=True, height_map=height_map)

    if block_checkpoint_path is not None:
        block_checkpoint_path = _resolve_local_path(block_checkpoint_path)
        if not os.path.exists(block_checkpoint_path):
            raise FileNotFoundError(f"Cannot find block_checkpoint_path: {block_checkpoint_path}")
        checkpoint = torch.load(block_checkpoint_path, map_location=device)
        state_dict = _unwrap_state_dict(checkpoint)
        if 'height_logits' in state_dict and 'height_blocks' not in state_dict:
            state_dict['height_blocks'] = torch.sigmoid(state_dict.pop('height_logits'))
        rnet.load_state_dict(state_dict, strict=False)

    rnet.eval()
    return rnet


def _fill_output_arrays(RSS_pre, RSS_ref, RSS_los, RSS, start, end,
                        Locs, HMatrix, pre_rss, pre_ref, pre_los, BeamIdx, TXIdx, isLos):
    RSS_pre[start:end, 0:6] = Locs.cpu().numpy()
    RSS_ref[start:end, 0:6] = Locs.cpu().numpy()
    RSS_los[start:end, 0:6] = Locs.cpu().numpy()
    RSS[start:end, 0:6] = Locs.cpu().numpy()

    RSS_pre[start:end, 6] = pre_rss.squeeze(1).cpu().numpy()
    RSS_ref[start:end, 6] = pre_ref.squeeze(1).cpu().numpy()
    RSS_los[start:end, 6] = pre_los.squeeze(1).cpu().numpy()
    RSS[start:end, 6] = HMatrix.squeeze(1).cpu().numpy()

    RSS_pre[start:end, 7] = BeamIdx.squeeze(1).cpu().numpy()
    RSS_ref[start:end, 7] = BeamIdx.squeeze(1).cpu().numpy()
    RSS_los[start:end, 7] = BeamIdx.squeeze(1).cpu().numpy()
    RSS[start:end, 7] = BeamIdx.squeeze(1).cpu().numpy()

    RSS_pre[start:end, 8] = TXIdx.squeeze(1).cpu().numpy()
    RSS_ref[start:end, 8] = TXIdx.squeeze(1).cpu().numpy()
    RSS_los[start:end, 8] = TXIdx.squeeze(1).cpu().numpy()
    RSS[start:end, 8] = TXIdx.squeeze(1).cpu().numpy()

    RSS_pre[start:end, 9] = isLos.squeeze(1).cpu().numpy()
    RSS_ref[start:end, 9] = isLos.squeeze(1).cpu().numpy()
    RSS_los[start:end, 9] = isLos.squeeze(1).cpu().numpy()


def _radio_rows_to_grid(rows, tx_idx=None, beam_idx=None, map_size=(64, 64)):
    if tx_idx is None:
        tx_idx = int(rows[0, 8])
    if beam_idx is None:
        beam_idx = int(rows[0, 7])

    selected = rows[(rows[:, 8] == tx_idx) & (rows[:, 7] == beam_idx)]
    grid = np.full(map_size, np.nan)
    for row in selected:
        x = int(round(row[0]))
        y = int(round(row[1]))
        if 0 <= x < map_size[0] and 0 <= y < map_size[1]:
            grid[x, y] = row[6]

    return grid, tx_idx, beam_idx


def save_radio_map_figure(RSS_pre, RSS, output_dir, tx_idx=None, beam_idx=None, show=False):
    pred_grid, tx_idx, beam_idx = _radio_rows_to_grid(RSS_pre, tx_idx=tx_idx, beam_idx=beam_idx)
    true_grid, _, _ = _radio_rows_to_grid(RSS, tx_idx=tx_idx, beam_idx=beam_idx)
    err_grid = np.abs(pred_grid - true_grid)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [
        (true_grid, 'Ground truth', 'Gain (dB)', 'viridis'),
        (pred_grid, 'Predicted', 'Gain (dB)', 'viridis'),
        (err_grid, 'Absolute error', 'Error (dB)', 'magma'),
    ]
    for ax, (grid, title, colorbar_label, cmap) in zip(axes, panels):
        im = ax.imshow(grid.T, origin='lower', cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(colorbar_label)

    fig.suptitle(f'TX {tx_idx}, Beam {beam_idx}')
    fig.tight_layout()

    path = os.path.join(output_dir, f'radio_map_tx{tx_idx}_beam{beam_idx}.png')
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)

    return path


def save_environment_figures(rnet, output_dir, show=False):
    with torch.no_grad():
        height_map, theta_map = rnet.expand_environment()

    height = height_map.detach().cpu().numpy()[0, 0]
    theta = theta_map.detach().cpu().numpy()[0, 0]
    mask = rnet.block_mask.detach().cpu().numpy()[0, 0] > 0

    height_display = height
    theta_display = np.where(mask, theta, np.nan)

    height_fig, height_ax = plt.subplots(figsize=(5, 5))
    im = height_ax.imshow(height_display.T, origin='lower', cmap='viridis', vmin=0, vmax=1)
    height_ax.set_title('Block Height Map')
    height_ax.set_xlabel('x')
    height_ax.set_ylabel('y')
    cbar = height_fig.colorbar(im, ax=height_ax, fraction=0.046, pad=0.04)
    cbar.set_label('Height')
    height_fig.tight_layout()
    height_path = os.path.join(output_dir, 'block_height_map.png')
    height_fig.savefig(height_path, dpi=200)
    if show:
        plt.show()
    plt.close(height_fig)

    theta_fig, theta_ax = plt.subplots(figsize=(5, 5))
    im = theta_ax.imshow(theta_display.T, origin='lower', cmap='hsv', vmin=0, vmax=2 * np.pi)
    theta_ax.set_title('Block Orientation Map')
    theta_ax.set_xlabel('x')
    theta_ax.set_ylabel('y')
    cbar = theta_fig.colorbar(im, ax=theta_ax, fraction=0.046, pad=0.04)
    cbar.set_label('Angle (rad)')

    ys, xs = np.where(mask.T)
    if len(xs) > 0:
        sample = np.arange(len(xs))[::max(1, len(xs) // 120)]
        qx = xs[sample]
        qy = ys[sample]
        qtheta = theta[qx, qy]
        theta_ax.quiver(qx, qy, np.cos(qtheta), np.sin(qtheta), color='black', scale=35, width=0.004)

    theta_fig.tight_layout()
    theta_path = os.path.join(output_dir, 'block_orientation_map.png')
    theta_fig.savefig(theta_path, dpi=200)
    if show:
        plt.show()
    plt.close(theta_fig)

    return height_path, theta_path


def pref_block(
        block_checkpoint_path='model_ref/MIMO_MTX_ref_m_block_plus_simple4_24.pth',
        model_type='dense_m',
        pretrain_path=None,
        height_pretrain_path=None,
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        output_dir='model_ref/ref_out',
        output_mat=None,
        batch_size=100,
        tx_idx=None,
        beam_idx=None,
        clip_threshold=-130,
        height_mask_mode='legacy',
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        # block_layout='manual9',
        block_layout='simple4',
        theta_init_source='manual',
        theta_random_seed=None,
        show=False,
        device=None):
    """Predict radio maps with RefNet_Dense_block on the TX4/TX6 test set.

    The dataset intentionally matches the requested setting:
    LargeDataset(file_path='DataSet/Data_MIMO_MTX_S1.mat', fraction=1, phase='test').
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    block_layout = normalize_plus_block_layout(block_layout)

    os.makedirs(output_dir, exist_ok=True)
    if output_mat is None:
        layout_suffix = '' if block_layout == 'manual9' else f'_{block_layout}'
        output_mat = (
            f'ReRadioMapRef_m_block{layout_suffix}.mat'
            if model_type.lower() in ('dense_m', 'm')
            else f'ReRadioMapRef_block{layout_suffix}.mat'
        )

    print("*************************************")
    print(device, "is available")
    print("*************************************")

    DataSet = LargeDataset(file_path=data_path, fraction=1, phase='test')
    rnet = load_refnet_dense_block(
        block_checkpoint_path=block_checkpoint_path,
        model_type=model_type,
        pretrain_path=pretrain_path,
        height_pretrain_path=height_pretrain_path,
        use_soft_reflection_mask=use_soft_reflection_mask,
        reflection_mask_slope=reflection_mask_slope,
        block_layout=block_layout,
        theta_init_source=theta_init_source,
        theta_random_seed=theta_random_seed,
        device=device,
    )

    criterion_l1 = nn.L1Loss(reduction='sum').to(device)
    criterion_mse = nn.MSELoss(reduction='sum').to(device)

    data_len = DataSet.__len__()
    RSS_pre = np.zeros([data_len, 10])
    RSS_ref = np.zeros([data_len, 10])
    RSS_los = np.zeros([data_len, 10])
    RSS = np.zeros([data_len, 9])

    map_xx, map_yy = make_grid_tensors(device)
    height_map_mask = build_reflection_height_mask(DataSet.Map, rnet, device, mode=height_mask_mode)

    running_l1 = 0.0
    running_mse = 0.0
    running_l1_clip = 0.0
    running_mse_clip = 0.0
    running_len = 0

    with torch.no_grad():
        loader_tr = DataLoader(DataSet, batch_size=batch_size, shuffle=False)
        start = 0
        for idx, data in enumerate(loader_tr, 0):
            RadioMap, RX_shift_angle, Height_map_LOS, intercept_Cond_b1, intercept_Cond_b2 = data

            tx_beam_masking = DataSet.TX_Beam_masking_filter
            tx_beam_angle_vec = DataSet.TX_beam_angle_vector
            angle_map_for_obs = DataSet.AngleMap_for_obs

            BeamIdx = RadioMap[:, 9].unsqueeze(1)
            TXIdx = RadioMap[:, 12].unsqueeze(1)

            TXBeam, _ = Gen_Beam_with_idx(tx_beam_masking, tx_beam_angle_vec, TXIdx, BeamIdx, [64, 64])
            Obs_Angle = Gen_obs_angle_with_idx(angle_map_for_obs, TXIdx, [64, 64])

            HMatrix = RadioMap[:, 7].unsqueeze(1).to(device)
            Locs = RadioMap[:, :6].to(device)
            Dist = RadioMap[:, 6].unsqueeze(1).to(device)
            BeamAngle = RadioMap[:, 8].unsqueeze(1).to(device)
            BeamWidth = RadioMap[:, 10].unsqueeze(1).to(device)

            RX_shift_angle = RX_shift_angle.to(device)
            Height_map_LOS = Height_map_LOS.to(device)
            intercept_Cond_b1 = intercept_Cond_b1.to(device)
            intercept_Cond_b2 = intercept_Cond_b2.to(device)
            TXBeam = torch.tensor(TXBeam).float().to(device)
            Obs_Angle = torch.tensor(Obs_Angle).float().to(device)

            pre_rss, pre_dir, pre_ref, theta_map, isLos = rnet(
                Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth,
                Locs, TXBeam, intercept_Cond_b1, intercept_Cond_b2,
                map_xx, map_yy, height_map_mask, Obs_Angle, div=1,
            )

            running_l1 += criterion_l1(pre_rss, HMatrix).item()
            running_mse += criterion_mse(pre_rss, HMatrix).item()

            if clip_threshold is not None:
                pre_clip = torch.clamp(pre_rss, min=clip_threshold)
                target_clip = torch.clamp(HMatrix, min=clip_threshold)
                running_l1_clip += criterion_l1(pre_clip, target_clip).item()
                running_mse_clip += criterion_mse(pre_clip, target_clip).item()

            end = start + HMatrix.shape[0]
            _fill_output_arrays(
                RSS_pre, RSS_ref, RSS_los, RSS, start, end,
                Locs, HMatrix, pre_rss, pre_ref, pre_dir, BeamIdx, TXIdx, isLos,
            )
            start = end
            running_len += HMatrix.shape[0]

            if idx % 20 == 0:
                print(
                    'idx: %d, MAE: %.5f, RMSE: %.5f' %
                    (idx, running_l1 / running_len, np.sqrt(running_mse / running_len))
                )

    with torch.no_grad():
        obs_map, theta_map = rnet.expand_environment()

    output_mat_path = os.path.join(output_dir, output_mat)
    savemat(output_mat_path, mdict={
        'RSS_pre': RSS_pre,
        'RSS': RSS,
        'RSS_ref': RSS_ref,
        'RSS_los': RSS_los,
        'ObsMapH': obs_map.detach().cpu().numpy()[0, 0],
        'RefMapH': theta_map.detach().cpu().numpy()[0, 0],
        'BlockIdMap': rnet.block_id_map.detach().cpu().numpy()[0, 0],
        'HeightBlocks': rnet.height_blocks.detach().cpu().numpy(),
        'FreeHeightMap': rnet.free_height_map.detach().cpu().numpy()[0, 0],
        'ThetaBlocks': rnet.theta_blocks.detach().cpu().numpy(),
        'BlockLayout': block_layout,
    })

    radio_fig_path = save_radio_map_figure(RSS_pre, RSS, output_dir, tx_idx=tx_idx, beam_idx=beam_idx, show=show)
    height_fig_path, theta_fig_path = save_environment_figures(rnet, output_dir, show=show)

    metrics = {
        'mae': running_l1 / running_len,
        'rmse': float(np.sqrt(running_mse / running_len)),
        'mat_path': output_mat_path,
        'radio_fig_path': radio_fig_path,
        'height_fig_path': height_fig_path,
        'theta_fig_path': theta_fig_path,
        'block_layout': block_layout,
    }
    if clip_threshold is not None:
        metrics['clip_threshold'] = clip_threshold
        metrics['mae_clip'] = running_l1_clip / running_len
        metrics['rmse_clip'] = float(np.sqrt(running_mse_clip / running_len))

    print('ALL, MAE: %.5f' % metrics['mae'])
    print('ALL, RMSE: %.5f' % metrics['rmse'])
    if clip_threshold is not None:
        print('ALL, clipped MAE: %.5f' % metrics['mae_clip'])
        print('ALL, clipped RMSE: %.5f' % metrics['rmse_clip'])
    print('Saved:', output_mat_path)
    print('Saved:', radio_fig_path)
    print('Saved:', height_fig_path)
    print('Saved:', theta_fig_path)

    return metrics


if __name__ == '__main__':
    pref_block()
