from ModelConv import RssNet_Dense_block, RssNet_Dense_m_block
from DealDataSet import LargeDataset_Los
from TrainModel_LOS_Block import (
    build_manual_height_block_config,
    load_pretrained_block_weights,
    normalize_height_block_layout,
)
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import savemat
import os


def load_rssnet_dense_block(
        block_checkpoint_path=None,
        model_type='dense_m',
        init_height_value=1.0,
        block_layout='manual9',
        device=None):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    model_type = model_type.lower()
    if model_type in ('dense_m', 'm'):
        model_cls = RssNet_Dense_m_block
    elif model_type == 'dense':
        model_cls = RssNet_Dense_block
    else:
        raise ValueError("model_type must be one of: 'dense', 'dense_m', 'm'.")

    block_layout = normalize_height_block_layout(block_layout)
    block_id_map, init_height = build_manual_height_block_config(
        init_height_value=init_height_value,
        block_layout=block_layout,
    )
    model = model_cls(
        block_id_map=block_id_map.to(device),
        init_height=init_height.to(device),
    ).to(device)
    print("height block layout:", block_layout, "num_blocks:", model.num_blocks)

    if block_checkpoint_path is not None:
        load_pretrained_block_weights(model, block_checkpoint_path, device)

    model.eval()
    return model


def _fill_output_arrays(RSS_pre, RSS_los, RSS, start, end,
                        Locs, HMatrix, pre_rss, rss_los, BeamIdx, TXIdx, isLos):
    RSS_pre[start:end, 0:6] = Locs.cpu().numpy()
    RSS_los[start:end, 0:6] = Locs.cpu().numpy()
    RSS[start:end, 0:6] = Locs.cpu().numpy()

    RSS_pre[start:end, 6] = pre_rss.squeeze(1).cpu().numpy()
    RSS_los[start:end, 6] = rss_los.squeeze(1).cpu().numpy()
    RSS[start:end, 6] = HMatrix.squeeze(1).cpu().numpy()

    RSS_pre[start:end, 7] = BeamIdx.squeeze(1).cpu().numpy()
    RSS_los[start:end, 7] = BeamIdx.squeeze(1).cpu().numpy()
    RSS[start:end, 7] = BeamIdx.squeeze(1).cpu().numpy()

    RSS_pre[start:end, 8] = TXIdx.squeeze(1).cpu().numpy()
    RSS_los[start:end, 8] = TXIdx.squeeze(1).cpu().numpy()
    RSS[start:end, 8] = TXIdx.squeeze(1).cpu().numpy()

    RSS_pre[start:end, 9] = isLos.squeeze(1).cpu().numpy()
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

    path = os.path.join(output_dir, f'los_radio_map_tx{tx_idx}_beam{beam_idx}.png')
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)

    return path


def save_height_map_figure(model, output_dir, show=False):
    with torch.no_grad():
        height_map = model.expand_height_map()

    height = height_map.detach().cpu().numpy()[0, 0]
    height_display = height

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(height_display.T, origin='lower', cmap='viridis', vmin=0, vmax=1)
    ax.set_title('LOS Block Height Map')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Height')
    fig.tight_layout()

    path = os.path.join(output_dir, 'los_block_height_map.png')
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)

    return path


def perf_los_block(
        block_checkpoint_path='models/MIMO_Mnet_Dense_LOS_block_simple4_100.pth',
        model_type='dense_m',
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        output_dir='model_los',
        output_mat='ReRadioMapLos_block.mat',
        batch_size=50,
        tx_idx=None,
        beam_idx=None,
        clip_threshold=-130.0,
        init_height_value=1.0,
        # block_layout='manual9',
        block_layout='simple4',
        show=False,
        device=None):
    """Evaluate a block-shared LOS model on the LargeDataset_Los test split."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    os.makedirs(output_dir, exist_ok=True)

    print("*************************************")
    print(device, "is available")
    print("*************************************")

    dataset = LargeDataset_Los(file_path=data_path, fraction=1, phase='test')
    model = load_rssnet_dense_block(
        block_checkpoint_path=block_checkpoint_path,
        model_type=model_type,
        init_height_value=init_height_value,
        block_layout=block_layout,
        device=device,
    )

    criterion_l1 = nn.L1Loss(reduction='sum').to(device)
    criterion_mse = nn.MSELoss(reduction='sum').to(device)

    data_len = dataset.__len__()
    RSS_pre = np.zeros([data_len, 10])
    RSS_los = np.zeros([data_len, 10])
    RSS = np.zeros([data_len, 9])

    running_l1 = 0.0
    running_mse = 0.0
    running_l1_clip = 0.0
    running_mse_clip = 0.0
    running_len = 0

    with torch.no_grad():
        loader_tr = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        start = 0
        for idx, data in enumerate(loader_tr, 0):
            RadioMap, RX_shift_angle, Height_map_LOS = data

            HMatrix = RadioMap[:, 7].unsqueeze(1).to(device)
            Locs = RadioMap[:, :6].to(device)
            Dist = RadioMap[:, 6].unsqueeze(1).to(device)
            BeamAngle = RadioMap[:, 8].unsqueeze(1).to(device)
            BeamWidth = RadioMap[:, 10].unsqueeze(1).to(device)
            BeamIdx = RadioMap[:, 9].unsqueeze(1)
            TXIdx = RadioMap[:, 12].unsqueeze(1)

            RX_shift_angle = RX_shift_angle.to(device)
            Height_map_LOS = Height_map_LOS.to(device)

            pre_rss, rss_los, isLos = model(Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth, Los=0)

            running_l1 += criterion_l1(pre_rss, HMatrix).item()
            running_mse += criterion_mse(pre_rss, HMatrix).item()

            if clip_threshold is not None:
                pre_clip = torch.clamp(pre_rss, min=clip_threshold)
                target_clip = torch.clamp(HMatrix, min=clip_threshold)
                running_l1_clip += criterion_l1(pre_clip, target_clip).item()
                running_mse_clip += criterion_mse(pre_clip, target_clip).item()

            end = start + HMatrix.shape[0]
            _fill_output_arrays(
                RSS_pre, RSS_los, RSS, start, end,
                Locs, HMatrix, pre_rss, rss_los, BeamIdx, TXIdx, isLos,
            )
            start = end
            running_len += HMatrix.shape[0]

            if idx % 20 == 0:
                message = (
                    'idx: %d, MAE: %.5f, RMSE: %.5f'
                    % (idx, running_l1 / running_len, np.sqrt(running_mse / running_len))
                )
                if clip_threshold is not None:
                    message += (
                        ', clipped MAE: %.5f, clipped RMSE: %.5f'
                        % (
                            running_l1_clip / running_len,
                            np.sqrt(running_mse_clip / running_len),
                        )
                    )
                print(message)

    with torch.no_grad():
        obs_map = model.expand_height_map()

    output_mat_path = os.path.join(output_dir, output_mat)
    savemat(output_mat_path, mdict={
        'RSS_pre': RSS_pre,
        'RSS': RSS,
        'RSS_los': RSS_los,
        'ObsMapH': obs_map.detach().cpu().numpy()[0, 0],
        'BlockIdMap': model.block_id_map.detach().cpu().numpy()[0, 0],
        'HeightBlocks': model.height_blocks.detach().cpu().numpy(),
        'FreeHeightMap': model.free_height_map.detach().cpu().numpy()[0, 0],
        'BlockLayout': block_layout,
        'MAE': running_l1 / running_len,
        'RMSE': float(np.sqrt(running_mse / running_len)),
        'ClipThreshold': clip_threshold if clip_threshold is not None else np.nan,
        'MAE_clip': running_l1_clip / running_len if clip_threshold is not None else np.nan,
        'RMSE_clip': float(np.sqrt(running_mse_clip / running_len)) if clip_threshold is not None else np.nan,
    })

    radio_fig_path = save_radio_map_figure(RSS_pre, RSS, output_dir, tx_idx=tx_idx, beam_idx=beam_idx, show=show)
    height_fig_path = save_height_map_figure(model, output_dir, show=show)

    metrics = {
        'mae': running_l1 / running_len,
        'rmse': float(np.sqrt(running_mse / running_len)),
        'mat_path': output_mat_path,
        'radio_fig_path': radio_fig_path,
        'height_fig_path': height_fig_path,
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

    return metrics


if __name__ == '__main__':
    perf_los_block()
