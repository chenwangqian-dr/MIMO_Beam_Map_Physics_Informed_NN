from DealDataSet import Gen_Beam_with_idx, Gen_obs_angle_with_idx
try:
    from DealDataSet_Scatter import LargeDataset_Sactter as LargeDatasetScatter
except ImportError:
    from DealDataSet_Scatter import LargeDataset_Scatter_Train as LargeDatasetScatter
from ModelConv import RefNet_Scattering_Sim
from Perf_FV_Block import load_refnet_dense_block
from TrainModel_FV_Block import build_reflection_height_mask, make_grid_tensors
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import loadmat, savemat, whosmat


def _normalize_block_layout_for_export(block_layout):
    block_layout = 'manual9' if block_layout is None else str(block_layout).lower()
    if block_layout in ('default', 'manual', 'manual9', 'block9', '9'):
        return 'manual9'
    if block_layout in ('simple4', 'compact4', 'block4', 'merged4', '4'):
        return 'simple4'
    return block_layout


def _default_export_mat_path(output_dir, phase, block_layout='manual9'):
    block_layout = _normalize_block_layout_for_export(block_layout)
    layout_suffix = '' if block_layout == 'manual9' else f'_{block_layout}'
    return os.path.join(output_dir, f'ReRadioMap_FV{layout_suffix}_{phase}.mat')


def _phase_txs(phase):
    if phase == 'train':
        return {1, 3, 5, 7, 9}
    if phase == 'test':
        return {4, 6}
    raise ValueError("phase must be either 'train' or 'test'.")


def _to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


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


def _looks_like_scatter_checkpoint(state_dict):
    if not isinstance(state_dict, dict):
        return False
    return any(key.startswith('spatial_cnn.') for key in state_dict) and any(
        key.startswith('scatter_output.') for key in state_dict
    )


def _try_resolve_scatter_pretrain(pretrain_path, scatter_pretrain_path, device):
    pretrain_path = _resolve_local_path(pretrain_path)
    scatter_pretrain_path = _resolve_local_path(scatter_pretrain_path)
    if scatter_pretrain_path is not None or pretrain_path is None or not isinstance(pretrain_path, str):
        return pretrain_path, scatter_pretrain_path
    if not os.path.exists(pretrain_path):
        return pretrain_path, scatter_pretrain_path

    checkpoint = torch.load(pretrain_path, map_location=device)
    state_dict = _unwrap_state_dict(checkpoint)
    if _looks_like_scatter_checkpoint(state_dict):
        print('use pretrain_path as scatter_pretrain_path:', pretrain_path)
        return None, pretrain_path
    return pretrain_path, scatter_pretrain_path


def _load_scatter_pretrain(scatter_net, scatter_pretrain_path, device):
    if scatter_pretrain_path is None:
        return
    scatter_pretrain_path = _resolve_local_path(scatter_pretrain_path)
    if not os.path.exists(scatter_pretrain_path):
        print('scatter pretrain not found; continue without loading:', scatter_pretrain_path)
        return
    checkpoint = torch.load(scatter_pretrain_path, map_location=device)
    state_dict = _unwrap_state_dict(checkpoint)
    if not _looks_like_scatter_checkpoint(state_dict):
        raise RuntimeError(f'Not a RefNet_Scattering_Sim checkpoint: {scatter_pretrain_path}')
    scatter_net.load_state_dict(state_dict, strict=True)
    print('loaded scatter pretrain:', scatter_pretrain_path)


def _as_tuple(value):
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def _mat_shapes(path):
    return {name: shape for name, shape, _ in whosmat(path)}


def _mat_string(value):
    value = np.asarray(value)
    if value.size == 0:
        return ''
    return ''.join(str(item) for item in value.reshape(-1)).strip()


def _mat_has_valid_scatter_data(path, phase, block_layout=None, verbose=True):
    if not os.path.exists(path):
        if verbose:
            print('scatter data mat not found:', path)
        return False

    required = (
        'RadioMap',
        'RadioMap_rss',
        'RadioMap_ref',
        'Scatter_gate',
        'S_HeiMaps',
        'RotAngle',
        'Transl',
        'Scalr',
        'ObsMapH',
    )
    try:
        shapes = _mat_shapes(path)
    except Exception as exc:
        if verbose:
            print('scatter data mat cannot be inspected:', path, exc)
        return False

    missing = [name for name in required if name not in shapes]
    if missing:
        if verbose:
            print('scatter data mat missing fields:', path, missing)
        return False

    row_count = shapes['RadioMap'][0]
    if row_count <= 0:
        if verbose:
            print('scatter data mat has no rows:', path)
        return False

    for name in required:
        if shapes[name][0] != row_count and name != 'ObsMapH':
            if verbose:
                print('scatter data mat row mismatch:', path, name, shapes[name][0], row_count)
            return False

    try:
        data = loadmat(path, variable_names=('RadioMap', 'RadioMap_rss', 'RadioMap_ref'))
    except Exception as exc:
        if verbose:
            print('scatter data mat cannot load key arrays:', path, exc)
        return False

    expected_layout = _normalize_block_layout_for_export(block_layout)
    if expected_layout != 'manual9':
        try:
            layout_data = loadmat(path, variable_names=('BlockLayout',))
        except Exception as exc:
            if verbose:
                print('scatter data mat cannot load block layout:', path, exc)
            return False
        if 'BlockLayout' not in layout_data:
            if verbose:
                print('scatter data mat missing block layout:', path)
            return False
        actual_layout = _normalize_block_layout_for_export(_mat_string(layout_data['BlockLayout']))
        if actual_layout != expected_layout:
            if verbose:
                print('scatter data mat block layout mismatch:', path, actual_layout, '!=', expected_layout)
            return False

    radio_map = data['RadioMap']
    allowed_txs = _phase_txs(phase)
    present_txs = set(radio_map[:, 12].astype(int).tolist())
    unexpected_txs = present_txs - allowed_txs
    if unexpected_txs:
        if verbose:
            print('scatter data mat has unexpected TX ids:', path, sorted(unexpected_txs))
        return False

    for name in ('RadioMap_rss', 'RadioMap_ref'):
        value = data[name]
        if value.shape[0] != row_count or value.shape[1] < 9:
            if verbose:
                print('scatter data mat has invalid prediction shape:', path, name, value.shape)
            return False
        if not np.allclose(value[:, 0:6], radio_map[:, 0:6], atol=1e-6, rtol=0):
            if verbose:
                print('scatter data mat prediction locs are not aligned:', path, name)
            return False
        if not np.allclose(value[:, 7], radio_map[:, 9], atol=1e-6, rtol=0):
            if verbose:
                print('scatter data mat prediction beam ids are not aligned:', path, name)
            return False
        if not np.allclose(value[:, 8], radio_map[:, 12], atol=1e-6, rtol=0):
            if verbose:
                print('scatter data mat prediction TX ids are not aligned:', path, name)
            return False

    return True


def _fill_prediction_rows(output, start, end, Locs, HMatrix, pre_rss, pre_ref, pre_los, BeamIdx, TXIdx, isLos):
    locs_np = Locs.detach().cpu().numpy()
    beam_np = BeamIdx.squeeze(1).detach().cpu().numpy()
    tx_np = TXIdx.squeeze(1).detach().cpu().numpy()
    is_los_np = isLos.squeeze(1).detach().cpu().numpy()

    for name, value in (
            ('RadioMap_rss', pre_rss),
            ('RadioMap_ref', pre_ref),
            ('RadioMap_los', pre_los),
            ('RadioMap_gt', HMatrix)):
        output[name][start:end, 0:6] = locs_np
        output[name][start:end, 6] = value.squeeze(1).detach().cpu().numpy()
        output[name][start:end, 7] = beam_np
        output[name][start:end, 8] = tx_np
        output[name][start:end, 9] = is_los_np


def _export_one_phase(
        rnet,
        data_path,
        phase,
        output_path,
        fraction,
        seed,
        batch_size,
        height_mask_mode,
        obs_map_np,
        theta_map_np,
        block_layout,
        device):
    dataset = LargeDatasetScatter(
        file_path=data_path,
        fraction=fraction,
        seed=seed,
        phase=phase,
    )

    data_len = len(dataset)
    output = {
        'RadioMap_rss': np.zeros([data_len, 10]),
        'RadioMap_ref': np.zeros([data_len, 10]),
        'RadioMap_los': np.zeros([data_len, 10]),
        'RadioMap_gt': np.zeros([data_len, 10]),
    }

    criterion_l1 = nn.L1Loss(reduction='sum').to(device)
    criterion_mse = nn.MSELoss(reduction='sum').to(device)
    map_xx, map_yy = make_grid_tensors(device)
    height_map_mask = build_reflection_height_mask(dataset.Map, rnet, device, mode=height_mask_mode)

    running_l1 = 0.0
    running_mse = 0.0
    running_len = 0
    start = 0

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for idx, data in enumerate(loader, 0):
            RadioMap, RX_shift_angle, Height_map_LOS, intercept_Cond_b1, intercept_Cond_b2 = data[:5]

            BeamIdx = RadioMap[:, 9].unsqueeze(1)
            TXIdx = RadioMap[:, 12].unsqueeze(1)
            TXBeam, _ = Gen_Beam_with_idx(
                dataset.TX_Beam_masking_filter,
                dataset.TX_beam_angle_vector,
                TXIdx,
                BeamIdx,
                [64, 64],
            )
            Obs_Angle = Gen_obs_angle_with_idx(dataset.AngleMap_for_obs, TXIdx, [64, 64])

            HMatrix = RadioMap[:, 7].unsqueeze(1).to(device)
            Locs = RadioMap[:, :6].to(device)
            Dist = RadioMap[:, 6].unsqueeze(1).to(device)
            BeamAngle = RadioMap[:, 8].unsqueeze(1).to(device)
            BeamWidth = RadioMap[:, 10].unsqueeze(1).to(device)

            pre_rss, pre_los, pre_ref, _, isLos = rnet(
                Dist,
                RX_shift_angle.to(device),
                Height_map_LOS.to(device),
                BeamAngle,
                BeamWidth,
                Locs,
                torch.tensor(TXBeam).float().to(device),
                intercept_Cond_b1.to(device),
                intercept_Cond_b2.to(device),
                map_xx,
                map_yy,
                height_map_mask,
                torch.tensor(Obs_Angle).float().to(device),
                div=1,
            )

            batch_len = HMatrix.shape[0]
            end = start + batch_len
            _fill_prediction_rows(
                output,
                start,
                end,
                Locs,
                HMatrix,
                pre_rss,
                pre_ref,
                pre_los,
                BeamIdx,
                TXIdx,
                isLos,
            )
            start = end

            running_l1 += criterion_l1(pre_rss, HMatrix).item()
            running_mse += criterion_mse(pre_rss, HMatrix).item()
            running_len += batch_len
            if idx % 20 == 0:
                print(
                    'export %s idx: %d, MAE: %.5f, RMSE: %.5f'
                    % (phase, idx, running_l1 / running_len, np.sqrt(running_mse / running_len))
                )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    savemat(output_path, mdict={
        'RadioMap': dataset.RadioMap,
        'RadioMap_rss': output['RadioMap_rss'],
        'RadioMap_ref': output['RadioMap_ref'],
        'RadioMap_los': output['RadioMap_los'],
        'RadioMap_gt': output['RadioMap_gt'],
        'Scatter_gate': _to_numpy(dataset.Scatter_gate),
        'S_HeiMaps': _to_numpy(dataset.S_HeiMaps),
        'RotAngle': _to_numpy(dataset.RotAngle),
        'Transl': _to_numpy(dataset.Transl),
        'Scalr': _to_numpy(dataset.Scalr),
        'ObsMapH': obs_map_np,
        'RefMapH': theta_map_np,
        'BlockLayout': block_layout,
        'MAE': running_l1 / running_len,
        'RMSE': float(np.sqrt(running_mse / running_len)),
        'Fraction': fraction,
        'Seed': seed,
        'RSS_pre': output['RadioMap_rss'],
        'RSS_ref': output['RadioMap_ref'],
        'RSS_los': output['RadioMap_los'],
        'RSS': output['RadioMap_gt'],
    })

    print('saved scatter data:', output_path, 'rows:', data_len)
    return {
        'mat_path': output_path,
        'num_rows': data_len,
        'mae': running_l1 / running_len,
        'rmse': float(np.sqrt(running_mse / running_len)),
        'block_layout': block_layout,
    }


def export_fv_predictions_for_scatter(
        block_checkpoint_path=None,
        model_type='dense_m',
        pretrain_path=None,
        height_pretrain_path=None,
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        output_dir='model_ref/scatter_data',
        train_output_path=None,
        test_output_path=None,
        train_fraction=0.3,
        train_seed=1,
        phases=('train', 'test'),
        batch_size=100,
        height_mask_mode='legacy',
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        block_layout='manual9',
        theta_init_source='manual',
        theta_random_seed=None,
        overwrite=False,
        device=None):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    block_layout = _normalize_block_layout_for_export(block_layout)

    os.makedirs(output_dir, exist_ok=True)
    phases = _as_tuple(phases)
    paths = {
        'train': train_output_path or _default_export_mat_path(output_dir, 'train', block_layout=block_layout),
        'test': test_output_path or _default_export_mat_path(output_dir, 'test', block_layout=block_layout),
    }

    pending = []
    metrics = {}
    for phase in phases:
        if phase not in ('train', 'test'):
            raise ValueError("phases entries must be 'train' or 'test'.")
        path = paths[phase]
        if not overwrite and _mat_has_valid_scatter_data(path, phase, block_layout=block_layout):
            print('use existing scatter data mat:', path)
            metrics[phase] = {'mat_path': path, 'reused': True}
        else:
            pending.append(phase)

    if not pending:
        return paths, metrics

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
    rnet.eval()

    with torch.no_grad():
        obs_map, theta_map = rnet.expand_environment()
    obs_map_np = obs_map.detach().cpu().numpy()[0, 0]
    theta_map_np = theta_map.detach().cpu().numpy()[0, 0]

    for phase in pending:
        fraction = train_fraction if phase == 'train' else 1
        seed = train_seed if phase == 'train' else 1
        metrics[phase] = _export_one_phase(
            rnet,
            data_path,
            phase,
            paths[phase],
            fraction,
            seed,
            batch_size,
            height_mask_mode,
            obs_map_np,
            theta_map_np,
            block_layout,
            device,
        )

    return paths, metrics


def prepare_fv_scatter_data(
        block_checkpoint_path=None,
        model_type='dense_m',
        pretrain_path=None,
        height_pretrain_path=None,
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        export_dir='model_ref/scatter_data',
        train_result_mat=None,
        test_result_mat=None,
        overwrite_export=False,
        train_fraction=0.3,
        train_seed=1,
        batch_size=100,
        height_mask_mode='legacy',
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        block_layout='manual9',
        theta_init_source='manual',
        theta_random_seed=None,
        device=None):
    block_layout = _normalize_block_layout_for_export(block_layout)
    if train_result_mat is None:
        train_result_mat = _default_export_mat_path(export_dir, 'train', block_layout=block_layout)
    if test_result_mat is None:
        test_result_mat = _default_export_mat_path(export_dir, 'test', block_layout=block_layout)

    phases = []
    if overwrite_export or not _mat_has_valid_scatter_data(train_result_mat, 'train', block_layout=block_layout):
        phases.append('train')
    else:
        print('use saved train scatter data:', train_result_mat)

    if overwrite_export or not _mat_has_valid_scatter_data(test_result_mat, 'test', block_layout=block_layout):
        phases.append('test')
    else:
        print('use saved test scatter data:', test_result_mat)

    export_metrics = {}
    if phases:
        _, export_metrics = export_fv_predictions_for_scatter(
            block_checkpoint_path=block_checkpoint_path,
            model_type=model_type,
            pretrain_path=pretrain_path,
            height_pretrain_path=height_pretrain_path,
            data_path=data_path,
            output_dir=export_dir,
            train_output_path=train_result_mat,
            test_output_path=test_result_mat,
            train_fraction=train_fraction,
            train_seed=train_seed,
            phases=tuple(phases),
            batch_size=batch_size,
            height_mask_mode=height_mask_mode,
            use_soft_reflection_mask=use_soft_reflection_mask,
            reflection_mask_slope=reflection_mask_slope,
            block_layout=block_layout,
            theta_init_source=theta_init_source,
            theta_random_seed=theta_random_seed,
            overwrite=overwrite_export,
            device=device,
        )
    else:
        print('all scatter data mats are ready; skip FV export.')

    if not _mat_has_valid_scatter_data(train_result_mat, 'train', block_layout=block_layout):
        raise FileNotFoundError(f'usable train scatter data is not available: {train_result_mat}')
    if not _mat_has_valid_scatter_data(test_result_mat, 'test', block_layout=block_layout):
        raise FileNotFoundError(f'usable test scatter data is not available: {test_result_mat}')

    return train_result_mat, test_result_mat, export_metrics


class SavedScatterDataset(Dataset):
    def __init__(self, mat_path):
        data = loadmat(mat_path)
        required = ('RadioMap', 'RadioMap_rss', 'RadioMap_ref', 'Scatter_gate', 'S_HeiMaps', 'RotAngle', 'Transl', 'Scalr')
        missing = [name for name in required if name not in data]
        if missing:
            raise KeyError(f'{mat_path} missing fields: {missing}')

        self.RadioMap = data['RadioMap']
        self.RadioMap_rss = data['RadioMap_rss']
        self.RadioMap_ref = data['RadioMap_ref']
        self.Scatter_gate = data['Scatter_gate']
        self.S_HeiMaps = data['S_HeiMaps']
        self.RotAngle = data['RotAngle']
        self.Transl = data['Transl']
        self.Scalr = data['Scalr']
        self.ObsMapH = np.squeeze(data['ObsMapH']) if 'ObsMapH' in data else None

    def __len__(self):
        return self.RadioMap.shape[0]

    def __getitem__(self, index):
        return (
            torch.tensor(self.RadioMap[index]).float(),
            torch.tensor(self.RadioMap_rss[index]).float(),
            torch.tensor(self.RadioMap_ref[index]).float(),
            torch.tensor(self.Scatter_gate[index]).float(),
            torch.tensor(self.S_HeiMaps[index]).float(),
            torch.tensor(self.RotAngle[index]).float(),
            torch.tensor(self.Transl[index]).float(),
            torch.tensor(self.Scalr[index]).float(),
        )


def _init_scatter_height(scatter_net, height_map, device):
    if height_map is None:
        return
    height_map = np.squeeze(height_map)
    if height_map.shape != (64, 64):
        raise ValueError(f'ObsMapH must be 64x64 after squeeze, got {height_map.shape}.')
    scatter_net.obs_map.data.copy_(torch.tensor(height_map, device=device).float().view(1, 1, 64, 64))
    scatter_net.obs_map.requires_grad = False


def _focused_rss_loss(
        pred,
        target,
        mode='band_weighted_mse',
        threshold=-130.0,
        low_weight=0.05,
        high_threshold=-110.0,
        mid_weight=1.0,
        high_weight=0.5):
    if mode == 'mse':
        return torch.mean((pred - target).pow(2))

    if mode == 'band_weighted_mse':
        weight = torch.where(
            target <= threshold,
            torch.full_like(target, low_weight),
            torch.where(
                target <= high_threshold,
                torch.full_like(target, mid_weight),
                torch.full_like(target, high_weight),
            ),
        )
        return torch.sum(weight * (pred - target).pow(2)) / (torch.sum(weight) + 1e-8)

    if mode == 'weighted_mse':
        weight = torch.where(
            target > threshold,
            torch.ones_like(target),
            torch.full_like(target, low_weight),
        )
        return torch.sum(weight * (pred - target).pow(2)) / (torch.sum(weight) + 1e-8)

    if mode == 'focus_clip':
        pred_clip = torch.clamp(pred, min=threshold)
        target_clip = torch.clamp(target, min=threshold)
        return torch.mean((pred_clip - target_clip).pow(2))

    raise ValueError("scatter_loss_mode must be one of: 'band_weighted_mse', 'focus_clip', 'weighted_mse', 'mse'.")


def _relative_link_angle(source_xy, target_xy):
    """Angle convention used by gen_main_side_mask_with_loc."""
    dx = target_xy[:, 0:1] - source_xy[:, 0:1]
    dy = target_xy[:, 1:2] - source_xy[:, 1:2]
    return torch.atan2(torch.abs(dx), dy)


def _angle_close(angle, target, tolerance):
    return torch.abs(angle - target) <= tolerance


def _axis_no_scatter_mask(RadioMap, angle_tolerance=1e-4):
    rx_xy = RadioMap[:, 0:2]
    tx_xy = RadioMap[:, 3:5]

    tx_to_rx_angle = _relative_link_angle(tx_xy, rx_xy)
    rx_to_tx_angle = _relative_link_angle(rx_xy, tx_xy)

    rx_on_tx_zero = _angle_close(tx_to_rx_angle, 0.0, angle_tolerance)
    rx_on_tx_pi = _angle_close(tx_to_rx_angle, np.pi, angle_tolerance)
    tx_on_rx_zero = _angle_close(rx_to_tx_angle, 0.0, angle_tolerance)
    return (rx_on_tx_zero | rx_on_tx_pi | tx_on_rx_zero).float()


def _masked_mean(values, mask):
    return torch.sum(values * mask) / (torch.sum(mask) + 1e-8)


def train_scatter_from_fv(
        block_checkpoint_path='model_ref/MIMO_MTX_ref_m_block_plus_simple4_24.pth',
        model_type='dense_m',
        pretrain_path=None,
        scatter_pretrain_path=None,
        height_pretrain_path=None,
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        export_dir='model_ref/scatter_data',
        train_result_mat=None,
        test_result_mat=None,
        export_first=True,
        overwrite_export=False,
        scatter_fraction=0.3,
        scatter_seed=1,
        epochs=2000,
        batch_size=100,
        lr=1e-4,
        scheduler_gamma=0.94,
        scheduler_step=100,
        save_every=25,
        save_last=True,
        save_prefix='model_ref/MIMO_Scatter_FV',
        scatter_limit_penalty_weight=10.0,
        scatter_abs_limit=5.0,
        scatter_limit_ref_threshold=-120.0,
        no_axis_scatter_penalty_weight=1.0,
        no_axis_scatter_angle_tol=1e-4,
        start_epoch=0,
        height_mask_mode='legacy',
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        block_layout='simple4',
        theta_init_source='manual',
        theta_random_seed=None,
        device=None):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    block_layout = _normalize_block_layout_for_export(block_layout)

    print("*************************************")
    print(device, "is available")
    print("block layout:", block_layout)
    print("*************************************")

    pretrain_path, scatter_pretrain_path = _try_resolve_scatter_pretrain(
        pretrain_path,
        scatter_pretrain_path,
        device,
    )

    if export_first:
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
            train_fraction=scatter_fraction,
            train_seed=scatter_seed,
            batch_size=batch_size,
            height_mask_mode=height_mask_mode,
            use_soft_reflection_mask=use_soft_reflection_mask,
            reflection_mask_slope=reflection_mask_slope,
            block_layout=block_layout,
            theta_init_source=theta_init_source,
            theta_random_seed=theta_random_seed,
            device=device,
        )
    else:
        export_metrics = {}
        if train_result_mat is None:
            train_result_mat = _default_export_mat_path(export_dir, 'train', block_layout=block_layout)
        if test_result_mat is None:
            test_result_mat = _default_export_mat_path(export_dir, 'test', block_layout=block_layout)
        if not _mat_has_valid_scatter_data(train_result_mat, 'train', block_layout=block_layout):
            raise FileNotFoundError(f'usable train scatter data is not available: {train_result_mat}')
        if not _mat_has_valid_scatter_data(test_result_mat, 'test', block_layout=block_layout):
            raise FileNotFoundError(f'usable test scatter data is not available: {test_result_mat}')

    dataset = SavedScatterDataset(train_result_mat)
    scatter_net = RefNet_Scattering_Sim().to(device)
    _load_scatter_pretrain(scatter_net, scatter_pretrain_path, device)
    _init_scatter_height(scatter_net, dataset.ObsMapH, device)

    criterion = nn.MSELoss().to(device)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, scatter_net.parameters()), lr=lr)
    scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)

    save_dir = os.path.dirname(save_prefix)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    history = []
    last_epoch = None
    for epoch in range(start_epoch, epochs):
        last_epoch = epoch
        scatter_net.train()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_penalty = 0.0
        epoch_len = 0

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

            rss_loss = criterion(HMatrix, pre_rss)

            # Scattering 小于 reflection
            scatter_limit_mask = torch.where(
                Radio_ref <= scatter_limit_ref_threshold,
                torch.zeros_like(Radio_ref),
                torch.ones_like(Radio_ref),
            )
            scatter_limit_penalty = _masked_mean(
                torch.relu(torch.abs(scatter_rss) - scatter_abs_limit),
                scatter_limit_mask,
            )

            no_axis_scatter_mask = _axis_no_scatter_mask(
                RadioMap.to(device),
                angle_tolerance=no_axis_scatter_angle_tol,
            )
            no_axis_scatter_penalty = _masked_mean(
                scatter_rss.pow(2),
                no_axis_scatter_mask,
            )

            loss = (
                rss_loss
                + scatter_limit_penalty_weight * scatter_limit_penalty
                + no_axis_scatter_penalty_weight * no_axis_scatter_penalty
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_len = HMatrix.shape[0]
            epoch_loss += loss.item() * batch_len
            epoch_mse += rss_loss.item() * batch_len
            epoch_penalty += (
                scatter_limit_penalty_weight * scatter_limit_penalty.item()
                + no_axis_scatter_penalty_weight * no_axis_scatter_penalty.item()
            ) * batch_len
            epoch_len += batch_len

            if idx % 50 == 0:
                print(
                    "epoch:", epoch,
                    "idx:", idx,
                    "loss:", loss.item(),
                    "rss_mse:", rss_loss.item(),
                    "scatter_limit_pen:", scatter_limit_penalty.item(),
                    "axis_no_scatter_pen:", no_axis_scatter_penalty.item(),
                    "axis_no_scatter_ratio:", no_axis_scatter_mask.mean().item(),
                    "lr:", scheduler.get_last_lr(),
                )

        history.append({
            'epoch': epoch,
            'loss': epoch_loss / epoch_len,
            'mse': epoch_mse / epoch_len,
            'penalty': epoch_penalty / epoch_len,
        })

        if save_every and epoch % save_every == 0:
            checkpoint_path = f'{save_prefix}_{epoch}.pth'
            torch.save(scatter_net.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
            print('saved scatter checkpoint:', checkpoint_path)

        if scheduler_step and ((epoch + 1) % scheduler_step == 0) and epoch > 10:
            scheduler.step()

    if save_last and last_epoch is not None:
        checkpoint_path = f'{save_prefix}_{last_epoch}.pth'
        torch.save(scatter_net.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
        print('saved final scatter checkpoint:', checkpoint_path)

    loss_path = f'{save_prefix}_loss.mat'
    savemat(loss_path, mdict={
        'history': np.array([[h['epoch'], h['loss'], h['mse'], h['penalty']] for h in history]),
        'train_result_mat': train_result_mat,
        'test_result_mat': test_result_mat,
        'scatter_pretrain_path': scatter_pretrain_path if scatter_pretrain_path is not None else '',
        'start_epoch': start_epoch,
        'block_layout': block_layout,
        'scatter_limit_penalty_weight': scatter_limit_penalty_weight,
        'scatter_abs_limit': scatter_abs_limit,
        'scatter_limit_ref_threshold': scatter_limit_ref_threshold,
        'no_axis_scatter_penalty_weight': no_axis_scatter_penalty_weight,
        'no_axis_scatter_angle_tol': no_axis_scatter_angle_tol,
    })
    print('saved scatter loss:', loss_path)

    return scatter_net, history, {
        'train_result_mat': train_result_mat,
        'test_result_mat': test_result_mat,
        'export_metrics': export_metrics,
        'loss_path': loss_path,
        'block_layout': block_layout,
    }


if __name__ == '__main__':
    train_scatter_from_fv()
