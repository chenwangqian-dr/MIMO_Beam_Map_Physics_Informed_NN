from ModelConv import RssNet_Dense, RssNet_Dense_m, RefNet_Dense_block, RefNet_Dense_m_block
from DealDataSet import LargeDataset, Gen_Beam_with_idx, Gen_obs_angle_with_idx, gen_main_side_mask_with_loc
from TrainModel_FV_Block import (
    build_manual_block_config,
    build_reflection_height_mask,
    copy_pretrained_los_weights,
    estimate_block_theta_from_citymap,
    load_los_height_map,
    make_grid_tensors,
    _direct_los_rss,
    _compute_block_batch_loss,
)
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import loadmat


PLUS_BLOCK_LAYOUT_ALIASES = {
    'default': 'manual9',
    'manual': 'manual9',
    'manual9': 'manual9',
    'block9': 'manual9',
    '9': 'manual9',
    'simple4': 'simple4',
    'compact4': 'simple4',
    'block4': 'simple4',
    'merged4': 'simple4',
    '4': 'simple4',
}


def normalize_plus_block_layout(block_layout='manual9'):
    block_layout = 'manual9' if block_layout is None else str(block_layout).lower()
    if block_layout not in PLUS_BLOCK_LAYOUT_ALIASES:
        raise ValueError(
            "block_layout must be one of: "
            "'default'/'manual9' or 'simple4'/'compact4'/'block4'."
        )
    return PLUS_BLOCK_LAYOUT_ALIASES[block_layout]


def _circular_mean_torch(values):
    return torch.remainder(torch.atan2(torch.sin(values).mean(), torch.cos(values).mean()), 2 * np.pi)


def build_plus_block_config(random_theta=False, theta_seed=None, block_layout='manual9'):
    """Build FV block config for block_plus.

    manual9 is exactly the original TrainModel_FV_Block layout.
    simple4 merges original ids 0-3, 4, 5-7, and 8 into four trainable blocks.
    """
    block_layout = normalize_plus_block_layout(block_layout)
    if block_layout == 'manual9':
        return build_manual_block_config(random_theta=random_theta, theta_seed=theta_seed)

    old_block_id_map, old_theta, old_height = build_manual_block_config(random_theta=False)
    new_block_id_map = -torch.ones_like(old_block_id_map)
    block_groups = ((0, 1, 2, 3), (4,), (5, 6, 7), (8,))

    init_theta = []
    init_height = []
    for new_block_idx, old_block_ids in enumerate(block_groups):
        mask = torch.zeros_like(old_block_id_map, dtype=torch.bool)
        for old_block_idx in old_block_ids:
            mask |= old_block_id_map == old_block_idx
        new_block_id_map[mask] = new_block_idx

        theta_values = old_theta[list(old_block_ids)]
        height_values = old_height[list(old_block_ids)]
        init_theta.append(_circular_mean_torch(theta_values))
        init_height.append(height_values.mean())

    init_theta = torch.stack(init_theta).float()
    init_height = torch.stack(init_height).float()

    if random_theta:
        rng = np.random.default_rng(theta_seed)
        init_theta = torch.tensor(rng.uniform(0.0, 2 * np.pi, size=len(block_groups))).float()

    return new_block_id_map, init_theta, init_height


def _resolve_los_data_path(file_path):
    if os.path.exists(file_path):
        return file_path
    alt_path = os.path.join('..', 'NN_LOS', 'DataSet', os.path.basename(file_path))
    if os.path.exists(alt_path):
        return alt_path
    raise FileNotFoundError(
        f"Cannot find LOS data file: {file_path}. Also checked: {alt_path}"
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


def _unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        return checkpoint['state_dict']
    return checkpoint


def _extract_obs_map(checkpoint):
    if isinstance(checkpoint, dict) and 'obs_map' in checkpoint:
        return checkpoint['obs_map']
    state_dict = _unwrap_state_dict(checkpoint)
    if isinstance(state_dict, dict) and 'obs_map' in state_dict:
        return state_dict['obs_map']
    return None


def _load_compatible_state_dict(model, state_dict):
    current_state = model.state_dict()
    compatible_state = {
        key: value
        for key, value in state_dict.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    model.load_state_dict(compatible_state, strict=False)
    return len(compatible_state)


class LargeDataset_LLos_BlockPlus(Dataset):
    def __init__(self, file_path, fraction=0.1, seed=1, phase='train'):
        file_path = _resolve_los_data_path(file_path)
        all_data = loadmat(file_path)
        rows = all_data['RadioMap_Beam_All'].copy()
        self.Map = all_data['CityMap_Mask']

        # Same LOS-only TX split used by NN_LOS/DealDataSet.py.
        keep = (
            (rows[:, 12] == 3)
            | (rows[:, 12] == 5)
            | (rows[:, 12] == 6)
            | (rows[:, 12] == 8)
            | (rows[:, 12] == 9)
            | (rows[:, 12] == 10)
        )
        rows = rows[keep, :]

        rows[:, 0] = rows[:, 0] / 10 - 1
        rows[:, 1] = rows[:, 1] / 10 - 1
        rows[:, 2] = rows[:, 2] / 50
        rows[:, 3] = rows[:, 3] / 10 - 1
        rows[:, 4] = rows[:, 4] / 10 - 1
        rows[:, 5] = rows[:, 5] / 50

        if fraction is None:
            fraction = 1
        if fraction >= 1:
            fraction = 1
        if fraction <= 0:
            raise ValueError('los_fraction must be positive.')

        np.random.seed(seed)
        rand_index = np.random.choice(rows.shape[0], rows.shape[0], replace=False)
        if fraction < 1:
            rows = rows[rand_index[0:int(fraction * rows.shape[0])], :]

        self.RadioMap = rows
        self.RX_beam_mask, self.RX_shift_beam_angle = gen_main_side_mask_with_loc(self.RadioMap)

    def __len__(self):
        return self.RadioMap.shape[0]

    def __getitem__(self, index):
        return torch.tensor(self.RadioMap[index]).float(), torch.tensor(self.RX_shift_beam_angle[index]).float()


def _set_los_network_trainable(rnet, trainable):
    for module in (rnet.gain_pattern, rnet.los_mapping, rnet.nlos_mapping):
        for param in module.parameters():
            param.requires_grad = trainable


def _set_environment_trainable(rnet, trainable):
    rnet.theta_blocks.requires_grad = trainable
    rnet.height_blocks.requires_grad = trainable
    rnet.free_height_map.requires_grad = trainable
    rnet.alpha_r.requires_grad = trainable


def _build_ref_optimizer(rnet, theta_lr, height_lr, free_height_lr, alpha_lr):
    params = [
        {'params': [rnet.theta_blocks], 'lr': theta_lr},
        {'params': [rnet.height_blocks], 'lr': height_lr},
        {'params': [rnet.free_height_map], 'lr': free_height_lr},
        {'params': [rnet.alpha_r], 'lr': alpha_lr},
    ]
    return optim.Adam(params)


def _build_los_optimizer(rnet, los_lr):
    params = []
    params.extend(rnet.gain_pattern.parameters())
    params.extend(rnet.los_mapping.parameters())
    params.extend(rnet.nlos_mapping.parameters())
    return optim.Adam(params, lr=los_lr)


def _prepare_fv_batch(dataset, data, device):
    RadioMap, RX_shift_angle, Height_map_LOS, intercept_Cond_b1, intercept_Cond_b2 = data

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

    return {
        'HMatrix': RadioMap[:, 7].unsqueeze(1).to(device),
        'Locs': RadioMap[:, :6].to(device),
        'Dist': RadioMap[:, 6].unsqueeze(1).to(device),
        'BeamAngle': RadioMap[:, 8].unsqueeze(1).to(device),
        'BeamWidth': RadioMap[:, 10].unsqueeze(1).to(device),
        'RX_shift_angle': RX_shift_angle.to(device),
        'Height_map_LOS': Height_map_LOS.to(device),
        'intercept_Cond_b1': intercept_Cond_b1.to(device),
        'intercept_Cond_b2': intercept_Cond_b2.to(device),
        'TXBeam': torch.tensor(TXBeam).float().to(device),
        'Obs_Angle': torch.tensor(Obs_Angle).float().to(device),
    }


def _train_reflection_batch(
        rnet,
        optimizer,
        criterion,
        batch,
        map_xx,
        map_yy,
        height_map_mask,
        cutoff_value,
        use_blocked_cutoff,
        loss_kwargs):
    _set_los_network_trainable(rnet, False)
    _set_environment_trainable(rnet, True)

    loss, pre_rss, pre_dir, pre_ref, theta_map, isLos, loss_metrics = _compute_block_batch_loss(
        rnet,
        criterion,
        batch['HMatrix'],
        batch['Dist'],
        batch['RX_shift_angle'],
        batch['Height_map_LOS'],
        batch['BeamAngle'],
        batch['BeamWidth'],
        batch['Locs'],
        batch['TXBeam'],
        batch['intercept_Cond_b1'],
        batch['intercept_Cond_b2'],
        map_xx,
        map_yy,
        height_map_mask,
        batch['Obs_Angle'],
        cutoff_value,
        use_blocked_cutoff,
        **loss_kwargs,
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    rnet.clamp_environment_parameters()

    return loss, pre_rss, pre_dir, pre_ref, theta_map, isLos, loss_metrics


def _train_los_batch(
        rnet,
        optimizer,
        criterion,
        batch,
        map_xx,
        map_yy,
        height_map_mask,
        los_blocked_value=-130.0):
    _set_environment_trainable(rnet, False)
    _set_los_network_trainable(rnet, True)

    pre_rss, pre_dir, pre_ref, theta_map, isLos = rnet(
        batch['Dist'],
        batch['RX_shift_angle'],
        batch['Height_map_LOS'],
        batch['BeamAngle'],
        batch['BeamWidth'],
        batch['Locs'],
        batch['TXBeam'],
        batch['intercept_Cond_b1'],
        batch['intercept_Cond_b2'],
        map_xx,
        map_yy,
        height_map_mask,
        batch['Obs_Angle'],
        div=0,
    )

    target = batch['HMatrix'].clone()
    # blocked = isLos[:, 0] > 0
    # target[blocked, :] = los_blocked_value

    loss = criterion(pre_rss, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    _set_los_network_trainable(rnet, False)
    _set_environment_trainable(rnet, True)
    return loss, pre_rss, pre_dir, theta_map, isLos


def _prepare_los_only_batch(data, device):
    RadioMap, RX_shift_angle = data

    return {
        'HMatrix': RadioMap[:, 7].unsqueeze(1).to(device),
        'Dist': RadioMap[:, 6].unsqueeze(1).to(device),
        'BeamAngle': RadioMap[:, 8].unsqueeze(1).to(device),
        'RX_shift_angle': RX_shift_angle.to(device),
    }


def _train_los_only_dataset_batch(rnet, optimizer, criterion, batch):
    _set_environment_trainable(rnet, False)
    _set_los_network_trainable(rnet, True)

    pre_rss = _direct_los_rss(
        rnet,
        batch['Dist'],
        batch['RX_shift_angle'],
        batch['BeamAngle'],
    )
    loss = criterion(pre_rss, batch['HMatrix'])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    _set_los_network_trainable(rnet, False)
    _set_environment_trainable(rnet, True)
    return loss


def train_refnet_dense_block_plus(
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        los_data_path='DataSet/Data_MIMO_MTX_LOS.mat',
        model_type='dense_m',
        pretrain_path=None,
        height_pretrain_path=None,
        set_block_height_to_max=True,
        block_height_max_value=1.0,
        obs_modes=('obs1', 'obs2'),
        fraction=0.3,
        los_fraction=0.1,
        epochs=51,
        batch_size=100,
        theta_lr=1e-4,
        height_lr=1e-4,
        free_height_lr=1e-4,
        alpha_lr=1e-4,
        los_lr=1e-4,
        scheduler_gamma=0.94,
        scheduler_step=20,
        save_every=2,
        save_prefix=None,
        cutoff_value=-130,
        use_blocked_cutoff=False,
        loss_mode='hybrid',
        block_label_margin=8.0,
        block_rss_upper=-130.0,
        los_reg_weight=1.0,
        block_reg_weight=0.001,
        block_cls_weight=0.5,
        block_margin_weight=0.01,
        blocked_label_source='rss_gap',
        blocked_islos_threshold=0.5,
        reg_loss_type='smooth_l1',
        los_start_epoch=0,
        los_idx_every=5,
        los_blocked_value=-130.0,
        train_los_branch=True,
        train_los_only_dataset=True,
        height_mask_mode='legacy',
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        # block_layout='manual9',
        block_layout='simple4',
        theta_init_source='citymap',
        theta_random_seed=5,
        theta_truncation=np.pi / 6,
        device=None):
    """Train block reflection plus intermittent LOS fine-tuning.

    Reflection batches update only environment parameters:
    theta_blocks, height_blocks, free_height_map, and alpha_r.

    LOS batches update only gain_pattern, los_mapping, and nlos_mapping.
    During LOS training the environment is frozen, including both height and
    angle parameters.
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("*************************************")
    print(device, "is available")
    print("*************************************")

    if isinstance(obs_modes, str):
        obs_modes = (obs_modes,)

    model_type = model_type.lower()
    block_layout = normalize_plus_block_layout(block_layout)
    if model_type in ('dense_m', 'm'):
        ref_model_cls = RefNet_Dense_m_block
        los_model_cls = RssNet_Dense_m
        default_pretrain_path = './models/MNet_Dense_LOS_Map_03_2950.pth'
        default_save_prefix = 'model_ref/MIMO_MTX_ref_m_block_plus'
    elif model_type == 'dense':
        ref_model_cls = RefNet_Dense_block
        los_model_cls = RssNet_Dense
        default_pretrain_path = './models/MIMO_MTX_All_Dense_540.pth'
        default_save_prefix = 'model_ref/MIMO_MTX_ref_block_plus'
    else:
        raise ValueError("model_type must be one of: 'dense', 'dense_m', 'm'.")

    if pretrain_path is None:
        resolved_default_pretrain_path = _resolve_local_path(default_pretrain_path)
        if os.path.exists(resolved_default_pretrain_path):
            pretrain_path = resolved_default_pretrain_path
        else:
            print("default LOS pretrain not found; continue without loading:", default_pretrain_path)
            pretrain_path = None
    else:
        pretrain_path = _resolve_local_path(pretrain_path)
        if not os.path.exists(pretrain_path):
            raise FileNotFoundError(f"Cannot find pretrain_path: {pretrain_path}")
    if save_prefix is None and block_layout != 'manual9':
        default_save_prefix = f'{default_save_prefix}_{block_layout}'
    if save_prefix is None:
        save_prefix = default_save_prefix

    datasets = [
        (obs_mode, LargeDataset(file_path=data_path, fraction=fraction, phase='train', obs=obs_mode))
        for obs_mode in obs_modes
    ]
    los_only_dataset = LargeDataset_LLos_BlockPlus(
        file_path=los_data_path,
        fraction=los_fraction,
        phase='train',
    ) if train_los_only_dataset else None

    block_id_map, init_theta, init_height = build_plus_block_config(
        random_theta=(theta_init_source == 'random'),
        theta_seed=theta_random_seed,
        block_layout=block_layout,
    )
    if theta_init_source == 'citymap':
        init_theta = estimate_block_theta_from_citymap(
            datasets[0][1].Map,
            block_id_map,
            theta_prior=init_theta,
            angular_truncation=theta_truncation,
        )
        print("citymap init_theta:", init_theta.numpy())
    elif theta_init_source == 'random':
        print("random init_theta:", init_theta.numpy())
    elif theta_init_source != 'manual':
        raise ValueError("theta_init_source must be one of: 'manual', 'citymap', 'random'.")

    rnet = ref_model_cls(
        block_id_map=block_id_map.to(device),
        init_theta=init_theta.to(device),
        init_height=init_height.to(device),
        use_soft_reflection_mask=use_soft_reflection_mask,
        reflection_mask_slope=reflection_mask_slope,
    ).to(device)
    print("block layout:", block_layout, "num_blocks:", rnet.num_blocks)

    height_map = None
    if height_pretrain_path is not None:
        height_map = load_los_height_map(_resolve_local_path(height_pretrain_path), device=device)

    if pretrain_path is not None:
        lnet = los_model_cls().to(device)
        checkpoint = torch.load(pretrain_path, map_location=device)
        los_state_dict = _unwrap_state_dict(checkpoint)
        loaded_count = _load_compatible_state_dict(lnet, los_state_dict)
        if height_map is None:
            checkpoint_height_map = _extract_obs_map(checkpoint)
            if checkpoint_height_map is not None:
                height_map = checkpoint_height_map.float().to(device)
        copy_pretrained_los_weights(rnet, lnet, freeze=True, height_map=height_map)
        print("loaded LOS pretrain:", pretrain_path, "compatible tensors:", loaded_count)
    elif height_map is not None:
        rnet.set_height_from_map(height_map)
        print("loaded height pretrain only:", height_pretrain_path)

    if set_block_height_to_max:
        with torch.no_grad():
            rnet.height_blocks.fill_(float(block_height_max_value))
            rnet.height_blocks.clamp_(0, 1)
        print("set height_blocks to:", rnet.height_blocks.detach().cpu().numpy())

    _set_los_network_trainable(rnet, False)
    _set_environment_trainable(rnet, True)

    criterion = nn.MSELoss().to(device)
    ref_optimizer = _build_ref_optimizer(
        rnet,
        theta_lr=theta_lr,
        height_lr=height_lr,
        free_height_lr=free_height_lr,
        alpha_lr=alpha_lr,
    )
    los_optimizer = _build_los_optimizer(rnet, los_lr=los_lr)
    ref_scheduler = lr_scheduler.ExponentialLR(ref_optimizer, gamma=scheduler_gamma)
    los_scheduler = lr_scheduler.ExponentialLR(los_optimizer, gamma=scheduler_gamma)

    map_xx, map_yy = make_grid_tensors(device)
    height_map_mask = build_reflection_height_mask(datasets[0][1].Map, rnet, device, mode=height_mask_mode)

    save_dir = os.path.dirname(save_prefix)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    loss_kwargs = {
        'loss_mode': loss_mode,
        'block_label_margin': block_label_margin,
        'block_rss_upper': block_rss_upper,
        'los_reg_weight': los_reg_weight,
        'block_reg_weight': block_reg_weight,
        'block_cls_weight': block_cls_weight,
        'block_margin_weight': block_margin_weight,
        'blocked_label_source': blocked_label_source,
        'blocked_islos_threshold': blocked_islos_threshold,
        'reg_loss_type': reg_loss_type,
    }

    for epoch in range(epochs):
        rnet.train()
        epoch_ref_loss = 0.0
        epoch_los_loss = 0.0
        epoch_los_only_loss = 0.0
        ref_batches = 0
        los_batches = 0
        los_only_batches = 0

        for obs_mode, dataset in datasets:
            loader_tr = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            for idx, data in enumerate(loader_tr, 0):
                batch = _prepare_fv_batch(dataset, data, device)

                ref_loss, pre_rss, pre_dir, pre_ref, theta_map, isLos, loss_metrics = _train_reflection_batch(
                    rnet,
                    ref_optimizer,
                    criterion,
                    batch,
                    map_xx,
                    map_yy,
                    height_map_mask,
                    cutoff_value,
                    use_blocked_cutoff,
                    loss_kwargs,
                )
                epoch_ref_loss += ref_loss.item()
                ref_batches += 1

                los_loss = None
                do_los_train = (
                    train_los_branch
                    and epoch >= los_start_epoch
                    and los_idx_every is not None
                    and los_idx_every > 0
                    and idx % los_idx_every == 0
                )
                if do_los_train:
                    los_loss, _, _, _, _ = _train_los_batch(
                        rnet,
                        los_optimizer,
                        criterion,
                        batch,
                        map_xx,
                        map_yy,
                        height_map_mask,
                        los_blocked_value=los_blocked_value,
                    )
                    epoch_los_loss += los_loss.item()
                    los_batches += 1

                if idx % 100 == 0:
                    print_items = [
                        "epoch:", epoch,
                        "obs:", obs_mode,
                        "idx:", idx,
                        "ref_loss:", ref_loss.item(),
                        "los_loss:", None if los_loss is None else los_loss.item(),
                        "ref_lr:", ref_scheduler.get_last_lr(),
                        "los_lr:", los_scheduler.get_last_lr(),
                        "theta:", rnet.theta_blocks.detach().cpu().numpy(),
                        "height:", rnet.height_blocks.detach().cpu().numpy(),
                        "free_mean:", rnet.free_height_map.detach().mean().cpu().item(),
                    ]
                    print(*print_items)

        if train_los_only_dataset:
            los_loader_tr = DataLoader(los_only_dataset, batch_size=batch_size, shuffle=True)
            for idx, data in enumerate(los_loader_tr, 0):
                los_batch = _prepare_los_only_batch(data, device)
                los_only_loss = _train_los_only_dataset_batch(
                    rnet,
                    los_optimizer,
                    criterion,
                    los_batch,
                )

                epoch_los_only_loss += los_only_loss.item()
                los_only_batches += 1

                if idx % 100 == 0:
                    print(
                        "epoch:", epoch,
                        "idx:", idx,
                        "LOS_only_loss:", los_only_loss.item(),
                        "los_lr:", los_scheduler.get_last_lr(),
                    )

        if save_every and epoch % save_every == 0:
            torch.save(
                rnet.state_dict(),
                f'{save_prefix}_{epoch}.pth',
                _use_new_zipfile_serialization=False,
            )

        if scheduler_step and ((epoch + 1) % scheduler_step == 0) and (epoch > 10):
            ref_scheduler.step()
            los_scheduler.step()

        ref_mean = epoch_ref_loss / ref_batches if ref_batches else 0.0
        los_mean = epoch_los_loss / los_batches if los_batches else 0.0
        los_only_mean = epoch_los_only_loss / los_only_batches if los_only_batches else 0.0
        print(
            "epoch:", epoch,
            "mean_ref_loss:", ref_mean,
            "mean_los_loss:", los_mean,
            "mean_los_only_loss:", los_only_mean,
            "los_batches:", los_batches,
            "los_only_batches:", los_only_batches,
        )

    return rnet


if __name__ == '__main__':
    train_refnet_dense_block_plus()
