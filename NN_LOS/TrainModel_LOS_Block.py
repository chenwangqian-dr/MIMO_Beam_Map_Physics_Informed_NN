from ModelConv import RssNet_Dense_block, RssNet_Dense_m_block
from DealDataSet import LargeDataset_Los, LargeDataset_LLos
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os


HEIGHT_BLOCK_LAYOUT_ALIASES = {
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


def normalize_height_block_layout(block_layout='manual9'):
    block_layout = 'manual9' if block_layout is None else str(block_layout).lower()
    if block_layout not in HEIGHT_BLOCK_LAYOUT_ALIASES:
        raise ValueError(
            "block_layout must be one of: "
            "'default'/'manual9' or 'simple4'/'compact4'/'block4'."
        )
    return HEIGHT_BLOCK_LAYOUT_ALIASES[block_layout]


def build_manual_height_block_config(init_height_value=1.0, block_layout='manual9'):
    """Build macro blocks for LOS height learning.

    block_id_map uses -1 for cells outside the shared macro blocks.
    The shared blocks own one trainable height each; all -1 cells keep
    independent 64x64 trainable heights inside the model.
    """
    block_layout = normalize_height_block_layout(block_layout)
    block_id_map = -torch.ones(64, 64, dtype=torch.long)
    init_height = []

    def add_block(x_slice, y_slice, height=init_height_value):
        block_idx = len(init_height)
        block_id_map[x_slice, y_slice] = block_idx
        init_height.append(height)

    if block_layout == 'manual9':
        # Building group 1.
        add_block(np.s_[6:15], np.s_[4:10])
        add_block(np.s_[15:24], np.s_[4:10])
        add_block(np.s_[24:32], np.s_[4:10])
        add_block(np.s_[32:40], np.s_[4:10])
        block_id_map[40, 9] = len(init_height) - 1
        add_block(np.s_[40:41], np.s_[4:9])

        # Building group 2.
        add_block(np.s_[36:43], np.s_[38:45])
        add_block(np.s_[37:44], np.s_[45:52])
        add_block(np.s_[38:45], np.s_[52:59])

        # Weak or disabled reflector in the original scripts.
        add_block(np.s_[20:29], np.s_[50:59])
    elif block_layout == 'simple4':
        init_height.extend([init_height_value] * 4)

        # Block 0: original block id 0-3.
        block_id_map[np.s_[6:15], np.s_[4:10]] = 0
        block_id_map[np.s_[15:24], np.s_[4:10]] = 0
        block_id_map[np.s_[24:32], np.s_[4:10]] = 0
        block_id_map[np.s_[32:40], np.s_[4:10]] = 0
        block_id_map[40, 9] = 0

        # Block 1: original block id 4.
        block_id_map[np.s_[40:41], np.s_[4:9]] = 1

        # Block 2: original block id 5-7.
        block_id_map[np.s_[36:43], np.s_[38:45]] = 2
        block_id_map[np.s_[37:44], np.s_[45:52]] = 2
        block_id_map[np.s_[38:45], np.s_[52:59]] = 2

        # Block 3: original block id 8.
        block_id_map[np.s_[20:29], np.s_[50:59]] = 3

    return block_id_map, torch.tensor(init_height).float()


def count_parameters(model):
    total_params = 0
    trainable_params = 0
    non_trainable_params = 0
    for param in model.parameters():
        count = np.prod(param.size())
        total_params += count
        if param.requires_grad:
            trainable_params += count
        else:
            non_trainable_params += count
    return total_params, trainable_params, non_trainable_params


def save_los_block_checkpoint(model, path, block_layout=None):
    save_dir = os.path.dirname(path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    with torch.no_grad():
        obs_map = model.expand_height_map().detach().cpu()
    checkpoint = {
        'state_dict': model.state_dict(),
        'obs_map': obs_map,
        'height_blocks': model.height_blocks.detach().cpu(),
        'free_height_map': model.free_height_map.detach().cpu(),
        'block_id_map': model.block_id_map.detach().cpu(),
    }
    if block_layout is not None:
        checkpoint['block_layout'] = block_layout
    torch.save(checkpoint, path, _use_new_zipfile_serialization=False)


def load_pretrained_block_weights(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint

    current_state = model.state_dict()
    compatible_state = {
        key: value
        for key, value in state_dict.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    model.load_state_dict(compatible_state, strict=False)

    if isinstance(checkpoint, dict) and 'obs_map' in checkpoint:
        model.set_height_from_map(checkpoint['obs_map'])
    elif isinstance(state_dict, dict) and 'obs_map' in state_dict:
        model.set_height_from_map(state_dict['obs_map'])


def _prepare_block_train_batch(data, device):
    RadioMap, RX_shift_angle, Height_map_LOS = data

    HMatrix = RadioMap[:, 7].unsqueeze(1).to(device)
    Dist = RadioMap[:, 6].unsqueeze(1).to(device)
    BeamAngle = RadioMap[:, 8].unsqueeze(1).to(device)
    BeamWidth = RadioMap[:, 10].unsqueeze(1).to(device)
    Height_map_LOS = Height_map_LOS.to(device)
    RX_shift_angle = RX_shift_angle.to(device)

    return HMatrix, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth


def _prepare_los_only_batch(data, device):
    RadioMap, RX_shift_angle = data

    HMatrix = RadioMap[:, 7].unsqueeze(1).to(device)
    Dist = RadioMap[:, 6].unsqueeze(1).to(device)
    BeamAngle = RadioMap[:, 8].unsqueeze(1).to(device)
    BeamWidth = RadioMap[:, 10].unsqueeze(1).to(device)
    Height_map_LOS = torch.tensor(0, device=device)
    RX_shift_angle = RX_shift_angle.to(device)

    return HMatrix, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth


def _masked_mean(values, mask):
    return (values * mask).sum() / (mask.sum() + 1e-6)


def compute_los_hybrid_loss(
        pre_rss,
        rss_los,
        isLos,
        HMatrix,
        block_label_margin=8.0,
        block_rss_upper=-130.0,
        los_reg_weight=1.0,
        block_reg_weight=0.01,
        block_cls_weight=0.5,
        block_margin_weight=0.01,
        blocked_label_source='rss_gap',
        blocked_islos_threshold=0.5,
        reg_loss_type='smooth_l1'):
    """Loss for accurate LOS RSS regression and coarse blocked detection.

    blocked_label_source='rss_gap' marks a sample as blocked when the pure LOS
    prediction is higher than the measured RSS by block_label_margin dB.
    For blocked samples, the default objective is classification plus an RSS
    upper-bound hinge: -140 dB and -150 dB are both acceptable if the configured
    upper bound is -130 dB.
    """
    if blocked_label_source == 'rss_gap':
        target_blocked = ((rss_los.detach() - HMatrix) > block_label_margin).float()
    elif blocked_label_source == 'islos_detach':
        target_blocked = (isLos.detach() > blocked_islos_threshold).float()
    else:
        raise ValueError("blocked_label_source must be either 'rss_gap' or 'islos_detach'.")

    target_los = 1.0 - target_blocked

    if reg_loss_type == 'smooth_l1':
        reg_error = F.smooth_l1_loss(pre_rss, HMatrix, reduction='none')
    elif reg_loss_type == 'mse':
        reg_error = (pre_rss - HMatrix).pow(2)
    elif reg_loss_type == 'l1':
        reg_error = torch.abs(pre_rss - HMatrix)
    else:
        raise ValueError("reg_loss_type must be one of: 'smooth_l1', 'mse', 'l1'.")

    loss_los_reg = _masked_mean(reg_error, target_los)
    loss_block_reg = _masked_mean(reg_error, target_blocked)

    isLos_prob = isLos.clamp(1e-4, 1 - 1e-4)
    loss_block_cls = F.binary_cross_entropy(isLos_prob, target_blocked)

    block_upper_error = torch.relu(pre_rss - block_rss_upper).pow(2)
    loss_block_margin = _masked_mean(block_upper_error, target_blocked)

    loss = (
        los_reg_weight * loss_los_reg
        + block_reg_weight * loss_block_reg
        + block_cls_weight * loss_block_cls
        + block_margin_weight * loss_block_margin
    )

    metrics = {
        'loss_los_reg': float(loss_los_reg.detach().cpu().item()),
        'loss_block_reg': float(loss_block_reg.detach().cpu().item()),
        'loss_block_cls': float(loss_block_cls.detach().cpu().item()),
        'loss_block_margin': float(loss_block_margin.detach().cpu().item()),
        'blocked_ratio': float(target_blocked.detach().mean().cpu().item()),
    }
    return loss, metrics


def train_rssnet_dense_block(
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        los_data_path='DataSet/Data_MIMO_MTX_LOS.mat',
        model_type='dense_m',
        pretrain_path=None,
        fraction=0.3,
        los_fraction=0.1,
        epochs=500,
        batch_size=100,
        lr=1e-4,
        height_lr=1e-4,
        free_height_lr=1e-3,
        scheduler_gamma=0.94,
        scheduler_step=50,
        save_every=5,
        save_prefix=None,
        height_init='ones',
        init_height_value=1.0,
        # block_layout='manual9',
        block_layout='simple4',
        train_los_only=True,
        loss_mode='hybrid',
        # loss_mode='mse',
        block_label_margin=8.0,
        block_rss_upper=-130.0,
        los_reg_weight=1.0,
        block_reg_weight=0.01,
        block_cls_weight=0.5,
        block_margin_weight=0.01,
        blocked_label_source='rss_gap',
        blocked_islos_threshold=0.5,
        reg_loss_type='smooth_l1',
        device=None):
    """Train a block-shared LOS model.

    The model uses shared height_blocks on the manual obstacle blocks and
    independent free_height_map values on every block_id_map == -1 cell.
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    print("*************************************")
    print(device, "is available")
    print("*************************************")

    model_type = model_type.lower()
    block_layout = normalize_height_block_layout(block_layout)
    if model_type in ('dense_m', 'm'):
        model_cls = RssNet_Dense_m_block
        default_save_prefix = 'models/MIMO_Mnet_Dense_LOS_block'
    elif model_type == 'dense':
        model_cls = RssNet_Dense_block
        default_save_prefix = 'models/MIMO_Dense_LOS_block'
    else:
        raise ValueError("model_type must be one of: 'dense', 'dense_m', 'm'.")

    if save_prefix is None and block_layout != 'manual9':
        default_save_prefix = f'{default_save_prefix}_{block_layout}'

    if save_prefix is None:
        save_prefix = default_save_prefix

    dataset = LargeDataset_Los(file_path=data_path, fraction=fraction, phase='train')
    los_dataset = LargeDataset_LLos(file_path=los_data_path, fraction=los_fraction, phase='train')

    block_id_map, init_height = build_manual_height_block_config(
        init_height_value=init_height_value,
        block_layout=block_layout,
    )
    model = model_cls(
        block_id_map=block_id_map.to(device),
        init_height=init_height.to(device),
    ).to(device)
    print("height block layout:", block_layout, "num_blocks:", model.num_blocks)

    if height_init == 'citymap':
        model.set_height_from_map(torch.tensor(dataset.Map, device=device).float())
    elif height_init == 'zeros':
        with torch.no_grad():
            model.height_blocks.zero_()
            model.free_height_map.zero_()
    elif height_init != 'ones':
        raise ValueError("height_init must be one of: 'ones', 'zeros', 'citymap'.")

    if pretrain_path is not None:
        load_pretrained_block_weights(model, pretrain_path, device)

    total_params, trainable_params, non_trainable_params = count_parameters(model)
    print(f'Total params: {total_params}')
    print(f'Trainable params: {trainable_params}')
    print(f'Non-trainable params: {non_trainable_params}')

    criterion = nn.MSELoss().to(device)

    optimizer = optim.Adam([
        {'params': model.gain_pattern.parameters(), 'lr': lr},
        {'params': model.los_mapping.parameters(), 'lr': lr},
        {'params': model.nlos_mapping.parameters(), 'lr': lr},
        {'params': [model.height_blocks], 'lr': height_lr},
        {'params': [model.free_height_map], 'lr': free_height_lr},
    ])
    scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0

        loader_tr = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        for idx, data in enumerate(loader_tr, 0):
            HMatrix, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth = _prepare_block_train_batch(data, device)

            pre_rss, rss_los, isLos = model(Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth, Los=0)

            if loss_mode == 'mse':
                loss = criterion(pre_rss, HMatrix)
                loss_metrics = None
            elif loss_mode == 'hybrid':
                loss, loss_metrics = compute_los_hybrid_loss(
                    pre_rss,
                    rss_los,
                    isLos,
                    HMatrix,
                    block_label_margin=block_label_margin,
                    block_rss_upper=block_rss_upper,
                    los_reg_weight=los_reg_weight,
                    block_reg_weight=block_reg_weight,
                    block_cls_weight=block_cls_weight,
                    block_margin_weight=block_margin_weight,
                    blocked_label_source=blocked_label_source,
                    blocked_islos_threshold=blocked_islos_threshold,
                    reg_loss_type=reg_loss_type,
                )
            else:
                raise ValueError("loss_mode must be either 'mse' or 'hybrid'.")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.clamp_height_parameters()

            epoch_loss += loss.item()
            epoch_batches += 1

            if idx % 100 == 0:
                print_items = [
                    "epoch:", epoch,
                    "idx:", idx,
                    "loss:", loss.item(),
                    "lr:", scheduler.get_last_lr(),
                    "height:", model.height_blocks.detach().cpu().numpy(),
                    "free_mean:", model.free_height_map.detach().mean().cpu().item(),
                ]
                print(*print_items)

        if train_los_only:
            los_loader_tr = DataLoader(los_dataset, batch_size=batch_size, shuffle=True)
            for idx, data in enumerate(los_loader_tr, 0):
                HMatrix, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth = _prepare_los_only_batch(data, device)

                pre_rss, rss_los, isLos = model(Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth, Los=1)

                loss = criterion(pre_rss, HMatrix)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                model.clamp_height_parameters()

                epoch_loss += loss.item()
                epoch_batches += 1

                if idx % 100 == 0:
                    print("epoch:", epoch, "idx:", idx, "LOS_loss:", loss.item(), "lr:", scheduler.get_last_lr())

        if save_every and epoch % save_every == 0:
            save_los_block_checkpoint(model, f'{save_prefix}_{epoch}.pth', block_layout=block_layout)

        if scheduler_step and ((epoch + 1) % scheduler_step == 0) and (epoch > 20):
            scheduler.step()

        if epoch_batches:
            print("epoch:", epoch, "mean_loss:", epoch_loss / epoch_batches)

    return model


if __name__ == '__main__':
    train_rssnet_dense_block()
