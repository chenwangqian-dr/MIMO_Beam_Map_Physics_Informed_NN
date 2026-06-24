from ModelConv import RssNet_Dense, RssNet_Dense_m, RefNet_Dense_block, RefNet_Dense_m_block
from DealDataSet import LargeDataset, Gen_Beam_with_idx, Gen_obs_angle_with_idx
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
from collections import defaultdict, deque
from scipy.ndimage import binary_erosion, distance_transform_edt


def build_manual_block_config(random_theta=False, theta_seed=None):
    """Build the current hand-designed macro blocks.

    block_id_map uses -1 for cells that do not belong to any learnable block.
    The default theta values are the same orientation initializers used in
    Perf.py. Set random_theta=True to initialize every block angle uniformly
    in [0, 2*pi).
    """
    block_id_map = -torch.ones(64, 64, dtype=torch.long)
    init_theta = []
    init_height = []

    def add_block(x_slice, y_slice, theta, height=0.1):
        block_idx = len(init_theta)
        block_id_map[x_slice, y_slice] = block_idx
        init_theta.append(theta)
        init_height.append(height)

    # Building group 1.
    add_block(np.s_[6:15], np.s_[4:10], 1.6)
    add_block(np.s_[15:24], np.s_[4:10], 1.6)
    add_block(np.s_[24:32], np.s_[4:10], 1.6)
    add_block(np.s_[32:40], np.s_[4:10], 1.6)
    block_id_map[40, 9] = len(init_theta) - 1
    add_block(np.s_[40:41], np.s_[4:9], 0.0)

    # Building group 2.
    add_block(np.s_[36:43], np.s_[38:45], 6.0)
    add_block(np.s_[37:44], np.s_[45:52], 6.0)
    add_block(np.s_[38:45], np.s_[52:59], 6.0)

    # Weak or disabled reflector in the original scripts.
    add_block(np.s_[20:29], np.s_[50:59], 1.58 * 3)

    if random_theta:
        rng = np.random.default_rng(theta_seed)
        init_theta = rng.uniform(0.0, 2 * np.pi, size=len(init_theta)).astype(np.float32)

    return block_id_map, torch.tensor(init_theta).float(), torch.tensor(init_height).float()


def _as_numpy_2d(array):
    if torch.is_tensor(array):
        array = array.detach().cpu().numpy()
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[0, 0]
    elif array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ValueError("Expected a 2D map, or a 3D/4D map with leading singleton dimensions.")
    return array


def _wrap_angle(angle):
    # Angle convention: 0 points to +x, pi/2 points to +y, counter-clockwise in [0, 2*pi).
    return np.mod(angle, 2 * np.pi)


def _angle_distance(angle, reference):
    return np.abs(np.arctan2(np.sin(angle - reference), np.cos(angle - reference)))


def _circular_mean(angles):
    return _wrap_angle(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))


def _align_normal_to_reference(angle, reference):
    candidates = _wrap_angle(np.array([angle, angle + np.pi]))
    return candidates[np.argmin(_angle_distance(candidates, reference))]


def estimate_boundary_theta_map_from_citymap(city_map):
    """Estimate outward normal angle for building boundary cells from a 2D city mask.

    The angle follows the radio-map coordinate convention used by map_xx/map_yy:
    theta=0 points to +x, theta=pi/2 points to +y, and positive rotation is
    counter-clockwise. The returned theta_map is wrapped to [0, 2*pi).
    """
    city = _as_numpy_2d(city_map).astype(bool)

    signed_distance = distance_transform_edt(~city) - distance_transform_edt(city)
    grad_along_x, grad_along_y = np.gradient(signed_distance.astype(np.float32))
    theta_map = _wrap_angle(np.arctan2(grad_along_y, grad_along_x)).astype(np.float32)

    boundary = city & (~binary_erosion(city, structure=np.ones((3, 3))))
    return theta_map, boundary


def estimate_block_theta_from_citymap(
        city_map,
        block_id_map,
        theta_prior=None,
        angular_truncation=np.pi / 6,
        nearest_fraction=0.35,
        min_points=2):
    """Estimate one orientation angle per macro block from CityMap_Mask.

    The returned angle uses the same coordinate convention as the manual
    initializer in build_manual_block_config(): theta=0 points to +x, theta=pi/2
    points to +y, and angles increase counter-clockwise in [0, 2*pi).

    theta_prior is used only to keep the city-map estimate on the same normal
    side as the manual initializer. The 2D mask can tell the wall axis, but not
    always which side is the intended reflector. Pass None to use the strongest
    boundary-angle cluster without manual-side alignment.
    """
    block_ids = _as_numpy_2d(block_id_map).astype(np.int64)
    active_ids = block_ids[block_ids >= 0]
    if active_ids.size == 0:
        raise ValueError("block_id_map must contain at least one non-negative block id.")

    num_blocks = int(active_ids.max()) + 1
    theta_map, boundary = estimate_boundary_theta_map_from_citymap(city_map)

    if theta_prior is not None:
        theta_prior = _as_numpy_2d(theta_prior.reshape(1, -1) if torch.is_tensor(theta_prior) else np.asarray(theta_prior).reshape(1, -1))[0]
        if theta_prior.size != num_blocks:
            raise ValueError("theta_prior length must match the number of blocks.")

    theta_blocks = np.zeros(num_blocks, dtype=np.float32)
    for block_idx in range(num_blocks):
        block_mask = block_ids == block_idx
        selected = block_mask & boundary

        if not np.any(selected):
            selected = block_mask

        angles = theta_map[selected]
        if angles.size == 0:
            theta_blocks[block_idx] = 0.0 if theta_prior is None else theta_prior[block_idx]
            continue

        if theta_prior is None:
            hist, edges = np.histogram(angles, bins=72, range=(0, 2 * np.pi))
            center = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
            distances = _angle_distance(angles, center)
        else:
            distances = _angle_distance(angles, theta_prior[block_idx])

        keep = distances <= angular_truncation
        if np.count_nonzero(keep) < min_points:
            keep_count = max(min_points, int(np.ceil(nearest_fraction * angles.size)))
            keep_count = min(keep_count, angles.size)
            threshold = np.partition(distances, keep_count - 1)[keep_count - 1]
            keep = distances <= threshold

        theta = _circular_mean(angles[keep])
        if theta_prior is not None:
            theta = _align_normal_to_reference(theta, theta_prior[block_idx])
        theta_blocks[block_idx] = theta

    return torch.tensor(theta_blocks)


def make_grid_tensors(device):
    map_xx = np.zeros([1, 1, 64, 64])
    map_yy = np.zeros([1, 1, 64, 64])
    for i in range(64):
        for j in range(64):
            map_xx[0, 0, i, j] = i
            map_yy[0, 0, i, j] = j

    return torch.tensor(map_xx).float().to(device), torch.tensor(map_yy).float().to(device)


def build_legacy_height_mask(city_map, device):
    """Keep the same masking convention as TrainModel.py/Perf.py."""
    height_map_mask = np.zeros([1, 1, 64, 64])
    height_map_mask[0, 0, :] = city_map

    height_map_mask[0, 0, 6:40, 4:9] = 0
    height_map_mask[0, 0, 20:29, 50:59] = 0
    height_map_mask[0, 0, 36:42, 38:45] = 0
    height_map_mask[0, 0, 37:43, 45:52] = 0
    height_map_mask[0, 0, 38:44, 52:59] = 0

    return torch.tensor(height_map_mask, device=device).float()


def build_reflection_height_mask(city_map, rnet, device, mode='block'):
    if mode == 'legacy':
        return build_legacy_height_mask(city_map, device)
    if mode == 'city':
        height_map_mask = np.zeros([1, 1, 64, 64])
        height_map_mask[0, 0, :] = city_map
        return torch.tensor(height_map_mask, device=device).float()
    if mode == 'all':
        return torch.ones([1, 1, 64, 64], device=device).float()
    if mode == 'block':
        return rnet.block_mask.float().to(device)
    raise ValueError("height_mask_mode must be one of: 'block', 'legacy', 'city', 'all'.")


def load_los_height_map(height_checkpoint_path, device=None):
    """Load a pretrained LOS height map from a checkpoint state dict."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    state_dict = torch.load(height_checkpoint_path, map_location=device)
    if isinstance(state_dict, dict) and 'obs_map' in state_dict:
        height_map = state_dict['obs_map']
    elif isinstance(state_dict, dict) and 'state_dict' in state_dict and 'obs_map' in state_dict['state_dict']:
        height_map = state_dict['state_dict']['obs_map']
    else:
        raise KeyError(f"Cannot find 'obs_map' in LOS checkpoint: {height_checkpoint_path}")

    return height_map.float().to(device)


def copy_pretrained_los_weights(rnet, lnet, freeze=True, height_map=None):
    rnet.gain_pattern.load_state_dict(lnet.gain_pattern.state_dict())
    rnet.los_mapping.load_state_dict(lnet.los_mapping.state_dict())
    rnet.nlos_mapping.load_state_dict(lnet.nlos_mapping.state_dict())
    if height_map is None:
        height_map = lnet.obs_map.data
    rnet.set_height_from_map(height_map)

    for module in [rnet.gain_pattern, rnet.los_mapping, rnet.nlos_mapping]:
        for param in module.parameters():
            param.requires_grad = not freeze

    rnet.alpha_r.requires_grad = False


def _masked_mean(values, mask):
    return (values * mask).sum() / (mask.sum() + 1e-6)


def _direct_los_rss(rnet, Dist, RX_shift_angle, BeamAngle):
    beam_pattern = rnet.gain_pattern(rnet.direct_beam_features(BeamAngle, RX_shift_angle))
    return -rnet.los_mapping(torch.log10(Dist)) + beam_pattern


def compute_ref_hybrid_loss(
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
    """Train accurate RSS on LOS samples and coarse behavior on blocked samples."""
    if blocked_label_source == 'rss_gap':
        target_blocked = ((rss_los.detach() - HMatrix) > block_label_margin).float()
    elif blocked_label_source == 'target_upper':
        target_blocked = (HMatrix <= block_rss_upper).float()
    elif blocked_label_source == 'islos_detach':
        target_blocked = (isLos.detach() > blocked_islos_threshold).float()
    else:
        raise ValueError("blocked_label_source must be one of: 'rss_gap', 'target_upper', 'islos_detach'.")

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


def _compute_block_batch_loss(
        rnet,
        criterion,
        HMatrix,
        Dist,
        RX_shift_angle,
        Height_map_LOS,
        BeamAngle,
        BeamWidth,
        Locs,
        TXBeam,
        intercept_Cond_b1,
        intercept_Cond_b2,
        map_xx,
        map_yy,
        height_map_mask,
        Obs_Angle,
        cutoff_value,
        use_blocked_cutoff,
        loss_mode='hybrid',
        block_label_margin=8.0,
        block_rss_upper=-130.0,
        los_reg_weight=1.0,
        block_reg_weight=0.005,
        block_cls_weight=0.5,
        block_margin_weight=0.01,
        blocked_label_source='rss_gap',
        blocked_islos_threshold=0.5,
        reg_loss_type='smooth_l1'):
    pre_rss, pre_dir, pre_ref, theta_map, isLos = rnet(
        Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth,
        Locs, TXBeam, intercept_Cond_b1, intercept_Cond_b2,
        map_xx, map_yy, height_map_mask, Obs_Angle, div=1,
    )

    if loss_mode == 'mse':
        if use_blocked_cutoff:
            blocked_mask = isLos[:, 0:1] > 0
            target = torch.where(blocked_mask, torch.full_like(HMatrix, cutoff_value), HMatrix)
            pred = torch.where(blocked_mask, torch.full_like(pre_rss, cutoff_value), pre_rss)
        else:
            target = HMatrix
            pred = pre_rss

        loss = criterion(pred, target)
        loss_metrics = None
    elif loss_mode == 'hybrid':
        rss_los = _direct_los_rss(rnet, Dist, RX_shift_angle, BeamAngle)
        loss, loss_metrics = compute_ref_hybrid_loss(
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

    return loss, pre_rss, pre_dir, pre_ref, theta_map, isLos, loss_metrics


def _build_ref_optimizer(rnet, lr, height_lr, free_height_lr):
    def trainable(params):
        return [param for param in params if param.requires_grad]

    base_params = []
    base_params.extend(rnet.gain_pattern.parameters())
    base_params.extend(rnet.los_mapping.parameters())
    base_params.extend(rnet.nlos_mapping.parameters())
    base_params.append(rnet.theta_blocks)
    base_params.append(rnet.alpha_r)

    param_groups = []
    base_params = trainable(base_params)
    if base_params:
        param_groups.append({'params': base_params, 'lr': lr})
    if rnet.height_blocks.requires_grad:
        param_groups.append({'params': [rnet.height_blocks], 'lr': height_lr})
    if rnet.free_height_map.requires_grad:
        param_groups.append({'params': [rnet.free_height_map], 'lr': free_height_lr})

    return optim.Adam(param_groups)


def _normalize_pso_block_indices(block_indices, device, num_blocks):
    if block_indices is None:
        return None
    if isinstance(block_indices, int):
        block_indices = [block_indices]
    block_indices = torch.as_tensor(block_indices, device=device, dtype=torch.long).reshape(-1)
    if block_indices.numel() == 0:
        return None
    if torch.any(block_indices < 0) or torch.any(block_indices >= num_blocks):
        raise ValueError("pso block index is out of range.")
    return torch.unique(block_indices, sorted=True)


def _pso_param_specs(rnet, pso_params, block_indices=None):
    if isinstance(pso_params, str):
        pso_params = (pso_params,)

    block_indices = _normalize_pso_block_indices(
        block_indices,
        rnet.theta_blocks.device,
        rnet.num_blocks,
    )

    specs = []
    for name in pso_params:
        if name == 'theta':
            size = rnet.theta_blocks.numel() if block_indices is None else block_indices.numel()
            specs.append(('theta', size, block_indices))
        elif name == 'height':
            size = rnet.height_blocks.numel() if block_indices is None else block_indices.numel()
            specs.append(('height', size, block_indices))
        else:
            raise ValueError("pso_params must contain only 'theta' and/or 'height'.")

    if not specs:
        raise ValueError("pso_params must not be empty.")
    return specs


def _resolve_pso_params(use_pso_theta, use_pso_height, pso_params):
    if pso_params is not None:
        return pso_params

    resolved = []
    if use_pso_theta:
        resolved.append('theta')
    if use_pso_height:
        resolved.append('height')
    return tuple(resolved)


def _pack_pso_params(rnet, specs):
    parts = []
    for name, _, block_indices in specs:
        if name == 'theta':
            values = rnet.theta_blocks.detach().reshape(-1)
        elif name == 'height':
            values = rnet.height_blocks.detach().reshape(-1)
        if block_indices is not None:
            values = values[block_indices]
        parts.append(values)
    return torch.cat(parts)


def _normalize_pso_positions(positions, specs):
    positions = positions.clone()
    offset = 0
    for name, size, _ in specs:
        slc = slice(offset, offset + size)
        if name == 'theta':
            positions[:, slc] = torch.remainder(positions[:, slc], 2 * np.pi)
        elif name == 'height':
            positions[:, slc] = positions[:, slc].clamp(0, 1)
        offset += size
    return positions


def _copy_pso_params_to_model(rnet, vector, specs):
    offset = 0
    with torch.no_grad():
        for name, size, block_indices in specs:
            values = vector[offset:offset + size]
            if name == 'theta':
                values = torch.remainder(values, 2 * np.pi)
                if block_indices is None:
                    rnet.theta_blocks.copy_(values.reshape_as(rnet.theta_blocks))
                else:
                    target = rnet.theta_blocks.data.reshape(-1).clone()
                    target[block_indices] = values
                    rnet.theta_blocks.copy_(target.reshape_as(rnet.theta_blocks))
            elif name == 'height':
                values = values.clamp(0, 1)
                if block_indices is None:
                    rnet.height_blocks.copy_(values.reshape_as(rnet.height_blocks))
                else:
                    target = rnet.height_blocks.data.reshape(-1).clone()
                    target[block_indices] = values
                    rnet.height_blocks.copy_(target.reshape_as(rnet.height_blocks))
            offset += size


def _make_pso_noise(base, specs, swarm_size, theta_sigma, height_sigma):
    noise = torch.zeros(swarm_size, base.numel(), device=base.device, dtype=base.dtype)
    offset = 0
    for name, size, _ in specs:
        sigma = theta_sigma if name == 'theta' else height_sigma
        noise[:, offset:offset + size].normal_(mean=0.0, std=sigma)
        offset += size
    return noise


def _count_pso_dims(specs, param_name):
    return sum(size for name, size, _ in specs if name == param_name)


def _make_pso_initial_positions(
        base,
        specs,
        swarm_size,
        theta_sigma,
        height_sigma,
        theta_init_mode='local',
        theta_grid_step=0.1,
        theta_grid_random_offset=True):
    theta_init_mode = theta_init_mode.lower()

    if theta_init_mode == 'local':
        positions = base.unsqueeze(0).repeat(swarm_size, 1)
        positions = positions + _make_pso_noise(base, specs, swarm_size, theta_sigma, height_sigma)
        positions = _normalize_pso_positions(positions, specs)
        positions[0] = base
        return positions

    if theta_init_mode != 'grid':
        raise ValueError("pso_theta_init_mode must be either 'local' or 'grid'.")

    theta_dims = _count_pso_dims(specs, 'theta')
    if theta_dims != 1:
        positions = base.unsqueeze(0).repeat(swarm_size, 1)
        positions = positions + _make_pso_noise(base, specs, swarm_size, theta_sigma, height_sigma)
        positions = _normalize_pso_positions(positions, specs)
        positions[0] = base
        return positions
    if theta_grid_step <= 0:
        raise ValueError("pso_theta_grid_step must be > 0.")

    theta_values = torch.arange(
        0.0,
        2 * np.pi,
        theta_grid_step,
        device=base.device,
        dtype=base.dtype,
    )
    if theta_values.numel() == 0:
        theta_values = torch.zeros(1, device=base.device, dtype=base.dtype)
    if theta_grid_random_offset:
        theta_values = theta_values + torch.rand(1, device=base.device, dtype=base.dtype) * theta_grid_step
    theta_values = torch.remainder(theta_values, 2 * np.pi)

    positions = base.unsqueeze(0).repeat(theta_values.numel() + 1, 1)
    positions = positions + _make_pso_noise(base, specs, positions.shape[0], theta_sigma, height_sigma)

    offset = 0
    for name, size, _ in specs:
        slc = slice(offset, offset + size)
        if name == 'theta':
            positions[1:, slc] = theta_values.reshape(-1, 1)
        offset += size

    positions = _normalize_pso_positions(positions, specs)
    positions[0] = base
    return positions


def pso_update_block_params(
        rnet,
        loss_fn,
        swarm_size=6,
        steps=1,
        pso_params=('theta', 'height'),
        block_indices=None,
        theta_sigma=0.05,
        height_sigma=0.02,
        theta_init_mode='local',
        theta_grid_step=0.1,
        theta_grid_random_offset=True,
        inertia=0.5,
        cognitive=1.2,
        social=1.2):
    """Run a small PSO search on block parameters, then keep the best particle."""
    if swarm_size < 1:
        raise ValueError("pso_swarm_size must be >= 1.")
    if steps < 0:
        raise ValueError("pso_steps must be >= 0.")

    specs = _pso_param_specs(rnet, pso_params, block_indices=block_indices)
    base = _pack_pso_params(rnet, specs)
    positions = _make_pso_initial_positions(
        base,
        specs,
        swarm_size=swarm_size,
        theta_sigma=theta_sigma,
        height_sigma=height_sigma,
        theta_init_mode=theta_init_mode,
        theta_grid_step=theta_grid_step,
        theta_grid_random_offset=theta_grid_random_offset,
    )
    velocities = torch.zeros_like(positions)
    effective_swarm_size = positions.shape[0]

    pbest_positions = positions.clone()
    pbest_losses = torch.empty(effective_swarm_size, device=base.device, dtype=base.dtype)

    def evaluate(position):
        _copy_pso_params_to_model(rnet, position, specs)
        return loss_fn().detach()

    with torch.no_grad():
        for particle_idx in range(effective_swarm_size):
            pbest_losses[particle_idx] = evaluate(positions[particle_idx])

        gbest_idx = int(torch.argmin(pbest_losses).item())
        gbest_position = pbest_positions[gbest_idx].clone()
        gbest_loss = pbest_losses[gbest_idx].clone()

        for _ in range(steps):
            r1 = torch.rand_like(positions)
            r2 = torch.rand_like(positions)
            velocities = (
                inertia * velocities
                + cognitive * r1 * (pbest_positions - positions)
                + social * r2 * (gbest_position.unsqueeze(0) - positions)
            )
            positions = _normalize_pso_positions(positions + velocities, specs)

            for particle_idx in range(effective_swarm_size):
                particle_loss = evaluate(positions[particle_idx])
                if particle_loss < pbest_losses[particle_idx]:
                    pbest_losses[particle_idx] = particle_loss
                    pbest_positions[particle_idx] = positions[particle_idx].clone()

            current_gbest_idx = int(torch.argmin(pbest_losses).item())
            if pbest_losses[current_gbest_idx] < gbest_loss:
                gbest_loss = pbest_losses[current_gbest_idx].clone()
                gbest_position = pbest_positions[current_gbest_idx].clone()

        _copy_pso_params_to_model(rnet, gbest_position, specs)

    return float(gbest_loss.detach().cpu().item())


def _block_coverage_scores(rnet, Height_map_LOS, TXBeam, height_map_mask, mode='direct'):
    mode = mode.lower()
    cover_maps = []

    if mode in ('direct', 'combined'):
        cover_maps.append((Height_map_LOS != 0).float())
    if mode in ('reflection', 'combined'):
        reflection_cover = (TXBeam > 0).float()
        if height_map_mask is not None:
            reflection_cover = reflection_cover * (height_map_mask > 0).float()
        cover_maps.append(reflection_cover)
    if not cover_maps:
        raise ValueError("pso_block_select_mode must be one of: 'direct', 'reflection', 'combined', 'random'.")

    coverage = cover_maps[0]
    for cover_map in cover_maps[1:]:
        coverage = coverage + cover_map

    scores = []
    for block_idx in range(rnet.num_blocks):
        block_mask = (rnet.block_id_map == block_idx).float()
        scores.append((coverage * block_mask).sum())
    return torch.stack(scores)


def _select_pso_block(
        rnet,
        Height_map_LOS,
        TXBeam,
        height_map_mask,
        mode='direct',
        min_score=1e-6,
        forced_block_index=None):
    if forced_block_index is not None:
        if forced_block_index < 0 or forced_block_index >= rnet.num_blocks:
            raise ValueError("pso_block_index is out of range.")
        return int(forced_block_index), None

    if mode == 'random':
        return int(torch.randint(rnet.num_blocks, (1,), device=rnet.theta_blocks.device).item()), None

    with torch.no_grad():
        scores = _block_coverage_scores(
            rnet,
            Height_map_LOS,
            TXBeam,
            height_map_mask,
            mode=mode,
        )
        best_score, best_idx = torch.max(scores, dim=0)
        if best_score.item() <= min_score:
            return None, scores
        return int(best_idx.item()), scores


def _select_pso_blocks(
        rnet,
        Height_map_LOS,
        TXBeam,
        height_map_mask,
        mode='random',
        count=1,
        min_score=1e-6,
        forced_block_index=None,
        candidate_block_indices=None):
    if count < 1:
        raise ValueError("pso_blocks_per_step must be >= 1.")
    candidate_block_indices = _normalize_pso_block_indices(
        candidate_block_indices,
        rnet.theta_blocks.device,
        rnet.num_blocks,
    )
    if forced_block_index is not None:
        block_idx, scores = _select_pso_block(
            rnet,
            Height_map_LOS,
            TXBeam,
            height_map_mask,
            mode=mode,
            min_score=min_score,
            forced_block_index=forced_block_index,
        )
        return ([] if block_idx is None else [block_idx]), scores

    if candidate_block_indices is None:
        candidate_block_indices = torch.arange(rnet.num_blocks, device=rnet.theta_blocks.device)

    count = min(count, int(candidate_block_indices.numel()))
    if mode == 'random':
        selected = candidate_block_indices[torch.randperm(candidate_block_indices.numel(), device=rnet.theta_blocks.device)[:count]]
        return [int(block_idx.item()) for block_idx in selected], None

    with torch.no_grad():
        scores = _block_coverage_scores(
            rnet,
            Height_map_LOS,
            TXBeam,
            height_map_mask,
            mode=mode,
        )
        valid = scores > min_score
        candidate_mask = torch.zeros_like(valid, dtype=torch.bool)
        candidate_mask[candidate_block_indices] = True
        valid = valid & candidate_mask
        if not torch.any(valid):
            return [], scores
        sorted_idx = torch.argsort(scores, descending=True)
        selected = [int(block_idx.item()) for block_idx in sorted_idx if bool(valid[block_idx].item())]
        return selected[:count], scores


def _mask_block_parameter_grads(rnet, selected_blocks, pso_params):
    if selected_blocks is None:
        return
    if isinstance(selected_blocks, int):
        selected_blocks = [selected_blocks]
    if len(selected_blocks) == 0:
        return
    if isinstance(pso_params, str):
        pso_params = (pso_params,)

    if 'theta' in pso_params and rnet.theta_blocks.grad is not None:
        mask = torch.zeros_like(rnet.theta_blocks.grad)
        mask.reshape(-1)[selected_blocks] = 1
        rnet.theta_blocks.grad.mul_(mask)

    if 'height' in pso_params and rnet.height_blocks.grad is not None:
        mask = torch.zeros_like(rnet.height_blocks.grad)
        mask.reshape(-1)[selected_blocks] = 1
        rnet.height_blocks.grad.mul_(mask)


def _default_pso_obs_block_map():
    return {
        'obs1': (0, 1, 2, 3, 4),
        'obs2': (5, 6, 7),
    }


def _resolve_pso_obs_block_map(pso_obs_block_map):
    if pso_obs_block_map == 'default':
        return _default_pso_obs_block_map()
    return pso_obs_block_map


def _candidate_blocks_for_obs(obs_mode, pso_obs_block_map):
    if pso_obs_block_map is None:
        return None
    return pso_obs_block_map.get(obs_mode, None)


def _make_pso_eval_batch(
        HMatrix,
        Dist,
        RX_shift_angle,
        Height_map_LOS,
        BeamAngle,
        BeamWidth,
        Locs,
        TXBeam,
        intercept_Cond_b1,
        intercept_Cond_b2,
        Obs_Angle):
    return {
        'HMatrix': HMatrix.detach(),
        'Dist': Dist.detach(),
        'RX_shift_angle': RX_shift_angle.detach(),
        'Height_map_LOS': Height_map_LOS.detach(),
        'BeamAngle': BeamAngle.detach(),
        'BeamWidth': BeamWidth.detach(),
        'Locs': Locs.detach(),
        'TXBeam': TXBeam.detach(),
        'intercept_Cond_b1': intercept_Cond_b1.detach(),
        'intercept_Cond_b2': intercept_Cond_b2.detach(),
        'Obs_Angle': Obs_Angle.detach(),
    }


def _compute_block_eval_batch_loss(
        rnet,
        criterion,
        eval_batch,
        map_xx,
        map_yy,
        height_map_mask,
        cutoff_value,
        use_blocked_cutoff,
        loss_kwargs):
    loss, _, _, _, _, _, _ = _compute_block_batch_loss(
        rnet,
        criterion,
        eval_batch['HMatrix'],
        eval_batch['Dist'],
        eval_batch['RX_shift_angle'],
        eval_batch['Height_map_LOS'],
        eval_batch['BeamAngle'],
        eval_batch['BeamWidth'],
        eval_batch['Locs'],
        eval_batch['TXBeam'],
        eval_batch['intercept_Cond_b1'],
        eval_batch['intercept_Cond_b2'],
        map_xx,
        map_yy,
        height_map_mask,
        eval_batch['Obs_Angle'],
        cutoff_value,
        use_blocked_cutoff,
        **loss_kwargs,
    )
    return loss


def train_refnet_dense_block(
        data_path='DataSet/Data_MIMO_MTX_S1.mat',
        model_type='dense_m',
        pretrain_path=None,
        height_pretrain_path=None,
        set_block_height_to_max=True,
        block_height_max_value=1.0,
        obs_modes=('obs1', 'obs2'),
        fraction=0.3,
        epochs=21,
        batch_size=100,
        lr=1e-4,
        height_lr=1e-4,
        free_height_lr=1e-4,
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
        height_mask_mode='legacy',
        use_soft_reflection_mask=False,
        reflection_mask_slope=20.0,
        # theta_init_source='manual',
        theta_init_source='citymap',
        theta_random_seed=5,
        theta_truncation=np.pi / 6,
        use_pso=False,
        use_pso_theta=True,
        use_pso_height=False,
        # PSO 时间调度
        pso_start_epoch=0,
        pso_stop_epoch=100,
        pso_epoch_every=1,
        pso_idx_every=50,
        pso_every=1,
        # PSO 搜索方式
        pso_single_block=True,
        pso_block_select_mode='random',
        pso_min_block_score=1e-6,
        pso_block_index=None,
        pso_blocks_per_step=3,
        pso_obs_block_map='default',
        pso_mask_adam_to_selected_block=True,
        # 搜索参数
        pso_swarm_size=6,
        pso_steps=0,
        pso_params=None,
        pso_theta_sigma=0.05,
        pso_height_sigma=0.02,
        pso_theta_init_mode='grid',
        pso_theta_grid_step=0.1,
        pso_theta_grid_random_offset=True,
        pso_loss_eval_batches=10,
        pso_min_loss_eval_batches=2,
        pso_inertia=0.5,
        pso_cognitive=1.2,
        pso_social=1.2,
        freeze_pretrained=True,
        device=None):
    """Train the block-shared reflection model.

    The trainable environment variables are block-level reflector orientation,
    shared block heights, and independent free heights outside macro blocks.
    They are expanded to 64x64 maps inside RefNet_Dense_block.forward().
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("*************************************")
    print(device, "is available")
    print("*************************************")

    if isinstance(obs_modes, str):
        obs_modes = (obs_modes,)
    pso_obs_block_map = _resolve_pso_obs_block_map(pso_obs_block_map)

    active_pso_params = _resolve_pso_params(use_pso_theta, use_pso_height, pso_params)
    if use_pso and len(active_pso_params) == 0:
        raise ValueError("At least one of use_pso_theta/use_pso_height must be True when use_pso=True.")
    if pso_epoch_every is None:
        pso_epoch_every = 1
    if use_pso:
        if pso_epoch_every < 1:
            raise ValueError("pso_epoch_every must be >= 1.")
        if pso_idx_every is not None and pso_idx_every < 1:
            raise ValueError("pso_idx_every must be >= 1.")
        if pso_idx_every is None and pso_every is not None and pso_every < 1:
            raise ValueError("pso_every must be >= 1 when pso_idx_every is None.")
        if pso_block_select_mode not in ('direct', 'reflection', 'combined', 'random'):
            raise ValueError("pso_block_select_mode must be one of: 'direct', 'reflection', 'combined', 'random'.")
        if pso_blocks_per_step < 1:
            raise ValueError("pso_blocks_per_step must be >= 1.")
        if pso_theta_init_mode not in ('local', 'grid'):
            raise ValueError("pso_theta_init_mode must be either 'local' or 'grid'.")
        if pso_theta_grid_step <= 0:
            raise ValueError("pso_theta_grid_step must be > 0.")
        if pso_loss_eval_batches < 1:
            raise ValueError("pso_loss_eval_batches must be >= 1.")
        if pso_min_loss_eval_batches < 1:
            raise ValueError("pso_min_loss_eval_batches must be >= 1.")
        if pso_min_loss_eval_batches > pso_loss_eval_batches:
            raise ValueError("pso_min_loss_eval_batches must be <= pso_loss_eval_batches.")
        print(
            "PSO schedule:",
            "start_epoch=", pso_start_epoch,
            "stop_epoch=", pso_stop_epoch,
            "epoch_every=", pso_epoch_every,
            "idx_every=", pso_idx_every,
            "legacy_batch_every=", pso_every if pso_idx_every is None else None,
            "single_block=", pso_single_block,
            "block_select_mode=", pso_block_select_mode,
            "forced_block=", pso_block_index,
            "blocks_per_step=", pso_blocks_per_step,
            "obs_block_map=", pso_obs_block_map,
            "mask_adam=", pso_mask_adam_to_selected_block,
            "theta_init=", pso_theta_init_mode,
            "theta_grid_step=", pso_theta_grid_step,
            "theta_grid_random_offset=", pso_theta_grid_random_offset,
            "loss_eval_batches=", pso_loss_eval_batches,
            "min_loss_eval_batches=", pso_min_loss_eval_batches,
            "steps=", pso_steps,
            "params=", active_pso_params,
        )

    model_type = model_type.lower()
    if model_type in ('dense_m', 'm'):
        ref_model_cls = RefNet_Dense_m_block
        los_model_cls = RssNet_Dense_m
        default_pretrain_path = './models/MNet_Dense_LOS_Map_03_2950.pth'
        default_save_prefix = 'model_ref/MIMO_MTX_ref_m_block'
    elif model_type == 'dense':
        ref_model_cls = RefNet_Dense_block
        los_model_cls = RssNet_Dense
        default_pretrain_path = './models/MIMO_MTX_All_Dense_540.pth'
        default_save_prefix = 'model_ref/MIMO_MTX_ref_block'
    else:
        raise ValueError("model_type must be one of: 'dense', 'dense_m', 'm'.")

    if pretrain_path is None:
        pretrain_path = default_pretrain_path
    if save_prefix is None:
        save_prefix = default_save_prefix

    datasets = [
        (obs_mode, LargeDataset(file_path=data_path, fraction=fraction, phase='train', obs=obs_mode))
        for obs_mode in obs_modes
    ]

    block_id_map, init_theta, init_height = build_manual_block_config(
        random_theta=(theta_init_source == 'random'),
        theta_seed=theta_random_seed,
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

    lnet = los_model_cls().to(device)
    lnet.load_state_dict(torch.load(pretrain_path, map_location=device))

    height_map = None
    if height_pretrain_path is not None:
        height_map = load_los_height_map(height_pretrain_path, device=device)
    copy_pretrained_los_weights(rnet, lnet, freeze=freeze_pretrained, height_map=height_map)
    if set_block_height_to_max:
        with torch.no_grad():
            rnet.height_blocks.fill_(float(block_height_max_value))
            rnet.height_blocks.clamp_(0, 1)
        print("set height_blocks to:", rnet.height_blocks.detach().cpu().numpy())

    criterion = nn.MSELoss().to(device)
    optimizer = _build_ref_optimizer(rnet, lr=lr, height_lr=height_lr, free_height_lr=free_height_lr)
    scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)

    map_xx, map_yy = make_grid_tensors(device)
    height_map_mask = build_reflection_height_mask(datasets[0][1].Map, rnet, device, mode=height_mask_mode)

    save_dir = os.path.dirname(save_prefix)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    pso_eval_caches = defaultdict(lambda: deque(maxlen=pso_loss_eval_batches))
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
        epoch_loss = 0.0
        epoch_batches = 0

        for obs_mode, dataset in datasets:
            loader_tr = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            pso_candidate_blocks = _candidate_blocks_for_obs(obs_mode, pso_obs_block_map)

            for idx, data in enumerate(loader_tr, 0):
                RadioMap, RX_shift_angle, Height_map_LOS, intercept_Cond_b1, intercept_Cond_b2 = data

                tx_beam_masking = dataset.TX_Beam_masking_filter
                tx_beam_angle_vec = dataset.TX_beam_angle_vector
                angle_map_for_obs = dataset.AngleMap_for_obs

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

                current_eval_batch = _make_pso_eval_batch(
                    HMatrix,
                    Dist,
                    RX_shift_angle,
                    Height_map_LOS,
                    BeamAngle,
                    BeamWidth,
                    Locs,
                    TXBeam,
                    intercept_Cond_b1,
                    intercept_Cond_b2,
                    Obs_Angle,
                )
                pso_eval_caches[obs_mode].append(current_eval_batch)

                pso_loss = None
                pso_selected_blocks = []
                pso_eval_count = len(pso_eval_caches[obs_mode])
                pso_epoch_active = (
                    use_pso
                    and epoch >= pso_start_epoch
                    and (pso_stop_epoch is None or epoch < pso_stop_epoch)
                    and ((epoch - pso_start_epoch) % pso_epoch_every == 0)
                )
                if pso_idx_every is not None:
                    pso_batch_active = idx % pso_idx_every == 0
                else:
                    pso_batch_active = pso_every is not None and epoch_batches % pso_every == 0
                should_run_pso = pso_epoch_active and pso_batch_active
                if should_run_pso and pso_eval_count < pso_min_loss_eval_batches:
                    should_run_pso = False
                pso_block_indices = None
                if should_run_pso and pso_single_block:
                    pso_selected_blocks, _ = _select_pso_blocks(
                        rnet,
                        Height_map_LOS,
                        TXBeam,
                        height_map_mask,
                        mode=pso_block_select_mode,
                        count=pso_blocks_per_step,
                        min_score=pso_min_block_score,
                        forced_block_index=pso_block_index,
                        candidate_block_indices=pso_candidate_blocks,
                    )
                    if not pso_selected_blocks:
                        should_run_pso = False
                if should_run_pso:
                    pso_eval_batches_for_loss = list(pso_eval_caches[obs_mode])

                    def pso_loss_fn():
                        pso_losses_for_batches = [
                            _compute_block_eval_batch_loss(
                                rnet,
                                criterion,
                                eval_batch,
                                map_xx,
                                map_yy,
                                height_map_mask,
                                cutoff_value,
                                use_blocked_cutoff,
                                loss_kwargs,
                            )
                            for eval_batch in pso_eval_batches_for_loss
                        ]
                        return torch.stack(pso_losses_for_batches).mean()

                    if pso_single_block:
                        pso_losses = []
                        for selected_block in pso_selected_blocks:
                            pso_loss_i = pso_update_block_params(
                                rnet,
                                pso_loss_fn,
                                swarm_size=pso_swarm_size,
                                steps=pso_steps,
                                pso_params=active_pso_params,
                                block_indices=[selected_block],
                                theta_sigma=pso_theta_sigma,
                                height_sigma=pso_height_sigma,
                                theta_init_mode=pso_theta_init_mode,
                                theta_grid_step=pso_theta_grid_step,
                                theta_grid_random_offset=pso_theta_grid_random_offset,
                                inertia=pso_inertia,
                                cognitive=pso_cognitive,
                                social=pso_social,
                            )
                            pso_losses.append(pso_loss_i)
                        pso_loss = pso_losses
                        pso_block_indices = pso_selected_blocks
                    else:
                        pso_loss = pso_update_block_params(
                            rnet,
                            pso_loss_fn,
                            swarm_size=pso_swarm_size,
                            steps=pso_steps,
                            pso_params=active_pso_params,
                            block_indices=pso_block_indices,
                            theta_sigma=pso_theta_sigma,
                            height_sigma=pso_height_sigma,
                            theta_init_mode=pso_theta_init_mode,
                            theta_grid_step=pso_theta_grid_step,
                            theta_grid_random_offset=pso_theta_grid_random_offset,
                            inertia=pso_inertia,
                            cognitive=pso_cognitive,
                            social=pso_social,
                        )
                    optimizer.zero_grad(set_to_none=True)

                loss, pre_rss, pre_dir, pre_ref, theta_map, isLos, loss_metrics = _compute_block_batch_loss(
                    rnet, criterion, HMatrix, Dist, RX_shift_angle, Height_map_LOS,
                    BeamAngle, BeamWidth, Locs, TXBeam, intercept_Cond_b1,
                    intercept_Cond_b2, map_xx, map_yy, height_map_mask, Obs_Angle,
                    cutoff_value, use_blocked_cutoff,
                    loss_mode=loss_mode,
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

                optimizer.zero_grad()
                loss.backward()
                if should_run_pso and pso_single_block and pso_mask_adam_to_selected_block:
                    _mask_block_parameter_grads(rnet, pso_selected_blocks, active_pso_params)
                height_grad = None
                free_height_grad = None
                theta_grad = None
                if rnet.height_blocks.grad is not None:
                    height_grad = rnet.height_blocks.grad.detach().abs().cpu().numpy()
                if rnet.free_height_map.grad is not None:
                    free_height_grad = rnet.free_height_map.grad.detach().abs().mean().cpu().item()
                if rnet.theta_blocks.grad is not None:
                    theta_grad = rnet.theta_blocks.grad.detach().abs().cpu().numpy()
                optimizer.step()

                rnet.clamp_environment_parameters()

                epoch_loss += loss.item()
                epoch_batches += 1

                if idx % 100 == 0:
                    height_map, theta_map = rnet.expand_environment()
                    print_items = [
                        "epoch:", epoch,
                        "obs:", obs_mode,
                        "idx:", idx,
                        "loss:", loss.item(),
                        "lr:", scheduler.get_last_lr(),
                        "theta:", rnet.theta_blocks.detach().cpu().numpy(),
                        "height:", rnet.height_blocks.detach().cpu().numpy(),
                        "free_mean:", rnet.free_height_map.detach().mean().cpu().item(),
                        "pso_loss:", pso_loss,
                        "pso_blocks:", pso_selected_blocks,
                        "pso_eval_batches:", pso_eval_count,
                        # "height_grad:", height_grad,
                        # "free_height_grad:", free_height_grad,
                        # "theta_grad:", theta_grad,
                    ]
                    print(*print_items)

        if save_every and epoch % save_every == 0:
            torch.save(
                rnet.state_dict(),
                f'{save_prefix}_{epoch}.pth',
                _use_new_zipfile_serialization=False,
            )

        if scheduler_step and ((epoch + 1) % scheduler_step == 0) and (epoch > 10):
            scheduler.step()

        if epoch_batches:
            print("epoch:", epoch, "mean_loss:", epoch_loss / epoch_batches)

    return rnet


if __name__ == '__main__':
    train_refnet_dense_block()
