import torch
import torch.nn as nn
import numpy as np
import warnings

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------------------------------------------------
# 设置标志变量
warning_flag = 0


def custom_warning_handler(message, category, filename, lineno, file=None, line=None):
    global warning_flag
    # 在警告处理程序中设置标志变量为1
    warning_flag = 1
    print("捕获到警告:", message)


# 设置警告处理程序
warnings.showwarning = custom_warning_handler
# ----------------------------------------------------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    def __init__(self):
        super(ResidualBlock, self).__init__()

        self.Map1 = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )

        self.Map2 = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )

        self.Map3 = nn.Sequential(
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 12),
        )

        self.Map4 = nn.Sequential(
            nn.Linear(16, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        X1 = self.Map1(x)
        X2 = self.Map2(torch.cat((X1, x), dim=1))
        X3 = self.Map3(torch.cat((X2, x), dim=1))
        X4 = self.Map4(torch.cat((X3, x), dim=1))

        return X4


class RssNet(nn.Module):
    def __init__(self):
        super(RssNet, self).__init__()
        self.obs_map = nn.Parameter(torch.zeros(1, 1, 64, 64), requires_grad=True)

        self.los_mapping = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.nlos_mapping = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.gain_pattern = ResidualBlock()

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth, Los=0):

        # --------------------------------------------------------------------------------------------------------------
        # 阻挡判断direct path
        if Los == 0:
            Block_direct_path = torch.relu(self.obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
            isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1) * 1000)

            # 波束模式
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
            Beam_Pattern = self.gain_pattern(Beam_Con)

            # PL衰减
            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            # plns_m = - self.nlos_mapping(torch.log10(Dist)) + Beam_Pattern
            plns_m = - 250

            # 波束方向
            rss_beam_m = ((1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m)

        else:
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
            Beam_Pattern = self.gain_pattern(Beam_Con)
            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            rss_beam_m = plos_m

        # 直射路径
        rss = rss_beam_m
        rss_los = plos_m

        return rss, rss_los, isLos_direct_path

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


class RssNet_Dense_block(nn.Module):
    def __init__(self, block_id_map, init_height=None, init_free_height=1.0, beam_feature_mode='full'):
        super(RssNet_Dense_block, self).__init__()

        if block_id_map.dim() == 2:
            block_id_map = block_id_map.unsqueeze(0).unsqueeze(0)
        block_id_map = block_id_map.long()
        block_mask = (block_id_map >= 0).float()
        active_ids = block_id_map[block_id_map >= 0]
        if active_ids.numel() == 0:
            raise ValueError("block_id_map must contain at least one non-negative block id.")

        self.register_buffer("block_id_map", block_id_map)
        self.register_buffer("block_mask", block_mask)
        self.num_blocks = int(active_ids.max().item()) + 1

        if beam_feature_mode not in ('full', 'm'):
            raise ValueError("beam_feature_mode must be either 'full' or 'm'.")
        self.beam_feature_mode = beam_feature_mode
        gain_input_dim = 4 if beam_feature_mode == 'full' else 2

        if init_height is None:
            init_height = torch.ones(self.num_blocks)
        init_height = init_height.float().reshape(-1)
        if init_height.numel() != self.num_blocks:
            raise ValueError("init_height length must match the number of blocks.")

        if torch.is_tensor(init_free_height):
            free_height_map = init_free_height.float()
            if free_height_map.dim() == 2:
                free_height_map = free_height_map.unsqueeze(0).unsqueeze(0)
            elif free_height_map.dim() == 3:
                free_height_map = free_height_map.unsqueeze(0)
            if free_height_map.shape != block_id_map.shape:
                raise ValueError("init_free_height map shape must match block_id_map shape.")
        else:
            free_height_map = torch.full_like(block_mask, float(init_free_height))

        self.height_blocks = nn.Parameter(init_height.clone().clamp(0, 1), requires_grad=True)
        self.free_height_map = nn.Parameter(free_height_map.clone().clamp(0, 1), requires_grad=True)

        self.los_mapping = GainBlock()
        self.nlos_mapping = GainBlock()

        self.gain_pattern = nn.Sequential(
            nn.Linear(gain_input_dim, 32),
            nn.ReLU(),
            DenseBlock(),
            DenseBlock(),
            DenseBlock(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def direct_beam_features(self, BeamAngle, RX_shift_angle):
        if self.beam_feature_mode == 'm':
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle[:, 1:3]), dim=1)
            return Beam_Con[:, 1:3]
        return torch.cat((BeamAngle, RX_shift_angle), dim=1)

    def expand_height_map(self):
        block_ids = self.block_id_map.clamp_min(0)
        block_height_map = self.height_blocks[block_ids]
        return torch.where(self.block_mask > 0, block_height_map, self.free_height_map)

    def expand_environment(self):
        return self.expand_height_map()

    def set_height_from_map(self, height_map):
        if height_map.dim() == 2:
            height_map = height_map.unsqueeze(0).unsqueeze(0)
        elif height_map.dim() == 3:
            height_map = height_map.unsqueeze(0)
        height_map = height_map.to(self.height_blocks.device)
        with torch.no_grad():
            self.free_height_map.copy_(height_map.clamp(0, 1))
            for block_idx in range(self.num_blocks):
                mask = self.block_id_map == block_idx
                if torch.any(mask):
                    self.height_blocks[block_idx] = height_map[mask].mean().clamp(0, 1)

    def initialize(self, initial_map):
        self.set_height_from_map(initial_map)

    def clamp_height_parameters(self):
        with torch.no_grad():
            self.height_blocks.data.clamp_(0, 1)
            self.free_height_map.data.clamp_(0, 1)

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth, Los=0):
        obs_map = self.expand_height_map()

        if Los == 0:
            Block_direct_path = torch.relu(obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
            isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1))

            Beam_Pattern = self.gain_pattern(self.direct_beam_features(BeamAngle, RX_shift_angle))

            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            plns_m = - self.nlos_mapping(torch.log10(Dist)) + Beam_Pattern

            rss_beam_m = ((1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m)

        else:
            Beam_Pattern = self.gain_pattern(self.direct_beam_features(BeamAngle, RX_shift_angle))
            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            rss_beam_m = plos_m
            isLos_direct_path = 0

        rss = rss_beam_m
        rss_los = plos_m

        return rss, rss_los, isLos_direct_path


class RssNet_Dense_m_block(RssNet_Dense_block):
    def __init__(self, block_id_map, init_height=None, init_free_height=1.0):
        super(RssNet_Dense_m_block, self).__init__(
            block_id_map=block_id_map,
            init_height=init_height,
            init_free_height=init_free_height,
            beam_feature_mode='m',
        )


class RssNet_ref(nn.Module):
    def __init__(self):
        super(RssNet_ref, self).__init__()
        self.obs_map = nn.Parameter(torch.zeros(1, 1, 64, 64), requires_grad=True)

        self.los_mapping = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.nlos_mapping = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.gain_pattern = ResidualBlock()

    def forward(self, Dist, RX_shift_angle, BeamAngle, BeamWidth):
        # 波束模式
        Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
        Beam_Pattern = self.gain_pattern(Beam_Con)

        # PL衰减
        plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern

        # 直射路径
        rss = plos_m
        rss_los = plos_m

        return rss, rss_los

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


class DenseBlock(nn.Module):
    def __init__(self):
        super(DenseBlock, self).__init__()

        self.NN1 = nn.Sequential(
            nn.Linear(32, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        self.NN2 = nn.Sequential(
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )

        self.NN3 = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )

        self.NN4 = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
        )

        self.NN5 = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )

        self.Pool = nn.MaxPool1d(kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        X1 = self.NN1(x)
        X2 = self.NN2(torch.cat((x, X1), dim=1))
        X3 = self.NN3(torch.cat((x, X1, X2), dim=1))
        X4 = self.NN4(torch.cat((x, X1, X2, X3), dim=1))
        X5 = self.NN5(X4)
        X5 = X5.unsqueeze(1)
        X6 = self.Pool(X5)
        X6 = X6.squeeze(1)

        return X6


class GainBlock(nn.Module):
    def __init__(self):
        super(GainBlock, self).__init__()

        self.Den = DenseBlock()

        self.NN1 = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(inplace=True),
        )

        self.NN2 = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )

        self.NN3 = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )

        self.NN4 = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )

        self.NN5 = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        X1 = self.NN1(x)
        X2 = self.NN2(X1)
        X3 = self.Den(X2)
        X4 = self.NN3(X3) + X1
        X5 = self.NN4(X4) + X2
        X6 = self.NN5(X5)

        return X6


class RssNet_Dense(nn.Module):
    def __init__(self):
        super(RssNet_Dense, self).__init__()
        self.obs_map = nn.Parameter(torch.zeros(1, 1, 64, 64), requires_grad=True)

        self.los_mapping = GainBlock()

        self.nlos_mapping = GainBlock()

        self.gain_pattern = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            DenseBlock(),
            DenseBlock(),
            DenseBlock(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth, Los=0):

        # --------------------------------------------------------------------------------------------------------------
        # 阻挡判断direct path
        if Los == 0:
            Block_direct_path = torch.relu(self.obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
            isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1))

            # 波束模式
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
            Beam_Pattern = self.gain_pattern(Beam_Con)

            # PL衰减
            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            plns_m = - self.nlos_mapping(torch.log10(Dist)) + Beam_Pattern
            # plns_m = - 150

            # 波束方向
            rss_beam_m = ((1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m)

        else:
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
            Beam_Pattern = self.gain_pattern(Beam_Con)
            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            rss_beam_m = plos_m
            isLos_direct_path = 0

        # 直射路径
        rss = rss_beam_m
        rss_los = plos_m

        return rss, rss_los, isLos_direct_path

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


# 避免过拟合，较少输入维度
class RssNet_Dense_m(nn.Module):
    def __init__(self):
        super(RssNet_Dense_m, self).__init__()
        self.obs_map = nn.Parameter(torch.zeros(1, 1, 64, 64), requires_grad=True)

        self.los_mapping = GainBlock()

        self.nlos_mapping = GainBlock()

        self.gain_pattern = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            DenseBlock(),
            DenseBlock(),
            DenseBlock(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth, Los=0):

        # --------------------------------------------------------------------------------------------------------------
        # 阻挡判断direct path
        if Los == 0:
            Block_direct_path = torch.relu(self.obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
            isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1))

            # 波束模式
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle[:, 1:3]), dim=1)
            Beam_Pattern = self.gain_pattern(Beam_Con[:, 1:3])

            # PL衰减
            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            plns_m = - self.nlos_mapping(torch.log10(Dist)) + Beam_Pattern
            # plns_m = - 150

            # 波束方向
            rss_beam_m = ((1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m)

        else:
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle[:, 1:3]), dim=1)
            Beam_Pattern = self.gain_pattern(Beam_Con[:, 1:3])
            plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
            rss_beam_m = plos_m
            isLos_direct_path = 0

        # 直射路径
        rss = rss_beam_m
        rss_los = plos_m

        return rss, rss_los, isLos_direct_path

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map



