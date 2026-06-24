import torch
import torch.nn as nn
import numpy as np
import warnings
import torch.nn.functional as F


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
            plns_m = - self.nlos_mapping(torch.log10(Dist)) + Beam_Pattern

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

        return rss, rss_los

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


class RefNet(nn.Module):
    def __init__(self):
        super(RefNet, self).__init__()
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

        self.norm_vector = nn.Parameter(torch.randn(1, 1, 64, 64), requires_grad=True)
        # self.norm_vector = Decoder_UNet()

        self.alpha_r = nn.Parameter(torch.tensor([2.0]), requires_grad=True)

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth,
                locs, TXBeam, intercept_Cond_b1, intercept_Cond_b2,
                map_xx, map_yy, HeightMap_Mask, AngleMap_for_obs, div):
        # --------------------------------------------------------------------------------------------------------------
        # 阻挡判断direct path
        Block_direct_path = torch.relu(self.obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
        isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1) * 1000)

        # 波束模式
        Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
        Beam_Pattern = self.gain_pattern(Beam_Con)

        # PL衰减
        plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
        plns_m = - self.nlos_mapping(torch.log10(Dist)) + Beam_Pattern
        # plns_m = - 250

        # 波束方向
        rss_direct = (1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m

        if div == 1:
            # ----------------------------------------------------------------------------------------------------------
            # 反射路径建模
            # 生成法向量
            # eps = torch.randn(1, 1, 4, 4, device=device)
            # obs_map_normal_norm = self.norm_vector(eps, avg=1)
            # obs_map_normal_norm = self.norm_vector
            # 法线向量
            # obs_map_normal_x = obs_map_normal_norm[0, 0, :, :].unsqueeze(0).unsqueeze(0)
            # obs_map_normal_y = obs_map_normal_norm[0, 1, :, :].unsqueeze(0).unsqueeze(0)

            # 角度版本
            obs_map_normal_norm = self.norm_vector
            obs_map_normal_x = torch.cos(obs_map_normal_norm)
            obs_map_normal_y = torch.sin(obs_map_normal_norm)
            # obs_map_normal_norm.retain_grad()

            # ----------------------------------------------------------------------------------------------------------
            # 反射方向
            # TX-OBS-RX的距离矩阵
            Dist_obs_rx = torch.sqrt((locs[:, 0].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 1].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            Dist_obs_tx = torch.sqrt((locs[:, 3].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 4].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            # 三维距离
            L_TX_RX = torch.sqrt((Dist_obs_rx * 10 + Dist_obs_tx * 10) ** 2 + (1.02 * 50 - 0.04 * 50) ** 2)

            # 高度条件
            Height_Cond = (1.02 - 0.04) / (Dist_obs_tx + Dist_obs_rx) * Dist_obs_rx + 0.04

            # 反射方向
            # 获取波束主瓣方向内的阻挡位置, 所有满足阻挡条件的位置
            xr_m = torch.relu(self.obs_map * HeightMap_Mask * TXBeam - Height_Cond)

            Mask_ref = torch.sign(xr_m)
            # Mask_ref_height = torch.tanh(xr_m * self.sclar[0])

            # Mask_is_non_block = ref_path_search_judge(locs.cpu().numpy(), HeightMap_Mask.cpu().numpy(), Mask_ref.cpu().numpy(), MapSize=[64, 64])
            # Mask_ref = Mask_ref * torch.tensor(Mask_is_non_block, device=device)

            # --------------------------------------------------------------------------------------------------------------
            # 法向量版本
            # 满足反射截距条件
            intercept_Cond_b1_x = torch.cos(intercept_Cond_b1)
            intercept_Cond_b1_y = torch.sin(intercept_Cond_b1)
            intercept_Cond_b2_x = torch.cos(intercept_Cond_b2)
            intercept_Cond_b2_y = torch.sin(intercept_Cond_b2)

            # 边界角平分向量
            Vector_mid_b1_b2_x = intercept_Cond_b1_x + intercept_Cond_b2_x
            Vector_mid_b1_b2_y = intercept_Cond_b1_y + intercept_Cond_b2_y

            L_Vector_mid_b1_b2 = torch.sqrt(Vector_mid_b1_b2_x ** 2 + Vector_mid_b1_b2_y ** 2) + (1 - Mask_ref)

            # 计算边界的偏移角
            Cos_angle_width_b1_b2 = (Vector_mid_b1_b2_x * intercept_Cond_b1_x + Vector_mid_b1_b2_y * intercept_Cond_b1_y) / L_Vector_mid_b1_b2

            # 计算法向量的偏移角
            L_obs_map_normal = torch.sqrt(obs_map_normal_x ** 2 + obs_map_normal_y ** 2) + (1 - Mask_ref)
            Cos_angle_norm_b1 = (obs_map_normal_x * Vector_mid_b1_b2_x + obs_map_normal_y * Vector_mid_b1_b2_y) / (L_obs_map_normal * L_Vector_mid_b1_b2)

            # 反射区偏移
            Angle_Condition = torch.relu(Cos_angle_width_b1_b2 - Cos_angle_norm_b1)
            Angle_Condition_gain = torch.tanh(1000 * Angle_Condition)

            # --------------------------------------------------------------------------------------------------------------

            # 反射距离衰减
            AngleMap_for_obs_r = AngleMap_for_obs.reshape(-1, 1)
            L_TX_RX_r = L_TX_RX.reshape(-1, 1)

            BeamAngle_r = BeamAngle.repeat_interleave(4096, dim=0)
            RX_shift_angle_r1 = torch.abs(AngleMap_for_obs_r - BeamAngle_r)
            RX_shift_angle_r2 = torch.abs(AngleMap_for_obs_r - np.pi / 2)

            CC_r = torch.cat((BeamAngle_r, AngleMap_for_obs_r, RX_shift_angle_r1, RX_shift_angle_r2), dim=1)

            AA_r = self.gain_pattern(CC_r)

            plos_ref_los = - self.los_mapping(torch.log10(L_TX_RX_r)) + AA_r[:, 0].unsqueeze(-1)
            plos_ref_los = plos_ref_los.reshape(locs.shape[0], 1, 64, 64)

            # 反射环境总衰减
            plos_ref_beam = ((1 - Angle_Condition_gain) * plos_ref_los + Angle_Condition_gain * - 250) * Mask_ref + (1 - Mask_ref) * (-250)

            # plos_ref_beam = (Angle_Condition_gain + plos_ref_los) * Mask_ref + (1 - Mask_ref) * (-250)
            # rss_reflection_mean = plos_ref_beam.sum(-1).sum(-1) / (64 * 64)
            rss_reflection_max = torch.max(torch.max(plos_ref_beam, dim=-1)[0], dim=-1)[0]

            # plos_ref_beam_linear = torch.pow(10, plos_ref_beam / 20)

            rss_reflection = rss_reflection_max
            # rss_reflection = (plos_ref_beam_linear * Mask_ref).sum(-1).sum(-1) + 3.1623e-13
            # rss_reflection = 20 * torch.log10(rss_reflection)

            # rss_reflection_gain = - self.ref_gain(rss_reflection)

            rss_linear = torch.pow(10, rss_direct / 20) + torch.pow(10, rss_reflection / 20)
            rss = 20 * torch.log10(rss_linear)

            # rss = rss_direct + rss_reflection

            #for i in range(locs.shape[0]):
            #    if (locs[i, 0] == 41) & (locs[i, 1] == 2):
            #        A = 1

            # 正则化约束
            Reg_Vector = obs_map_normal_norm

        else:
            rss = rss_direct
            rss_reflection = rss_direct
            Reg_Vector = 0

        return rss, rss_direct, rss_reflection, Reg_Vector, isLos_direct_path

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


# -------------------------------------------------------------------------------------------------------
class RefNet_ref(nn.Module):
    def __init__(self):
        super(RefNet_ref, self).__init__()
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
        # 波束模式
        Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
        Beam_Pattern = self.gain_pattern(Beam_Con)

        # PL衰减
        plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern

        # 直射路径
        rss = plos_m

        return rss

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


# -------------------------------------------------------------------------------------------------------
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
            # plns_m = - 130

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


class RefNet_Dense(nn.Module):
    def __init__(self):
        super(RefNet_Dense, self).__init__()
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

        self.norm_vector = nn.Parameter(torch.randn(1, 1, 64, 64), requires_grad=True)
        # self.norm_vector = Decoder_UNet()

        self.alpha_r = nn.Parameter(torch.tensor([2.0]), requires_grad=True)

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth,
                locs, TXBeam, intercept_Cond_b1, intercept_Cond_b2,
                map_xx, map_yy, HeightMap_Mask, AngleMap_for_obs, div):
        # --------------------------------------------------------------------------------------------------------------
        # 阻挡判断direct path
        obs_map = self.obs_map
        Block_direct_path = torch.relu(self.obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
        isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1))

        # 波束模式
        Beam_Con = torch.cat((BeamAngle, RX_shift_angle), dim=1)
        Beam_Pattern = self.gain_pattern(Beam_Con)

        # PL衰减
        plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
        plns_m = - self.nlos_mapping(torch.log10(Dist)) # + Beam_Pattern
        # plns_m = - 250

        # 波束方向
        rss_direct = (1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m

        if div == 1:
            # ----------------------------------------------------------------------------------------------------------
            # 反射路径建模
            # 生成法向量
            # eps = torch.randn(1, 1, 4, 4, device=device)
            # obs_map_normal_norm = self.norm_vector(eps, avg=1)
            # obs_map_normal_norm = self.norm_vector
            # 法线向量
            # obs_map_normal_x = obs_map_normal_norm[0, 0, :, :].unsqueeze(0).unsqueeze(0)
            # obs_map_normal_y = obs_map_normal_norm[0, 1, :, :].unsqueeze(0).unsqueeze(0)

            # 角度版本
            obs_map_normal_norm = self.norm_vector
            obs_map_normal_x = torch.cos(obs_map_normal_norm)
            obs_map_normal_y = torch.sin(obs_map_normal_norm)
            # obs_map_normal_norm.retain_grad()

            # ----------------------------------------------------------------------------------------------------------
            # 反射方向
            # TX-OBS-RX的距离矩阵
            Dist_obs_rx = torch.sqrt((locs[:, 0].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 1].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            Dist_obs_tx = torch.sqrt((locs[:, 3].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 4].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            # 三维距离
            L_TX_RX = torch.sqrt((Dist_obs_rx * 10 + Dist_obs_tx * 10) ** 2 + (1.02 * 50 - 0.04 * 50) ** 2)

            # 高度条件
            Height_Cond = (1.02 - 0.04) / (Dist_obs_tx + Dist_obs_rx) * Dist_obs_rx + 0.04

            # 反射方向
            # 获取波束主瓣方向内的阻挡位置, 所有满足阻挡条件的位置
            xr_m = torch.relu(self.obs_map * HeightMap_Mask * TXBeam - Height_Cond)

            Mask_ref = torch.sign(xr_m)
            # Mask_ref_height = torch.tanh(xr_m * self.sclar[0])

            # Mask_is_non_block = ref_path_search_judge(locs.cpu().numpy(), HeightMap_Mask.cpu().numpy(), Mask_ref.cpu().numpy(), MapSize=[64, 64])
            # Mask_ref = Mask_ref * torch.tensor(Mask_is_non_block, device=device)

            # --------------------------------------------------------------------------------------------------------------
            # 法向量版本
            # 满足反射截距条件
            intercept_Cond_b1_x = torch.cos(intercept_Cond_b1)
            intercept_Cond_b1_y = torch.sin(intercept_Cond_b1)
            intercept_Cond_b2_x = torch.cos(intercept_Cond_b2)
            intercept_Cond_b2_y = torch.sin(intercept_Cond_b2)

            # 边界角平分向量
            Vector_mid_b1_b2_x = intercept_Cond_b1_x + intercept_Cond_b2_x
            Vector_mid_b1_b2_y = intercept_Cond_b1_y + intercept_Cond_b2_y

            L_Vector_mid_b1_b2 = torch.sqrt(Vector_mid_b1_b2_x ** 2 + Vector_mid_b1_b2_y ** 2) + (1 - Mask_ref)

            # 计算边界的偏移角
            Cos_angle_width_b1_b2 = (Vector_mid_b1_b2_x * intercept_Cond_b1_x + Vector_mid_b1_b2_y * intercept_Cond_b1_y) / L_Vector_mid_b1_b2

            # 计算法向量的偏移角
            L_obs_map_normal = torch.sqrt(obs_map_normal_x ** 2 + obs_map_normal_y ** 2) + (1 - Mask_ref)
            Cos_angle_norm_b1 = (obs_map_normal_x * Vector_mid_b1_b2_x + obs_map_normal_y * Vector_mid_b1_b2_y) / (L_obs_map_normal * L_Vector_mid_b1_b2)

            # 反射区偏移
            Angle_Condition = torch.relu(Cos_angle_width_b1_b2 - Cos_angle_norm_b1)
            Angle_Condition_gain = torch.tanh(1000 * Angle_Condition)

            # --------------------------------------------------------------------------------------------------------------

            # 反射距离衰减
            AngleMap_for_obs_r = AngleMap_for_obs.reshape(-1, 1)
            L_TX_RX_r = L_TX_RX.reshape(-1, 1)

            BeamAngle_r = BeamAngle.repeat_interleave(4096, dim=0)
            RX_shift_angle_r1 = torch.abs(AngleMap_for_obs_r - BeamAngle_r)
            RX_shift_angle_r2 = torch.abs(AngleMap_for_obs_r - np.pi / 2)

            CC_r = torch.cat((BeamAngle_r, AngleMap_for_obs_r, RX_shift_angle_r1, RX_shift_angle_r2), dim=1)

            AA_r = self.gain_pattern(CC_r)

            plos_ref_los = - self.los_mapping(torch.log10(L_TX_RX_r)) + AA_r[:, 0].unsqueeze(-1)
            plos_ref_los = plos_ref_los.reshape(locs.shape[0], 1, 64, 64)

            # 反射环境总衰减
            plos_ref_beam = ((1 - Angle_Condition_gain) * plos_ref_los + Angle_Condition_gain * - 250) * Mask_ref + (1 - Mask_ref) * (-250)

            # plos_ref_beam = (Angle_Condition_gain + plos_ref_los) * Mask_ref + (1 - Mask_ref) * (-250)
            # rss_reflection_mean = plos_ref_beam.sum(-1).sum(-1) / (64 * 64)
            rss_reflection_max = torch.max(torch.max(plos_ref_beam, dim=-1)[0], dim=-1)[0]

            # plos_ref_beam_linear = torch.pow(10, plos_ref_beam / 20)

            rss_reflection = rss_reflection_max
            # rss_reflection = (plos_ref_beam_linear * Mask_ref).sum(-1).sum(-1) + 3.1623e-13
            # rss_reflection = 20 * torch.log10(rss_reflection)

            # rss_reflection_gain = - self.ref_gain(rss_reflection)

            rss_linear = torch.pow(10, rss_direct / 20) + torch.pow(10, rss_reflection / 20)
            rss = 20 * torch.log10(rss_linear)

            # rss = rss_direct + rss_reflection

            #for i in range(locs.shape[0]):
            #    if (locs[i, 0] == 41) & (locs[i, 1] == 2):
            #        A = 1

            # 正则化约束
            Reg_Vector = obs_map_normal_norm

        else:
            rss = rss_direct
            rss_reflection = rss_direct
            Reg_Vector = 0

        return rss, rss_direct, rss_reflection, Reg_Vector, isLos_direct_path

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


class RefNet_Dense_block(nn.Module):
    def __init__(self, block_id_map, init_theta=None, init_height=None, init_free_height=0.0,
                 use_soft_reflection_mask=False, reflection_mask_slope=20.0,
                 beam_feature_mode='full'):
        super(RefNet_Dense_block, self).__init__()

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
        self.use_soft_reflection_mask = use_soft_reflection_mask
        self.reflection_mask_slope = reflection_mask_slope
        if beam_feature_mode not in ('full', 'm'):
            raise ValueError("beam_feature_mode must be either 'full' or 'm'.")
        self.beam_feature_mode = beam_feature_mode
        gain_input_dim = 4 if beam_feature_mode == 'full' else 2

        if init_theta is None:
            init_theta = torch.zeros(self.num_blocks)
        if init_height is None:
            init_height = 0.1 * torch.ones(self.num_blocks)
        init_theta = init_theta.float().reshape(-1)
        init_height = init_height.float().reshape(-1)
        if init_theta.numel() != self.num_blocks:
            raise ValueError("init_theta length must match the number of blocks.")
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

        self.theta_blocks = nn.Parameter(init_theta.clone(), requires_grad=True)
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

        self.alpha_r = nn.Parameter(torch.tensor([2.0]), requires_grad=True)

    def direct_beam_features(self, BeamAngle, RX_shift_angle):
        if self.beam_feature_mode == 'm':
            Beam_Con = torch.cat((BeamAngle, RX_shift_angle[:, 1:3]), dim=1)
            return Beam_Con[:, 1:3]
        return torch.cat((BeamAngle, RX_shift_angle), dim=1)

    def reflection_beam_features(self, BeamAngle_r, AngleMap_for_obs_r):
        RX_shift_angle_r1 = torch.abs(AngleMap_for_obs_r - BeamAngle_r)
        RX_shift_angle_r2 = torch.abs(AngleMap_for_obs_r - np.pi / 2)

        if self.beam_feature_mode == 'm':
            CC_r = torch.cat((BeamAngle_r, RX_shift_angle_r1, RX_shift_angle_r2), dim=1)
            return CC_r[:, 1:3]

        return torch.cat((BeamAngle_r, AngleMap_for_obs_r, RX_shift_angle_r1, RX_shift_angle_r2), dim=1)

    def expand_environment(self):
        block_ids = self.block_id_map.clamp_min(0)
        theta_map = torch.remainder(self.theta_blocks[block_ids], 2 * np.pi)
        theta_map = torch.where(self.block_mask > 0, theta_map, torch.zeros_like(theta_map))
        block_height_map = self.height_blocks[block_ids]
        height_map = torch.where(self.block_mask > 0, block_height_map, self.free_height_map)

        return height_map, theta_map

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
                    value = height_map[mask].mean()
                    self.height_blocks[block_idx] = value.clamp(0, 1)

    def set_theta_from_map(self, theta_map):
        if theta_map.dim() == 2:
            theta_map = theta_map.unsqueeze(0).unsqueeze(0)
        theta_map = theta_map.to(self.theta_blocks.device)
        with torch.no_grad():
            for block_idx in range(self.num_blocks):
                mask = self.block_id_map == block_idx
                if torch.any(mask):
                    theta = theta_map[mask]
                    mean_theta = torch.atan2(torch.sin(theta).mean(), torch.cos(theta).mean())
                    self.theta_blocks[block_idx] = torch.remainder(mean_theta, 2 * np.pi)

    def clamp_environment_parameters(self):
        with torch.no_grad():
            self.height_blocks.data.clamp_(0, 1)
            self.free_height_map.data.clamp_(0, 1)
            self.theta_blocks.data.copy_(torch.remainder(self.theta_blocks.data, 2 * np.pi))

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth,
                locs, TXBeam, intercept_Cond_b1, intercept_Cond_b2,
                map_xx, map_yy, HeightMap_Mask, AngleMap_for_obs, div):
        obs_map, theta_map = self.expand_environment()

        Block_direct_path = torch.relu(obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
        isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1))

        Beam_Pattern = self.gain_pattern(self.direct_beam_features(BeamAngle, RX_shift_angle))

        plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
        plns_m = - self.nlos_mapping(torch.log10(Dist))

        rss_direct = (1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m

        if div == 1:
            obs_map_normal_x = torch.cos(theta_map)
            obs_map_normal_y = torch.sin(theta_map)

            Dist_obs_rx = torch.sqrt((locs[:, 0].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 1].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            Dist_obs_tx = torch.sqrt((locs[:, 3].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 4].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            L_TX_RX = torch.sqrt((Dist_obs_rx * 10 + Dist_obs_tx * 10) ** 2 + (1.02 * 50 - 0.04 * 50) ** 2)

            Height_Cond = (1.02 - 0.04) / (Dist_obs_tx + Dist_obs_rx) * Dist_obs_rx + 0.04

            reflection_margin = obs_map * HeightMap_Mask * TXBeam - Height_Cond
            if self.use_soft_reflection_mask:
                Mask_ref = torch.sigmoid(self.reflection_mask_slope * reflection_margin) * HeightMap_Mask * TXBeam
            else:
                xr_m = torch.relu(reflection_margin)
                Mask_ref = torch.sign(xr_m)

            intercept_Cond_b1_x = torch.cos(intercept_Cond_b1)
            intercept_Cond_b1_y = torch.sin(intercept_Cond_b1)
            intercept_Cond_b2_x = torch.cos(intercept_Cond_b2)
            intercept_Cond_b2_y = torch.sin(intercept_Cond_b2)

            Vector_mid_b1_b2_x = intercept_Cond_b1_x + intercept_Cond_b2_x
            Vector_mid_b1_b2_y = intercept_Cond_b1_y + intercept_Cond_b2_y

            L_Vector_mid_b1_b2 = torch.sqrt(Vector_mid_b1_b2_x ** 2 + Vector_mid_b1_b2_y ** 2) + (1 - Mask_ref)

            Cos_angle_width_b1_b2 = (
                Vector_mid_b1_b2_x * intercept_Cond_b1_x
                + Vector_mid_b1_b2_y * intercept_Cond_b1_y
            ) / L_Vector_mid_b1_b2

            L_obs_map_normal = torch.sqrt(obs_map_normal_x ** 2 + obs_map_normal_y ** 2) + (1 - Mask_ref)
            Cos_angle_norm_b1 = (
                obs_map_normal_x * Vector_mid_b1_b2_x
                + obs_map_normal_y * Vector_mid_b1_b2_y
            ) / (L_obs_map_normal * L_Vector_mid_b1_b2)

            Angle_Condition = torch.relu(Cos_angle_width_b1_b2 - Cos_angle_norm_b1)
            Angle_Condition_gain = torch.tanh(1000 * Angle_Condition)

            AngleMap_for_obs_r = AngleMap_for_obs.reshape(-1, 1)
            L_TX_RX_r = L_TX_RX.reshape(-1, 1)

            BeamAngle_r = BeamAngle.repeat_interleave(4096, dim=0)
            AA_r = self.gain_pattern(self.reflection_beam_features(BeamAngle_r, AngleMap_for_obs_r))

            plos_ref_los = - self.los_mapping(torch.log10(L_TX_RX_r)) + AA_r[:, 0].unsqueeze(-1)
            plos_ref_los = plos_ref_los.reshape(locs.shape[0], 1, 64, 64)

            plos_ref_beam = ((1 - Angle_Condition_gain) * plos_ref_los + Angle_Condition_gain * -250) * Mask_ref \
                + (1 - Mask_ref) * (-250)

            rss_reflection = torch.max(torch.max(plos_ref_beam, dim=-1)[0], dim=-1)[0]

            rss_linear = torch.pow(10, rss_direct / 20) + torch.pow(10, rss_reflection / 20)
            rss = 20 * torch.log10(rss_linear)

            Reg_Vector = theta_map

        else:
            rss = rss_direct
            rss_reflection = rss_direct
            Reg_Vector = theta_map

        return rss, rss_direct, rss_reflection, Reg_Vector, isLos_direct_path

# 避免过拟合，较少输入维度
class RefNet_Dense_m_block(RefNet_Dense_block):
    def __init__(self, block_id_map, init_theta=None, init_height=None, init_free_height=0.0,
                 use_soft_reflection_mask=False, reflection_mask_slope=20.0):
        super(RefNet_Dense_m_block, self).__init__(
            block_id_map=block_id_map,
            init_theta=init_theta,
            init_height=init_height,
            init_free_height=init_free_height,
            use_soft_reflection_mask=use_soft_reflection_mask,
            reflection_mask_slope=reflection_mask_slope,
            beam_feature_mode='m',
        )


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


class RefNet_Dense_m(nn.Module):
    def __init__(self):
        super(RefNet_Dense_m, self).__init__()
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

        self.norm_vector = nn.Parameter(torch.randn(1, 1, 64, 64), requires_grad=True)
        # self.norm_vector = Decoder_UNet()

        self.alpha_r = nn.Parameter(torch.tensor([2.0]), requires_grad=True)

    def forward(self, Dist, RX_shift_angle, Height_map_LOS, BeamAngle, BeamWidth,
                locs, TXBeam, intercept_Cond_b1, intercept_Cond_b2,
                map_xx, map_yy, HeightMap_Mask, AngleMap_for_obs, div):
        # --------------------------------------------------------------------------------------------------------------
        # 阻挡判断direct path
        Block_direct_path = torch.relu(self.obs_map * torch.sign(Height_map_LOS) - Height_map_LOS)
        isLos_direct_path = torch.tanh(Block_direct_path.sum(-1).sum(-1))

        # 波束模式
        Beam_Con = torch.cat((BeamAngle, RX_shift_angle[:, 1:3]), dim=1)
        Beam_Pattern = self.gain_pattern(Beam_Con[:, 1:3])

        # PL衰减
        plos_m = - self.los_mapping(torch.log10(Dist)) + Beam_Pattern
        plns_m = - self.nlos_mapping(torch.log10(Dist)) # + Beam_Pattern
        # plns_m = - 250

        # 波束方向
        rss_direct = (1 - isLos_direct_path) * plos_m + isLos_direct_path * plns_m

        '''
        for k in range(40):
            if (locs[k,0] == 25) & (locs[k,1] == 15):
                a = 1
        '''

        if div == 1:
            # ----------------------------------------------------------------------------------------------------------
            # 反射路径建模
            # 生成法向量
            # eps = torch.randn(1, 1, 4, 4, device=device)
            # obs_map_normal_norm = self.norm_vector(eps, avg=1)
            # obs_map_normal_norm = self.norm_vector
            # 法线向量
            # obs_map_normal_x = obs_map_normal_norm[0, 0, :, :].unsqueeze(0).unsqueeze(0)
            # obs_map_normal_y = obs_map_normal_norm[0, 1, :, :].unsqueeze(0).unsqueeze(0)

            # 角度版本
            obs_map_normal_norm = self.norm_vector
            obs_map_normal_x = torch.cos(obs_map_normal_norm)
            obs_map_normal_y = torch.sin(obs_map_normal_norm)
            # obs_map_normal_norm.retain_grad()

            # ----------------------------------------------------------------------------------------------------------
            # 反射方向
            # TX-OBS-RX的距离矩阵
            Dist_obs_rx = torch.sqrt((locs[:, 0].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 1].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            Dist_obs_tx = torch.sqrt((locs[:, 3].reshape(locs.shape[0], 1, 1, 1) - map_xx) ** 2
                                      + (locs[:, 4].reshape(locs.shape[0], 1, 1, 1) - map_yy) ** 2)

            # 三维距离
            L_TX_RX = torch.sqrt((Dist_obs_rx * 10 + Dist_obs_tx * 10) ** 2 + (1.02 * 50 - 0.04 * 50) ** 2)

            # 高度条件
            Height_Cond = (1.02 - 0.04) / (Dist_obs_tx + Dist_obs_rx) * Dist_obs_rx + 0.04

            # 反射方向
            # 获取波束主瓣方向内的阻挡位置, 所有满足阻挡条件的位置
            xr_m = torch.relu(self.obs_map * HeightMap_Mask * TXBeam - Height_Cond)

            Mask_ref = torch.sign(xr_m)
            # Mask_ref_height = torch.tanh(xr_m * self.sclar[0])

            # Mask_is_non_block = ref_path_search_judge(locs.cpu().numpy(), HeightMap_Mask.cpu().numpy(), Mask_ref.cpu().numpy(), MapSize=[64, 64])
            # Mask_ref = Mask_ref * torch.tensor(Mask_is_non_block, device=device)

            # --------------------------------------------------------------------------------------------------------------
            # 法向量版本
            # 满足反射截距条件
            intercept_Cond_b1_x = torch.cos(intercept_Cond_b1)
            intercept_Cond_b1_y = torch.sin(intercept_Cond_b1)
            intercept_Cond_b2_x = torch.cos(intercept_Cond_b2)
            intercept_Cond_b2_y = torch.sin(intercept_Cond_b2)

            # 边界角平分向量
            Vector_mid_b1_b2_x = intercept_Cond_b1_x + intercept_Cond_b2_x
            Vector_mid_b1_b2_y = intercept_Cond_b1_y + intercept_Cond_b2_y

            L_Vector_mid_b1_b2 = torch.sqrt(Vector_mid_b1_b2_x ** 2 + Vector_mid_b1_b2_y ** 2) + (1 - Mask_ref)

            # 计算边界的偏移角
            Cos_angle_width_b1_b2 = (Vector_mid_b1_b2_x * intercept_Cond_b1_x + Vector_mid_b1_b2_y * intercept_Cond_b1_y) / L_Vector_mid_b1_b2

            # 计算法向量的偏移角
            L_obs_map_normal = torch.sqrt(obs_map_normal_x ** 2 + obs_map_normal_y ** 2) + (1 - Mask_ref)
            Cos_angle_norm_b1 = (obs_map_normal_x * Vector_mid_b1_b2_x + obs_map_normal_y * Vector_mid_b1_b2_y) / (L_obs_map_normal * L_Vector_mid_b1_b2)

            # 反射区偏移
            Angle_Condition = torch.relu(Cos_angle_width_b1_b2 - Cos_angle_norm_b1)
            Angle_Condition_gain = torch.tanh(1000 * Angle_Condition)

            # --------------------------------------------------------------------------------------------------------------

            # 反射距离衰减
            AngleMap_for_obs_r = AngleMap_for_obs.reshape(-1, 1)
            L_TX_RX_r = L_TX_RX.reshape(-1, 1)

            BeamAngle_r = BeamAngle.repeat_interleave(4096, dim=0)
            RX_shift_angle_r1 = torch.abs(AngleMap_for_obs_r - BeamAngle_r)
            RX_shift_angle_r2 = torch.abs(AngleMap_for_obs_r - np.pi / 2)

            CC_r = torch.cat((BeamAngle_r, RX_shift_angle_r1, RX_shift_angle_r2), dim=1)

            AA_r = self.gain_pattern(CC_r[:, 1:3])

            plos_ref_los = - self.los_mapping(torch.log10(L_TX_RX_r)) + AA_r[:, 0].unsqueeze(-1)
            plos_ref_los = plos_ref_los.reshape(locs.shape[0], 1, 64, 64)

            # 反射环境总衰减
            plos_ref_beam = ((1 - Angle_Condition_gain) * plos_ref_los + Angle_Condition_gain * - 250) * Mask_ref + (1 - Mask_ref) * (-250)

            # plos_ref_beam = (Angle_Condition_gain + plos_ref_los) * Mask_ref + (1 - Mask_ref) * (-250)
            # rss_reflection_mean = plos_ref_beam.sum(-1).sum(-1) / (64 * 64)
            rss_reflection_max = torch.max(torch.max(plos_ref_beam, dim=-1)[0], dim=-1)[0]

            # plos_ref_beam_linear = torch.pow(10, plos_ref_beam / 20)

            rss_reflection = rss_reflection_max
            # rss_reflection = (plos_ref_beam_linear * Mask_ref).sum(-1).sum(-1) + 3.1623e-13
            # rss_reflection = 20 * torch.log10(rss_reflection)

            # rss_reflection_gain = - self.ref_gain(rss_reflection)

            rss_linear = torch.pow(10, rss_direct / 20) + torch.pow(10, rss_reflection / 20)
            rss = 20 * torch.log10(rss_linear)

            # rss = rss_direct + rss_reflection

            #for i in range(locs.shape[0]):
            #    if (locs[i, 0] == 41) & (locs[i, 1] == 2):
            #        A = 1

            # 正则化约束
            Reg_Vector = obs_map_normal_norm

        else:
            rss = rss_direct
            rss_reflection = rss_direct
            Reg_Vector = 0

        return rss, rss_direct, rss_reflection, Reg_Vector, isLos_direct_path

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


def get_rot_mat(theta):
    theta = torch.tensor(theta)
    return torch.tensor([[torch.cos(theta), -torch.sin(theta), 0],
                         [torch.sin(theta), torch.cos(theta), 0]])


def rot_img(x, rot_mat, dtype):
    #rot_mat = get_rot_mat(theta)[None, ...].type(dtype).repeat(x.shape[0], 1, 1)
    grid = F.affine_grid(rot_mat, x.size(), align_corners=True).type(dtype)
    x = F.grid_sample(x, grid, align_corners=True)
    return x


def rot_img_padding(x, rot_mat, dtype):
    grid = F.affine_grid(rot_mat, [x.size(dim=0), 1, 64, 64], align_corners=True).type(dtype)
    x = F.grid_sample(x, grid, align_corners=True)
    return x


class RefNet_Scattering_Sim(nn.Module):
    def __init__(self):
        super(RefNet_Scattering_Sim, self).__init__()
        self.obs_map = nn.Parameter(torch.zeros(1, 1, 64, 64), requires_grad=False)

        # Shadowing Net
        b1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        b2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        b3 = nn.Sequential(
            Inception(192, 64, (96, 128), (16, 32), 32),
            Inception(256, 128, (128, 192), (32, 96), 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Flatten()
        )

        self.spatial_cnn = nn.Sequential(
            b1,
            b2,
            b3,
            nn.Linear(480 * 4 * 4, 13),
        )

        # scatter加权层，定义3x1卷积，padding=1
        self.scatter_output = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)

    def forward(self, Radio_rss, Radio_ref, S_HeiMaps, RotAngle, Transl, Scalr, Scatter_gate, isLos=None):
        # --------------------------------------------------------------------------------------------------------------
        # 散射模块
        xo = self.obs_map * torch.sign(S_HeiMaps)
        # Shadowing
        xo = rot_img(xo, Transl, xo.dtype)
        xo = rot_img(xo, RotAngle, xo.dtype)
        xo = rot_img_padding(xo, Scalr, xo.dtype)
        pl_s = self.spatial_cnn(xo)
        pl_s_gate = self.scatter_output((pl_s * Scatter_gate[:, :, 0]).unsqueeze(1)) * Scatter_gate[:, :, 1].unsqueeze(1)
        rss_scatter = torch.sum(pl_s_gate, dim=2)

        # rss_linear = torch.pow(10, Radio_rss / 20) + torch.pow(10, rss_scatter / 20)
        # rss = 20 * torch.log10(rss_linear)
        # weights = torch.where(Radio_rss > -130, 0, 1)
        rss = Radio_rss + isLos * rss_scatter
        # rss = Radio_rss + rss_scatter

        return rss, rss_scatter

    def initialize(self, initial_map):  # 初始化模型参数
        self.obs_map.data = initial_map


# 网络配置：散射模型
class Inception(nn.Module):
    # c1--c4是每条路径的输出通道数
    def __init__(self, in_channels, c1, c2, c3, c4, **kwargs):
        super(Inception, self).__init__(**kwargs)
        # 线路1，单1x1卷积层
        self.p1_1 = nn.Conv2d(in_channels, c1, kernel_size=1)
        # 线路2，1x1卷积层后接3x3卷积层
        self.p2_1 = nn.Conv2d(in_channels, c2[0], kernel_size=1)
        self.p2_2 = nn.Conv2d(c2[0], c2[1], kernel_size=3, padding=1)
        # 线路3，1x1卷积层后接5x5卷积层
        self.p3_1 = nn.Conv2d(in_channels, c3[0], kernel_size=1)
        self.p3_2 = nn.Conv2d(c3[0], c3[1], kernel_size=5, padding=2)
        # 线路4，3x3最大汇聚层后接1x1卷积层
        self.p4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.p4_2 = nn.Conv2d(in_channels, c4, kernel_size=1)

    def forward(self, x):
        p1 = F.relu(self.p1_1(x))
        p2 = F.relu(self.p2_2(F.relu(self.p2_1(x))))
        p3 = F.relu(self.p3_2(F.relu(self.p3_1(x))))
        p4 = F.relu(self.p4_2(self.p4_1(x)))
        # 在通道维度上连结输出
        return torch.cat((p1, p2, p3, p4), dim=1)


# 判断主瓣内所有障碍物点的反射条件
def ref_path_search_judge(locs, obs_map, block_map, MapSize):
    # 每个障碍物的阻挡情况，只考虑没有遮挡的链路
    Mask_ref_of_obs = np.zeros_like(block_map)

    loc = locs.copy()

    for i in range(block_map.shape[0]):
        rx = loc[i, 0:3].reshape(1, -1)
        tx = loc[i, 3:6].reshape(1, -1)
        Vir_loc = np.zeros([1, 9])
        Vir_loc[0, 6:9] = tx
        Vir_loc[0, 0:3] = rx
        for x in range(0, MapSize[0]):
            for y in range(0, MapSize[1]):
                if (block_map[i, 0, x, y] != 0):
                    Vir_loc[0, 3] = x
                    Vir_loc[0, 4] = y
                    Vir_loc[0, 5] = obs_map[0, 0, x, y]

                    # 平行的情况不可能存在反射
                    if (Vir_loc[0, 0] - Vir_loc[0, 3]) * (Vir_loc[0, 7] - Vir_loc[0, 4]) == (Vir_loc[0, 1] - Vir_loc[0, 4]) * (Vir_loc[0, 6] - Vir_loc[0, 3]):
                        continue

                    # 判断链路阻挡情况
                    Height_Map_tx_obs = loc_pair_to_map_line(Vir_loc[0, 3:9], [64, 64])
                    isblocked_tx = np.maximum((obs_map - Height_Map_tx_obs) * np.sign(Height_Map_tx_obs), 0).sum()

                    Height_Map_obs_rx = loc_pair_to_map_line(Vir_loc[0, 0:6], [64, 64])
                    isblocked_rx = np.maximum((obs_map - Height_Map_obs_rx) * np.sign(Height_Map_obs_rx), 0).sum()
                    '''
                    if np.sqrt((Vir_loc[0, 0] - Vir_loc[0, 3])**2 + (Vir_loc[0, 1] - Vir_loc[0, 4])**2) == 0.0:
                        Bound = 0
                    else:
                        Bound = (1.5 ** (1/2)) * (Vir_loc[0, 5] - Vir_loc[0, 2]) / np.sqrt((Vir_loc[0, 0] - Vir_loc[0, 3])**2 + (Vir_loc[0, 1] - Vir_loc[0, 4])**2)
                    '''
                    if (isblocked_rx <= 0) & (isblocked_tx <= 0):  # 留一定阈值
                        # 反射位置
                        Mask_ref_of_obs[i, 0, x, y] = 1

    return Mask_ref_of_obs


# Gen Line Map Single Function
def loc_pair_to_map_line(loc, map_size):

    # Initialize the map
    Position_map = np.zeros(map_size)
    Height_map = np.zeros(map_size)

    loc_u = loc[0:3]
    loc_d = loc[3:6]

    # Determine resolution for map
    # resolution_x = (max_x - min_x + 1) / map_size[0]
    # resolution_y = (max_y - min_y + 1) / map_size[1]

    # Determine relative position in map
    pos_u = loc_u.copy()
    pos_d = loc_d.copy()

    # pos_u[0] = np.floor((pos_u[0] - min_x) / resolution_x)
    # pos_u[1] = np.floor((pos_u[1] - min_y) / resolution_y)
    # pos_d[0] = np.floor((pos_d[0] - min_x) / resolution_x)
    # pos_d[1] = np.floor((pos_d[1] - min_y) / resolution_y)

    # Generate propagation path
    # 1. direct path
    if (pos_u[1] == pos_d[1]) | (pos_u[0] == pos_d[0]):
        k1 = 0
    else:
        k1 = (pos_u[1] - pos_d[1]) / (pos_u[0] - pos_d[0])
    b1 = pos_u[1] - pos_u[0] * k1
    if (pos_u[0] == pos_d[0]) & (pos_u[1] == pos_d[1]):
        k2 = 0
    else:
        k2 = (pos_d[2] - pos_u[2]) / np.sqrt((pos_u[0] - pos_d[0]) ** 2 + (pos_u[1] - pos_d[1]) ** 2)
    b2 = pos_u[2]

    # 边界
    if pos_u[0] - pos_d[0] > 0:
        id1 = pos_d[0]
        id2 = pos_u[0]
    elif pos_u[0] - pos_d[0] < 0:
        id1 = pos_u[0]
        id2 = pos_d[0]
    else:
        if pos_u[1] > pos_d[1]:
            id1 = pos_d[1]
            id2 = pos_u[1]
        else:
            id1 = pos_u[1]
            id2 = pos_d[1]

    # Two case
    if pos_u[0] != pos_d[0]:
        for i in range(int(id1)+1, int(id2)): # 不包括UE和UAV
        # for i in range(int(id1), int(id2) + 1):
            x = i
            y = k1 * x + b1
            x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
            y = int(np.floor(y))
            if (y < 0) | (y >= 64) | (x < 0) | (x >= 64):
                continue
            else:
                z = k2 * x2 + b2
                Position_map[x, y] = 1
                Height_map[x, y] = z

        # ---------------------
        # y轴插值
        if pos_u[1] > pos_d[1]:
            idy1 = pos_d[1]
            idy2 = pos_u[1]
        else:
            idy1 = pos_u[1]
            idy2 = pos_d[1]
        if idy1 != idy2:
            # for i in range(int(idy1), int(idy2) + 1):
            for i in range(int(idy1) + 1, int(idy2)):  # 不包括UE和UAV
                y = i
                x = (y - b1) / k1
                x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                x = int(np.floor(x))
                if (x < 0) | (x >= 64) | (y < 0) | (y >= 64):
                    continue
                else:
                    if Position_map[x, y] == 1:
                        continue
                    else:
                        z = k2 * x2 + b2
                        Position_map[x, y] = 1
                        Height_map[x, y] = z
    else:
        if pos_u[1] == pos_d[1]:
            x = int(pos_d[0])
            y = int(pos_d[1])
            z = pos_d[2]
            Position_map[x, y] = 1
            Height_map[x, y] = z
        else:
            # for i in range(int(id1), int(id2) + 1):
            for i in range(int(id1) + 1, int(id2)):  # 不包括UE和UAV
                x = int(pos_u[0])
                y = i
                if (y < 0) | (y >= 64) | (x < 0) | (x >= 64):
                    continue
                else:
                    x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                    z = k2 * x2 + b2
                    Position_map[x, y] = 1
                    Height_map[x, y] = z

    return Height_map

