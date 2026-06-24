from torch.utils.data import Dataset
import os
import numpy as np
import torch
from scipy.io import savemat, loadmat


def _resolve_preprocessed_path(file_name):
    if os.path.isabs(file_name):
        return file_name
    cwd_path = os.path.abspath(file_name)
    if os.path.exists(cwd_path):
        return cwd_path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name)


def load_or_generate_intercept_conditions(locs, file_b1, file_b2, MapSize=[64, 64]):
    path_b1 = _resolve_preprocessed_path(file_b1)
    path_b2 = _resolve_preprocessed_path(file_b2)
    if os.path.exists(path_b1) and os.path.exists(path_b2):
        print('intercept condition cache found; loading:')
        print('  ', path_b1)
        print('  ', path_b2)
        return np.load(path_b1), np.load(path_b2)

    print('intercept condition cache not found; generating now.')
    print('This preprocessing may take some time for large datasets, but it will be saved and reused next time.')
    print('  ', path_b1)
    print('  ', path_b2)
    intercept_b1, intercept_b2 = gen_intercept_cond_with_loc(locs, MapSize=MapSize)
    os.makedirs(os.path.dirname(path_b1), exist_ok=True)
    os.makedirs(os.path.dirname(path_b2), exist_ok=True)
    np.save(path_b1, intercept_b1)
    np.save(path_b2, intercept_b2)
    return intercept_b1, intercept_b2


class LargeDataset_EnvNew(Dataset):
    def __init__(self, file_path, seed=1, Env=1):
        # Load Matlab Data
        # 数据格式[RX;TX;Dist;gain;Angle;Idx;beamwidth1;beamwidth2]
        All_data = loadmat(file_path)
        self.H_Matrix_DFT = All_data['RadioMap_Beam_All']
        self.Map = All_data['CityMap']

        if Env == 1:
            self.result_rss = loadmat('models/ReRadioMap_NewEnv1m.mat')['RSS_pre']
            self.result_ref = loadmat('models/ReRadioMap_NewEnv1m.mat')['RSS_ref']
            self.result_map = loadmat('models/ReRadioMap_NewEnv1m.mat')['ObsMapH']
            self.result_los = loadmat('models/ReRadioMap_NewEnv1m.mat')['Islos']
        elif Env == 2:
            self.result_rss = loadmat('models/ReRadioMap_NewEnv2m.mat')['RSS_pre']
            self.result_ref = loadmat('models/ReRadioMap_NewEnv2m.mat')['RSS_ref']
            self.result_map = loadmat('models/ReRadioMap_NewEnv2m.mat')['ObsMapH']
            self.result_los = loadmat('models/ReRadioMap_NewEnv2m.mat')['Islos']
        elif Env == 3:
            self.result_rss = loadmat('models/ReRadioMap_NewEnv3m.mat')['RSS_pre']
            self.result_ref = loadmat('models/ReRadioMap_NewEnv3m.mat')['RSS_ref']
            self.result_map = loadmat('models/ReRadioMap_NewEnv3m.mat')['ObsMapH']
            self.result_los = loadmat('models/ReRadioMap_NewEnv3m.mat')['Islos']
        elif Env == 4:
            self.result_rss = loadmat('models/ReRadioMap_NewEnv4m.mat')['RSS_pre']
            self.result_ref = loadmat('models/ReRadioMap_NewEnv4m.mat')['RSS_ref']
            self.result_map = loadmat('models/ReRadioMap_NewEnv4m.mat')['ObsMapH']
            self.result_los = loadmat('models/ReRadioMap_NewEnv4m.mat')['Islos']

        # 坐标网格化
        self.H_Matrix_DFT[:, 0] = self.H_Matrix_DFT[:, 0] / 10 - 1
        self.H_Matrix_DFT[:, 1] = self.H_Matrix_DFT[:, 1] / 10 - 1
        self.H_Matrix_DFT[:, 2] = self.H_Matrix_DFT[:, 2] / 50
        self.H_Matrix_DFT[:, 3] = self.H_Matrix_DFT[:, 3] / 10 - 1
        self.H_Matrix_DFT[:, 4] = self.H_Matrix_DFT[:, 4] / 10 - 1
        self.H_Matrix_DFT[:, 5] = self.H_Matrix_DFT[:, 5] / 50

        self.RadioMap = self.H_Matrix_DFT
        self.RadioMap_rss = self.result_rss
        self.RadioMap_ref = self.result_ref
        self.RadioMap_los = self.result_los

        self.RadioMap_ref[:, 6:7] = self.RadioMap_los
        # --------------------------------------------------------------------------------------------------------------

        Locs = self.RadioMap[:, :6]
        self.S_HeiMaps, self.RotAngle, self.Transl, self.Scalr = GenFeatureForLargeDataset(Locs, MapSize=[64, 64])
        # 生成散射的控制门
        self.Scatter_gate = gen_mask_for_scatter_gating_net(self.RadioMap[:, 9:10])

    def __len__(self):
        return self.RadioMap.shape[0]

    def __getitem__(self, index):
        return torch.tensor(self.RadioMap[index]).float(), torch.tensor(self.RadioMap_rss[index]).float(), \
               torch.tensor(self.RadioMap_ref[index]).float(), \
               torch.tensor(self.Scatter_gate[index]).float(), \
               self.S_HeiMaps[index], self.RotAngle[index], self.Transl[index], self.Scalr[index],


class LargeDataset_Extra(Dataset):
    def __init__(self, file_path, fraction=None, seed=1, phase='train', mode='s1'):
        # Load Matlab Data
        # 数据格式[RX;TX;Dist;gain;Angle;Idx;beamwidth1;beamwidth2]
        All_data = loadmat(file_path)
        self.H_Matrix_DFTT = All_data['RadioMap_Beam_All']
        self.Map = All_data['CityMap_Mask']

        self.result_rss = loadmat('outmodel/ReRadioMap_TX1_All_NBP.mat')['RSS_pre']
        self.result_ref = loadmat('outmodel/ReRadioMap_TX1_All_NBP.mat')['RSS_ref']
        self.result_map = loadmat('outmodel/ReRadioMap_TX1_All_NBP.mat')['ObsMapH']

        # TX1的全部数据
        I = (self.H_Matrix_DFTT[:, 12] == 1)
        self.H_Matrix_DFTT = self.H_Matrix_DFTT[I, :]

        # 坐标网格化
        self.H_Matrix_DFTT[:, 0] = self.H_Matrix_DFTT[:, 0] / 10 - 1
        self.H_Matrix_DFTT[:, 1] = self.H_Matrix_DFTT[:, 1] / 10 - 1
        self.H_Matrix_DFTT[:, 2] = self.H_Matrix_DFTT[:, 2] / 50
        self.H_Matrix_DFTT[:, 3] = self.H_Matrix_DFTT[:, 3] / 10 - 1
        self.H_Matrix_DFTT[:, 4] = self.H_Matrix_DFTT[:, 4] / 10 - 1
        self.H_Matrix_DFTT[:, 5] = self.H_Matrix_DFTT[:, 5] / 50

        # --------------------------------------------------------------------------------------------------------------
        if phase == 'train':
            if mode == 's1':
                I = ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 3)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 5)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 7)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 9)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 12)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 13)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 15))
                self.H_Train = self.H_Matrix_DFTT[I, :]
                self.result_rss1 = self.result_rss[I, :]
                self.result_ref1 = self.result_ref[I, :]
            else:
                I = ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 3)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 4)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 5)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 6)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 7)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 8)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 9)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 10))
                self.H_Train = self.H_Matrix_DFTT[I, :]
                self.result_rss1 = self.result_rss[I, :]
                self.result_ref1 = self.result_ref[I, :]
        else:
            if mode == 's1':
                I = ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 4)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 6)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 8)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 11)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 14))
                self.H_Test = self.H_Matrix_DFTT[I, :]
                self.result_rss1 = self.result_rss[I, :]
                self.result_ref1 = self.result_ref[I, :]
            else:
                I = ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 11)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 12)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 13)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 14)) \
                    | ((self.H_Matrix_DFTT[:, 12] == 1) & (self.H_Matrix_DFTT[:, 9] == 15))
                self.H_Test = self.H_Matrix_DFTT[I, :]
                self.result_rss1 = self.result_rss[I, :]
                self.result_ref1 = self.result_ref[I, :]

        if phase == 'train':
            self.H_Matrix_DFT = self.H_Train
            # 数据清洗
            I = (self.H_Matrix_DFT[:, 4] != self.H_Matrix_DFT[:, 1])
            self.RadioMap = self.H_Matrix_DFT[I, :]
            self.RadioMap_rss = self.result_rss1[I, :]
            self.RadioMap_ref = self.result_ref1[I, :]
        else:
            self.H_Matrix_DFT = self.H_Test
            self.RadioMap = self.H_Matrix_DFT
            self.RadioMap_rss = self.result_rss1
            self.RadioMap_ref = self.result_ref1
        # --------------------------------------------------------------------------------------------------------------

        Locs = self.RadioMap[:, :6]
        self.S_HeiMaps, self.RotAngle, self.Transl, self.Scalr = GenFeatureForLargeDataset(Locs, MapSize=[64, 64])
        # 生成散射的控制门
        self.Scatter_gate = gen_mask_for_scatter_gating_net(self.RadioMap[:, 9:10])

    def __len__(self):
        return self.RadioMap.shape[0]

    def __getitem__(self, index):
        return torch.tensor(self.RadioMap[index]).float(), torch.tensor(self.RadioMap_rss[index]).float(), \
               torch.tensor(self.RadioMap_ref[index]).float(), \
               torch.tensor(self.Scatter_gate[index]).float(), \
               self.S_HeiMaps[index], self.RotAngle[index], self.Transl[index], self.Scalr[index],


class LargeDataset_Simp(Dataset):
    def __init__(self, file_path, fraction=None, seed=1, phase='train'):
        # Load Matlab Data
        # 数据格式[RX;TX;Dist;gain;Angle;Idx;beamwidth1;beamwidth2]
        All_data = loadmat(file_path)
        self.H_Matrix_DFTT = All_data['RadioMap_Beam_All']
        self.Map = All_data['CityMap_Mask']

        if phase == 'train':
            self.result_rss = loadmat('outmodel/ReRadioMap_train_mtx03_NBP.mat')['RSS_pre']
            self.result_ref = loadmat('outmodel/ReRadioMap_train_mtx03_NBP.mat')['RSS_ref']
            self.result_map = loadmat('outmodel/ReRadioMap_train_mtx03_NBP.mat')['ObsMapH']
        else:
            self.result_rss = loadmat('outmodel/ReRadioMap_test_4n6_NBP.mat')['RSS_pre']
            self.result_ref = loadmat('outmodel/ReRadioMap_test_4n6_NBP.mat')['RSS_ref']
            self.result_map = loadmat('outmodel/ReRadioMap_test_4n6_NBP.mat')['ObsMapH']

        # --------------------------------------------------------------------------------------------------------------
        # 测试集
        I = (self.H_Matrix_DFTT[:, 12] == 4) | (self.H_Matrix_DFTT[:, 12] == 6)
        # I = (self.H_Matrix_DFTT[:, 12] == 2) | (self.H_Matrix_DFTT[:, 12] == 4) \
        #    | (self.H_Matrix_DFTT[:, 12] == 6) | (self.H_Matrix_DFTT[:, 12] == 8)
        H_Test = self.H_Matrix_DFTT[I, :]

        # --------------------------------------------------------------------------------------------------------------
        # 训练集
        # 训练集
        I = (self.H_Matrix_DFTT[:, 12] == 1) | (self.H_Matrix_DFTT[:, 12] == 3) \
            | (self.H_Matrix_DFTT[:, 12] == 5) | (self.H_Matrix_DFTT[:, 12] == 7) | (self.H_Matrix_DFTT[:, 12] == 9)
        H_Train = self.H_Matrix_DFTT[I, :]

        if phase == 'train':
            self.H_Matrix_DFT = H_Train
        else:
            self.H_Matrix_DFT = H_Test
        # --------------------------------------------------------------------------------------------------------------

        # 坐标网格化
        self.H_Matrix_DFT[:, 0] = self.H_Matrix_DFT[:, 0] / 10 - 1
        self.H_Matrix_DFT[:, 1] = self.H_Matrix_DFT[:, 1] / 10 - 1
        self.H_Matrix_DFT[:, 2] = self.H_Matrix_DFT[:, 2] / 50
        self.H_Matrix_DFT[:, 3] = self.H_Matrix_DFT[:, 3] / 10 - 1
        self.H_Matrix_DFT[:, 4] = self.H_Matrix_DFT[:, 4] / 10 - 1
        self.H_Matrix_DFT[:, 5] = self.H_Matrix_DFT[:, 5] / 50

        # 随机种子
        np.random.seed(seed)
        if fraction >= 1:
            fraction = 1
        rand_index = np.random.choice(self.H_Matrix_DFT.shape[0], self.H_Matrix_DFT.shape[0], replace=False)

        if (fraction > 0) & (fraction < 1):
            # 采样
            self.RadioMap1 = self.H_Matrix_DFT[rand_index[0:int(fraction * self.H_Matrix_DFT.shape[0])], :]
            # 采样
            self.RadioMap_rss1 = self.result_rss
            # 采样
            self.RadioMap_ref1 = self.result_ref
            I = (self.RadioMap1[:, 4] != self.RadioMap1[:, 1]) & (self.RadioMap1[:, 1] != 11)

            self.RadioMap = self.RadioMap1[I, :]
            self.RadioMap_rss = self.RadioMap_rss1[I, :]
            self.RadioMap_ref = self.RadioMap_ref1[I, :]

            # 下采样到0.1/0.05
            # ----------------------------------------------------------------------------------------------------------
            l_index = np.random.choice(self.RadioMap.shape[0], self.RadioMap.shape[0], replace=False)
            self.RadioMap = self.RadioMap[l_index[0:int(0.167 * self.RadioMap.shape[0])], :]
            self.RadioMap_rss = self.RadioMap_rss[l_index[0:int(0.167 * self.RadioMap_rss.shape[0])], :]
            self.RadioMap_ref = self.RadioMap_ref[l_index[0:int(0.167 * self.RadioMap_ref.shape[0])], :]
            # ----------------------------------------------------------------------------------------------------------

            Locs = self.RadioMap[:, :6]
            self.S_HeiMaps, self.RotAngle, self.Transl, self.Scalr = GenFeatureForLargeDataset(Locs, MapSize=[64, 64])
            # 生成散射的控制门
            self.Scatter_gate = gen_mask_for_scatter_gating_net(self.RadioMap[:, 9:10])

        else:
            self.RadioMap = self.H_Matrix_DFT
            Locs = self.RadioMap[:, :6]
            self.S_HeiMaps, self.RotAngle, self.Transl, self.Scalr = GenFeatureForLargeDataset(Locs, MapSize=[64, 64])
            self.RadioMap_rss = self.result_rss
            self.RadioMap_ref = self.result_ref
            # 生成散射的控制门
            self.Scatter_gate = gen_mask_for_scatter_gating_net(self.RadioMap[:, 9:10])

    def __len__(self):
        return self.RadioMap.shape[0]

    def __getitem__(self, index):
        return torch.tensor(self.RadioMap[index]).float(), torch.tensor(self.RadioMap_rss[index]).float(), \
               torch.tensor(self.RadioMap_ref[index]).float(), \
               torch.tensor(self.Scatter_gate[index]).float(), \
               self.S_HeiMaps[index], self.RotAngle[index], self.Transl[index], self.Scalr[index],


class LargeDataset_Sactter(Dataset):
    def __init__(self, file_path, fraction=None, seed=1, phase='train'):
        # Load Matlab Data
        # 数据格式[RX;TX;Dist;gain;Angle;Idx;beamwidth1;beamwidth2]
        All_data = loadmat(file_path)
        self.H_Matrix_DFTT = All_data['RadioMap_Beam_All']
        self.Map = All_data['CityMap_Mask']

        # --------------------------------------------------------------------------------------------------------------
        # 测试集
        I = (self.H_Matrix_DFTT[:, 12] == 4) | (self.H_Matrix_DFTT[:, 12] == 6)
        H_Test = self.H_Matrix_DFTT[I, :]

        # --------------------------------------------------------------------------------------------------------------
        # 训练集
        I = (self.H_Matrix_DFTT[:, 12] == 1) | (self.H_Matrix_DFTT[:, 12] == 3) \
            | (self.H_Matrix_DFTT[:, 12] == 5) | (self.H_Matrix_DFTT[:, 12] == 7) | (self.H_Matrix_DFTT[:, 12] == 9)
        H_Train = self.H_Matrix_DFTT[I, :]

        if phase == 'train':
            self.H_Matrix_DFT = H_Train
        else:
            self.H_Matrix_DFT = H_Test
        # --------------------------------------------------------------------------------------------------------------

        # 坐标网格化
        self.H_Matrix_DFT[:, 0] = self.H_Matrix_DFT[:, 0] / 10 - 1
        self.H_Matrix_DFT[:, 1] = self.H_Matrix_DFT[:, 1] / 10 - 1
        self.H_Matrix_DFT[:, 2] = self.H_Matrix_DFT[:, 2] / 50
        self.H_Matrix_DFT[:, 3] = self.H_Matrix_DFT[:, 3] / 10 - 1
        self.H_Matrix_DFT[:, 4] = self.H_Matrix_DFT[:, 4] / 10 - 1
        self.H_Matrix_DFT[:, 5] = self.H_Matrix_DFT[:, 5] / 50

        # 随机种子
        np.random.seed(seed)
        if fraction >= 1:
            fraction = 1
        rand_index = np.random.choice(self.H_Matrix_DFT.shape[0], self.H_Matrix_DFT.shape[0], replace=False)

        if (fraction > 0) & (fraction < 1):
            # 采样
            self.RadioMap = self.H_Matrix_DFT[rand_index[0:int(fraction * self.H_Matrix_DFT.shape[0])], :]
            # 生成RX的主半和旁瓣信息 Main:Side = [1, 0], RX_shift_beam_angle: Main:Side[角度, 偏离主瓣, 偏离pi/2]
            self.RX_beam_mask, self.RX_shift_beam_angle = gen_main_side_mask_with_loc(self.RadioMap)
            # 生成TX的【主波束方向向量，角度转向量】和【主瓣的masking】，只考虑单边,即TX处在于最边缘位置，【TX的id，波束id】存储
            self.TX_Beam_masking_filter, self.TX_beam_angle_vector = gen_tx_beam_with_angle(txNum=11, beamNum=13, MapSize=[64, 64])
            # 生成每个障碍物的对于TX的偏角矩阵
            self.AngleMap_for_obs = gen_obs_angle_to_TX(txNum=11, MapSize=[64, 64])
            # 生成TX-RX的直线链路信息
            self.Height_map_direct_path = locs_to_map_direct_path(self.RadioMap[:, 0:6], MapSize=[64, 64])
            # 生成散射的控制门
            self.Scatter_gate = gen_mask_for_scatter_gating_net(self.RadioMap[:, 9:10])
            # 截距条件矩阵
            # self.intercept_Cond_b1, self.intercept_Cond_b2 = gen_intercept_cond_with_loc(self.RadioMap[:, 0:6], MapSize=[64, 64])
            # np.save('./data_pre/InterceptCon1_MTX_46_Train_03.npy', self.intercept_Cond_b1)
            # np.save('./data_pre/InterceptCon2_MTX_46_Train_03.npy', self.intercept_Cond_b2)
            if phase == 'train':
                self.intercept_Cond_b1, self.intercept_Cond_b2 = load_or_generate_intercept_conditions(
                    self.RadioMap[:, 0:6],
                    './data_pre/InterceptCon1_MTX_13579_Train_03.npy',
                    './data_pre/InterceptCon2_MTX_13579_Train_03.npy',
                    MapSize=[64, 64],
                )
            else:
                self.intercept_Cond_b1, self.intercept_Cond_b2 = load_or_generate_intercept_conditions(
                    self.RadioMap[:, 0:6],
                    './data_pre/InterceptCon1_MTX_46_Train_03.npy',
                    './data_pre/InterceptCon2_MTX_46_Train_03.npy',
                    MapSize=[64, 64],
                )

            Locs = self.RadioMap[:, :6]
            self.S_HeiMaps, self.RotAngle, self.Transl, self.Scalr = GenFeatureForLargeDataset(Locs, MapSize=[64, 64])

        else:
            self.RadioMap = self.H_Matrix_DFT
            # 生成RX的主半和旁瓣信息 Main:Side = [1, 0], RX_shift_beam_angle: Main:Side[偏离pi/2, 偏离主瓣, 偏离pi/2]
            self.RX_beam_mask, self.RX_shift_beam_angle = gen_main_side_mask_with_loc(self.RadioMap)
            # 生成TX的【主波束方向向量，角度转向量】和【主瓣的masking】，只考虑单边,即TX处在于最边缘位置，TX位置固定，只有一个TX编号[3-15]
            self.TX_Beam_masking_filter, self.TX_beam_angle_vector = gen_tx_beam_with_angle(txNum=11, beamNum=13, MapSize=[64, 64])
            # 生成每个障碍物的对于TX的偏角矩阵
            self.AngleMap_for_obs = gen_obs_angle_to_TX(txNum=11, MapSize=[64, 64])
            # 生成TX-RX的直线链路信息
            self.Height_map_direct_path = locs_to_map_direct_path(self.RadioMap[:, 0:6], MapSize=[64, 64])
            # 生成散射的控制门
            self.Scatter_gate = gen_mask_for_scatter_gating_net(self.RadioMap[:, 9:10])
            # 截距条件矩阵
            # self.intercept_Cond_b1, self.intercept_Cond_b2 = gen_intercept_cond_with_loc(self.RadioMap[:, 0:6], MapSize=[64, 64])
            # np.save('./data_pre/InterceptCon1_TX1_All.npy', self.intercept_Cond_b1)
            # np.save('./data_pre/InterceptCon2_TX1_All.npy', self.intercept_Cond_b2)
            if phase == 'train':
                self.intercept_Cond_b1, self.intercept_Cond_b2 = load_or_generate_intercept_conditions(
                    self.RadioMap[:, 0:6],
                    './data_pre/InterceptCon1_MTX_13579_Train_03.npy',
                    './data_pre/InterceptCon2_MTX_13579_Train_03.npy',
                    MapSize=[64, 64],
                )
            else:
                self.intercept_Cond_b1, self.intercept_Cond_b2 = load_or_generate_intercept_conditions(
                    self.RadioMap[:, 0:6],
                    './data_pre/InterceptCon1_MTX_S1_TX4n6_All.npy',
                    './data_pre/InterceptCon2_MTX_S1_TX4n6_All.npy',
                    MapSize=[64, 64],
                )

            Locs = self.RadioMap[:, :6]
            self.S_HeiMaps, self.RotAngle, self.Transl, self.Scalr = GenFeatureForLargeDataset(Locs, MapSize=[64, 64])

    def __len__(self):
        return self.RadioMap.shape[0]

    def __getitem__(self, index):
        return torch.tensor(self.RadioMap[index]).float(), torch.tensor(self.RX_shift_beam_angle[index]).float(), \
               torch.tensor(self.Height_map_direct_path[index]).float(), \
               torch.tensor(self.intercept_Cond_b1[index]).float(), torch.tensor(self.intercept_Cond_b2[index]).float(), \
               torch.tensor(self.Scatter_gate[index]).float(), \
               self.S_HeiMaps[index], self.RotAngle[index], self.Transl[index], self.Scalr[index],


# ----------------------------------------------------------------------------------------------------------------------
def gen_ref_data():
    # 第一镜像坐标
    # tx_loc = [63, 29, 51]
    tx_loc = [63, -10.5, 51]
    # 获取波束角度信息,用于确定角度偏移信息
    Beam_angle_arr = [0.722734247813416, 0.895664793857865, 1.04719755119660, 1.18639955229926, 1.31811607165282,
                      1.44546849562683, 1.57079632679490, 1.69612415796296, 1.82347658193698, 1.95519310129054,
                      2.09439510239320, 2.24592785973193, 2.41885840577638]

    # 波束宽度
    Beam_width_arr = [0.377964473009227, 0.320256307610174, 0.288675134594813, 0.269679944985297, 0.258198889747161,
                      0.251976315339485, 0.250000000000000, 0.251976315339485, 0.258198889747161, 0.269679944985297,
                      0.288675134594813, 0.320256307610174, 0.377964473009227]

    xnum = 63
    ynum = 64

    Locs_r1 = np.zeros([13, xnum * ynum, 6])
    Dist_r1 = np.zeros([13, xnum * ynum])
    Angle_r1 = np.zeros([13, xnum * ynum, 3])
    Beam_idx_r1 = np.zeros([13, xnum * ynum])
    Beam_ang_r1 = np.zeros([13, xnum * ynum])
    Beam_wid_r1 = np.zeros([13, xnum * ynum])
    TX_idx_r1 = np.ones([13, xnum * ynum])

    rx = np.zeros([1, 3])
    tx = np.zeros([1, 3])

    for idx in range(13):
        for y in range(ynum):
            for x in range(xnum):
                Beam_ang = np.pi - Beam_angle_arr[idx]
                # Beam_ang = Beam_angle_arr[idx]
                Beam_wid = Beam_width_arr[idx]
                rx[0, 0] = x
                rx[0, 1] = y
                rx[0, 2] = 0.04
                tx[0, 0] = tx_loc[0]
                tx[0, 1] = tx_loc[1]
                tx[0, 2] = 1.02

                Locs_r1[idx, y * xnum + x, 0] = rx[0, 0]
                Locs_r1[idx, y * xnum + x, 1] = rx[0, 1]
                Locs_r1[idx, y * xnum + x, 2] = 0.04
                Locs_r1[idx, y * xnum + x, 3] = tx[0, 0]
                Locs_r1[idx, y * xnum + x, 4] = tx[0, 1]
                Locs_r1[idx, y * xnum + x, 5] = 1.02
                Beam_idx_r1[idx, y * xnum + x] = idx + 3
                Beam_ang_r1[idx, y * xnum + x] = Beam_ang
                Beam_wid_r1[idx, y * xnum + x] = Beam_wid
                Dist_r1[idx, y * xnum + x] = np.sqrt((rx[0, 0] * 10 - tx[0, 0] * 10) ** 2 + (rx[0, 1] * 10 - tx[0, 1] * 10) ** 2 + (rx[0, 2] * 50 - tx[0, 2] * 50) ** 2)

                if tx[0, 0] > rx[0, 0]:
                    if tx[0, 1] < rx[0, 1]:
                        angle = np.arctan((rx[0, 1] - tx[0, 1]) / (tx[0, 0] - rx[0, 0])) + np.pi / 2
                    elif tx[0, 1] > rx[0, 1]:
                        angle = np.arctan((tx[0, 0] - rx[0, 0]) / (tx[0, 1] - rx[0, 1]))
                    else:
                        angle = np.pi / 2
                elif tx[0, 0] < rx[0, 0]:
                    if tx[0, 1] < rx[0, 1]:
                        angle = np.arctan((rx[0, 1] - tx[0, 1]) / (rx[0, 0] - tx[0, 0])) + np.pi / 2
                    elif tx[0, 1] > rx[0, 1]:
                        angle = np.arctan((rx[0, 0] - tx[0, 0]) / (tx[0, 1] - rx[0, 1]))
                    else:
                        angle = np.pi / 2
                else:
                    if tx[0, 1] < rx[0, 1]:
                        angle = np.pi
                    elif tx[0, 1] > rx[0, 1]:
                        angle = 0
                    else:
                        angle = 0

                Angle_r1[idx, y * xnum + x, 0] = angle
                Angle_r1[idx, y * xnum + x, 1] = np.abs(angle - Beam_ang)
                Angle_r1[idx, y * xnum + x, 2] = np.abs(angle - np.pi / 2)

    Locs_r1 = Locs_r1.reshape(-1, 6)
    Dist_r1 = Dist_r1.reshape(-1, 1)
    Angle_r1 = Angle_r1.reshape(-1, 3)
    Beam_idx_r1 = Beam_idx_r1.reshape(-1, 1)
    Beam_ang_r1 = Beam_ang_r1.reshape(-1, 1)
    TX_idx_r1 = TX_idx_r1.reshape(-1, 1)
    Beam_wid_r1 = Beam_wid_r1.reshape(-1, 1)

    return Locs_r1, Dist_r1, Angle_r1, Beam_ang_r1, Beam_idx_r1, TX_idx_r1, Beam_wid_r1


# ----------------------------------------------------------------------------------------------------------------------
def gen_mask_for_scatter_gating_net(BeamIdx):
    scatter_mask = np.zeros([BeamIdx.shape[0], 13, 2])
    for j in range(BeamIdx.shape[0]):
        k = int(BeamIdx[j, 0]) - 3
        if k <= 0:
            scatter_mask[j, k, 0] = 1
            scatter_mask[j, k + 1, 0] = 1
            scatter_mask[j, k + 1, 1] = 1
        elif k >= 12:
            scatter_mask[j, k, 0] = 1
            scatter_mask[j, k - 1, 0] = 1
            scatter_mask[j, k, 1] = 1
        else:
            scatter_mask[j, k, 0] = 1
            scatter_mask[j, k - 1, 0] = 1
            scatter_mask[j, k + 1, 0] = 1
            scatter_mask[j, k, 1] = 1

    return scatter_mask


# ----------------------------------------------------------------------------------------------------------------------
# 对于每一对TX-RX，在每个位置生成截距条件
def gen_intercept_cond_with_loc(locs, MapSize):
    # 每个格子有效范围,边界向量
    Vector_b1_x = np.zeros([locs.shape[0], 1, MapSize[0], MapSize[1]])
    Vector_b1_y = np.zeros([locs.shape[0], 1, MapSize[0], MapSize[1]])
    Vector_b2_x = np.zeros([locs.shape[0], 1, MapSize[0], MapSize[1]])
    Vector_b2_y = np.zeros([locs.shape[0], 1, MapSize[0], MapSize[1]])
    # 每个格子有效范围,角度表示
    Angle_b1 = np.zeros([locs.shape[0], 1, MapSize[0], MapSize[1]]) + np.pi * 3 / 2
    Angle_b2 = np.zeros([locs.shape[0], 1, MapSize[0], MapSize[1]]) + np.pi * 3 / 2

    loc = locs.copy()

    for i in range(locs.shape[0]):
        rx = loc[i, 0:3].reshape(1, -1)
        tx = loc[i, 3:6].reshape(1, -1)

        Vir_loc = np.zeros([1, 9])
        Vir_loc[0, 6:9] = tx
        Vir_loc[0, 0:3] = rx

        for x in range(0, MapSize[0]):
            for y in range(0, MapSize[1]):
                Vir_loc[0, 3] = x
                Vir_loc[0, 4] = y

                # 计算反射边界
                Vector_obs_tx_x = Vir_loc[0, 6] - Vir_loc[0, 3]
                Vector_obs_tx_y = Vir_loc[0, 7] - Vir_loc[0, 4]
                Vector_obs_rx_x = Vir_loc[0, 0] - Vir_loc[0, 3]
                Vector_obs_rx_y = Vir_loc[0, 1] - Vir_loc[0, 4]

                # 向量模长
                L_obs_tx = np.sqrt(Vector_obs_tx_x ** 2 + Vector_obs_tx_y ** 2)
                L_obs_rx = np.sqrt(Vector_obs_rx_x ** 2 + Vector_obs_rx_y ** 2)
                if L_obs_tx == 0.0:
                    L_obs_tx = 1
                if L_obs_rx == 0.0:
                    L_obs_rx = 1

                # 单位向量角平分线
                Vector_rx_tx_bisector_x = (Vector_obs_tx_x / L_obs_tx) + (Vector_obs_rx_x / L_obs_rx)
                Vector_rx_tx_bisector_y = (Vector_obs_tx_y / L_obs_tx) + (Vector_obs_rx_y / L_obs_rx)

                # 如果OBS-TX和OBS-RX为0向量
                if (Vector_rx_tx_bisector_x == 0) & (Vector_rx_tx_bisector_y == 0):
                    continue
                # 如果OBS-TX和OBS-RX平行
                if (Vector_obs_tx_x * Vector_obs_rx_y) == (Vector_obs_tx_y * Vector_obs_rx_x):
                    continue

                L_obs_rx_tx_bisector = np.sqrt(Vector_rx_tx_bisector_x ** 2 + Vector_rx_tx_bisector_y ** 2)

                Vector_rx_tx_bisector_x = Vector_rx_tx_bisector_x / L_obs_rx_tx_bisector
                Vector_rx_tx_bisector_y = Vector_rx_tx_bisector_y / L_obs_rx_tx_bisector

                # 反射面向量和角平分线垂直
                Surf_reflector_x = -Vector_rx_tx_bisector_y
                Surf_reflector_y = Vector_rx_tx_bisector_x

                # 斜率不存在
                if Surf_reflector_x == 0:
                    Bld_b1_of_obs_x = Vir_loc[0, 3]
                    Bld_b1_of_obs_y = Vir_loc[0, 4] - 0.501
                    Bld_b2_of_obs_x = Vir_loc[0, 3]
                    Bld_b2_of_obs_y = Vir_loc[0, 4] + 0.501
                # 斜率可算
                else:
                    k = Surf_reflector_y / Surf_reflector_x
                    if (-1 <= k) & (k <= 1):
                        Bld_b1_of_obs_x = Vir_loc[0, 3] - 0.501
                        # Bld_b1_of_obs_y = Vir_loc[0, 4]
                        Bld_b1_of_obs_y = Vir_loc[0, 4] + k * (-0.501)
                        Bld_b2_of_obs_x = Vir_loc[0, 3] + 0.501
                        # Bld_b2_of_obs_y = Vir_loc[0, 4]
                        Bld_b2_of_obs_y = Vir_loc[0, 4] + k * 0.501
                    else:
                        Bld_b1_of_obs_x = Vir_loc[0, 3] + ((-0.51) / k)
                        # Bld_b1_of_obs_x = Vir_loc[0, 3]
                        Bld_b1_of_obs_y = Vir_loc[0, 4] - 0.501
                        Bld_b2_of_obs_x = Vir_loc[0, 3] + (0.51 / k)
                        # Bld_b2_of_obs_x = Vir_loc[0, 3]
                        Bld_b2_of_obs_y = Vir_loc[0, 4] + 0.501

                # 2个边界向量
                Vector_cm1_rx_x = Vir_loc[0, 0] - Bld_b1_of_obs_x
                Vector_cm1_rx_y = Vir_loc[0, 1] - Bld_b1_of_obs_y
                Vector_cm1_tx_x = Vir_loc[0, 6] - Bld_b1_of_obs_x
                Vector_cm1_tx_y = Vir_loc[0, 7] - Bld_b1_of_obs_y

                L_cm1_rx = np.sqrt(Vector_cm1_rx_x ** 2 + Vector_cm1_rx_y ** 2)
                L_cm1_tx = np.sqrt(Vector_cm1_tx_x ** 2 + Vector_cm1_tx_y ** 2)

                Vector_b1_x_vec = (Vector_cm1_tx_x / L_cm1_tx) + (Vector_cm1_rx_x / L_cm1_rx)
                Vector_b1_y_vec = (Vector_cm1_tx_y / L_cm1_tx) + (Vector_cm1_rx_y / L_cm1_rx)

                # 单位向量
                L_Vector_b1 = np.sqrt(Vector_b1_x_vec ** 2 + Vector_b1_y_vec ** 2)
                Vector_b1_x[i, 0, x, y] = Vector_b1_x_vec / L_Vector_b1
                Vector_b1_y[i, 0, x, y] = Vector_b1_y_vec / L_Vector_b1

                # 极坐标角
                Angle_b1[i, 0, x, y] = np.arctan2(Vector_b1_y[i, 0, x, y], Vector_b1_x[i, 0, x, y])
                if Angle_b1[i, 0, x, y] < 0:
                    Angle_b1[i, 0, x, y] = Angle_b1[i, 0, x, y] + 2 * np.pi

                Vector_cm2_rx_x = Vir_loc[0, 0] - Bld_b2_of_obs_x
                Vector_cm2_rx_y = Vir_loc[0, 1] - Bld_b2_of_obs_y
                Vector_cm2_tx_x = Vir_loc[0, 6] - Bld_b2_of_obs_x
                Vector_cm2_tx_y = Vir_loc[0, 7] - Bld_b2_of_obs_y

                L_cm2_rx = np.sqrt(Vector_cm2_rx_x ** 2 + Vector_cm2_rx_y ** 2)
                L_cm2_tx = np.sqrt(Vector_cm2_tx_x ** 2 + Vector_cm2_tx_y ** 2)

                Vector_b2_x_vec = (Vector_cm2_tx_x / L_cm2_tx) + (Vector_cm2_rx_x / L_cm2_rx)
                Vector_b2_y_vec = (Vector_cm2_tx_y / L_cm2_tx) + (Vector_cm2_rx_y / L_cm2_rx)

                # 单位向量
                L_Vector_b2 = np.sqrt(Vector_b2_x_vec ** 2 + Vector_b2_y_vec ** 2)
                Vector_b2_x[i, 0, x, y] = Vector_b2_x_vec / L_Vector_b2
                Vector_b2_y[i, 0, x, y] = Vector_b2_y_vec / L_Vector_b2

                # 极坐标角
                Angle_b2[i, 0, x, y] = np.arctan2(Vector_b2_y[i, 0, x, y], Vector_b2_x[i, 0, x, y])
                if Angle_b2[i, 0, x, y] < 0:
                    Angle_b2[i, 0, x, y] = Angle_b2[i, 0, x, y] + 2 * np.pi

    return Angle_b1, Angle_b2


# ----------------------------------------------------------------------------------------------------------------------
# 对于每一对TX-RX，在每个位置生成截距条件
def gen_height_cond_with_loc(locs, MapSize):
    # 生成坐标格子
    map_x = np.zeros([1, 1, MapSize[0], MapSize[1]])
    map_y = np.zeros([1, 1, MapSize[0], MapSize[1]])
    for i in range(64):
        for j in range(64):
            map_x[0, 0, i, j] = i
            map_y[0, 0, i, j] = j

    L = locs.copy()
    Mx = map_x * np.ones([L.shape[0], 1, 64, 64])
    My = map_y * np.ones([L.shape[0], 1, 64, 64])
    map_dist_tx_obs = np.sqrt(
        (L[:, 3].reshape(L.shape[0], 1, 1, 1) - Mx) ** 2 + (L[:, 4].reshape(L.shape[0], 1, 1, 1) - My) ** 2)
    map_dist_rx_obs = np.sqrt(
        (L[:, 0].reshape(L.shape[0], 1, 1, 1) - Mx) ** 2 + (L[:, 1].reshape(L.shape[0], 1, 1, 1) - My) ** 2)
    map_z = (1.02 - 0.04) / (map_dist_tx_obs + map_dist_rx_obs) * map_dist_rx_obs + 0.04

    return map_z


# ----------------------------------------------------------------------------------------------------------------------
# 对于每一个RX位置，生成主瓣和旁瓣的masking filter
# 数据格式[RX;TX;Dist;gain;Angle;Idx;beamwidth1;beamwidth2]
def gen_main_side_mask_with_loc(RadioMap_Beam):
    # masking filter
    RX_beam_mask = np.zeros([RadioMap_Beam.shape[0], 2])
    # 角度离波束角度偏移信息
    RX_shift_beam_angle = np.zeros([RadioMap_Beam.shape[0], 3])

    # 获取位置信息，角度信息，波束信息
    loc = RadioMap_Beam[:, 0:6].copy()
    Angle_Beam = RadioMap_Beam[:, 8].copy()
    Width_Beam = RadioMap_Beam[:, 10].copy()

    for i in range(loc.shape[0]):
        rx = loc[i, 0:3].reshape(1, -1)
        tx = loc[i, 3:6].reshape(1, -1)
        if tx[0, 0] > rx[0, 0]:
            if tx[0, 1] < rx[0, 1]:
                angle = np.arctan((rx[0, 1] - tx[0, 1]) / (tx[0, 0] - rx[0, 0])) + np.pi / 2
            elif tx[0, 1] > rx[0, 1]:
                angle = np.arctan((tx[0, 0] - rx[0, 0]) / (tx[0, 1] - rx[0, 1]))
            else:
                angle = np.pi / 2
        elif tx[0, 0] < rx[0, 0]:
            if tx[0, 1] < rx[0, 1]:
                angle = np.arctan((rx[0, 1] - tx[0, 1]) / (rx[0, 0] - tx[0, 0])) + np.pi / 2
            elif tx[0, 1] > rx[0, 1]:
                angle = np.arctan((rx[0, 0] - tx[0, 0]) / (tx[0, 1] - rx[0, 1]))
            else:
                angle = np.pi / 2
        else:
            if tx[0, 1] < rx[0, 1]:
                angle = np.pi
            elif tx[0, 1] > rx[0, 1]:
                angle = 0
            else:
                angle = 0
        if np.abs(angle - Angle_Beam[i]) <= (Width_Beam[i] / 2):
            RX_beam_mask[i, 0] = 1
            RX_beam_mask[i, 1] = 0
        else:
            RX_beam_mask[i, 0] = 0
            RX_beam_mask[i, 1] = 1

        # Angle_Shift = np.min(np.abs(angle - np.array(Beam_angle_arr)))
        RX_shift_beam_angle[i, 0] = angle
        RX_shift_beam_angle[i, 1] = np.abs(angle - Angle_Beam[i])
        RX_shift_beam_angle[i, 2] = np.abs(angle - np.pi / 2)

    return RX_beam_mask, RX_shift_beam_angle


# ----------------------------------------------------------------------------------------------------------------------
# 生成障碍物对于TX的偏角信息
def gen_obs_angle_to_TX(txNum=11, MapSize=[64, 64]):
    # 障碍物角度信息
    AngleMap_for_obs = np.zeros([txNum, MapSize[0], MapSize[1]])

    # 获取TX的位置信息 11个T, 9+2
    tx_loc = [[64, 30, 51], [64, 13, 51], [64, 18, 51], [64, 23, 51], [64, 28, 51], [64, 33, 51], [64, 38, 51],
              [64, 43, 51], [64, 48, 51], [1, 30, 51], [1, 20, 51]]

    rx = np.zeros([1, 3])
    tx = np.zeros([1, 3])
    for k in range(txNum):
        for i in range(MapSize[0]):
            for j in range(MapSize[1]):
                rx[0, 0] = i
                rx[0, 1] = j
                rx[0, 2] = 0.04
                tx[0, 0] = tx_loc[k][0] - 1
                tx[0, 1] = tx_loc[k][1] - 1
                tx[0, 2] = 1.02
                if tx[0, 0] > rx[0, 0]:
                    if tx[0, 1] < rx[0, 1]:
                        angle = np.arctan((rx[0, 1] - tx[0, 1]) / (tx[0, 0] - rx[0, 0])) + np.pi / 2
                    elif tx[0, 1] > rx[0, 1]:
                        angle = np.arctan((tx[0, 0] - rx[0, 0]) / (tx[0, 1] - rx[0, 1]))
                    else:
                        angle = np.pi / 2
                elif tx[0, 0] < rx[0, 0]:
                    if tx[0, 1] < rx[0, 1]:
                        angle = np.arctan((rx[0, 1] - tx[0, 1]) / (rx[0, 0] - tx[0, 0])) + np.pi / 2
                    elif tx[0, 1] > rx[0, 1]:
                        angle = np.arctan((rx[0, 0] - tx[0, 0]) / (tx[0, 1] - rx[0, 1]))
                    else:
                        angle = np.pi / 2
                else:
                    if tx[0, 1] < rx[0, 1]:
                        angle = np.pi
                    elif tx[0, 1] > rx[0, 1]:
                        angle = 0
                    else:
                        angle = 0

                AngleMap_for_obs[k, i, j] = angle

    return AngleMap_for_obs


def Gen_obs_angle_with_idx(AngleMap_for_obs, TXIdx, MapSize):
    TXNum = TXIdx.shape[0]
    Obs_Angle = np.zeros([TXNum, MapSize[0], MapSize[1]])
    for i in range(TXNum):
        Obs_Angle[i, :] = AngleMap_for_obs[int(TXIdx[i, 0]-1), :]

    return Obs_Angle


# ----------------------------------------------------------------------------------------------------------------------
# 根据beamforming的角度和方向，生成波束覆盖图
# 适用于指定11个TX，单边
def gen_tx_beam_with_angle(txNum=11, beamNum=13, MapSize=[64, 64]):
    # Beam的覆盖Masking
    TX_Beam_masking_filter = np.zeros([txNum, beamNum, MapSize[0], MapSize[1]])
    # Beam的方向向量,极坐标空间，单位长度
    TX_beam_angle_vector = np.zeros([txNum, beamNum, 2])

    # 获取波束角度信息
    # 波束角度
    Beam_angle_arr = [0.722734247813416, 0.895664793857865, 1.04719755119660, 1.18639955229926, 1.31811607165282, 1.44546849562683,
                      1.57079632679490, 1.69612415796296, 1.82347658193698, 1.95519310129054, 2.09439510239320, 2.24592785973193,
                      2.41885840577638]
    # 波束宽度
    Beam_width_arr = [0.377964473009227, 0.320256307610174, 0.288675134594813, 0.269679944985297, 0.258198889747161, 0.251976315339485,
                      0.250000000000000, 0.251976315339485, 0.258198889747161, 0.269679944985297, 0.288675134594813, 0.320256307610174,
                      0.377964473009227]

    # 获取TX的位置信息 11个T, 9+2
    tx_loc = [[64, 30, 51], [64, 13, 51], [64, 18, 51], [64, 23, 51], [64, 28, 51], [64, 33, 51], [64, 38, 51], [64, 43, 51],
              [64, 48, 51], [1, 30, 51], [1, 20, 51]]

    # 每个TX构建Masking
    for idx in range(txNum):
        # 遍历全地图，生成全部波束的覆盖指示图
        tx = np.zeros([1, 3])
        tx[0, 0] = tx_loc[idx][0] - 1
        tx[0, 1] = tx_loc[idx][1] - 1
        for k in range(beamNum):
            Angle_Beam = Beam_angle_arr[k]
            Width_Beam = Beam_width_arr[k]

            if idx <= 8:
                # TX在所有RX的右边，边界
                TX_beam_angle_vector[idx, k, 0] = np.cos(3 / 2 * np.pi - Angle_Beam)
                TX_beam_angle_vector[idx, k, 1] = np.sin(3 / 2 * np.pi - Angle_Beam)
            else:
                # TX在所有RX的左边，边界
                if Angle_Beam >= np.pi / 2:
                    TX_beam_angle_vector[idx, k, 0] = np.cos(Angle_Beam - np.pi / 2)
                    TX_beam_angle_vector[idx, k, 1] = np.sin(Angle_Beam - np.pi / 2)
                else:
                    TX_beam_angle_vector[idx, k, 0] = np.cos(3 / 2 * np.pi + Angle_Beam)
                    TX_beam_angle_vector[idx, k, 1] = np.sin(3 / 2 * np.pi + Angle_Beam)

            for i in range(MapSize[0]):
                for j in range(MapSize[1]):
                    rx = np.zeros([1, 3])
                    rx[0, 0] = i
                    rx[0, 1] = j
                    if tx[0, 0] > rx[0, 0]:
                        if tx[0, 1] < rx[0, 1]:
                            angle = np.arctan((rx[0, 1] - tx[0, 1]) / (tx[0, 0] - rx[0, 0])) + np.pi / 2
                        elif tx[0, 1] > rx[0, 1]:
                            angle = np.arctan((tx[0, 0] - rx[0, 0]) / (tx[0, 1] - rx[0, 1]))
                        else:
                            angle = np.pi / 2
                    elif tx[0, 0] < rx[0, 0]:
                        if tx[0, 1] < rx[0, 1]:
                            angle = np.arctan((rx[0, 1] - tx[0, 1]) / (rx[0, 0] - tx[0, 0])) + np.pi / 2
                        elif tx[0, 1] > rx[0, 1]:
                            angle = np.arctan((rx[0, 0] - tx[0, 0]) / (tx[0, 1] - rx[0, 1]))
                        else:
                            angle = np.pi / 2
                    else:
                        if tx[0, 1] < rx[0, 1]:
                            angle = np.pi
                        elif tx[0, 1] > rx[0, 1]:
                            angle = 0
                        else:
                            angle = 0

                    # 判断是否在波束范围内
                    # if np.abs(angle - Angle_Beam) < (Width_Beam / 2) - 0.02:
                    if np.abs(angle - Angle_Beam) < (Width_Beam / 2):
                        TX_Beam_masking_filter[idx, k, i, j] = 1

    return TX_Beam_masking_filter, TX_beam_angle_vector


def Gen_Beam_with_idx(TX_Beam_masking_filter, TX_beam_angle_vector, TXIdx, Beamidx, MapSize):
    beamNum = Beamidx.shape[0]
    TX_Beam = np.zeros([beamNum, 1, MapSize[0], MapSize[1]])
    TX_Vec = np.zeros([beamNum, 2])

    for i in range(beamNum):
        TX_Beam[i, 0, :] = TX_Beam_masking_filter[int(TXIdx[i, 0]-1), int(Beamidx[i, 0]-3), :]
        TX_Vec[i, :] = TX_beam_angle_vector[int(TXIdx[i, 0]-1), int(Beamidx[i, 0]-3), :]

    return TX_Beam, TX_Vec


# ----------------------------------------------------------------------------------------------------------------------
# Convert location to map, 生成直线链路的传播高度图
def locs_to_map_direct_path(locs, MapSize):

    Height_Map = np.zeros([locs.shape[0], 1, MapSize[0], MapSize[1]])

    locz = locs.copy()
    loc = np.zeros_like(locs)

    # 要用归一化都的数据
    loc[:, 3] = np.floor(locz[:, 3])
    loc[:, 4] = np.floor(locz[:, 4])
    loc[:, 0] = np.floor(locz[:, 0])
    loc[:, 1] = np.floor(locz[:, 1])
    loc[:, 5] = locz[:, 5]
    loc[:, 2] = locz[:, 2]

    for i in range(loc.shape[0]):
        Height_Map[i, 0, :] = loc_pair_to_map_line(loc[i, :], [64, 64])

    return Height_Map


# ----------------------------------------------------------------------------------------------------------------------
# Gen Line Map Single Function
# 输入形式loc=[rx,tx]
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
        # for i in range(int(id1)+1, int(id2)): # 不包括UE和UAV
        for i in range(int(id1), int(id2) + 1):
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
            for i in range(int(id1), int(id2) + 1):
            # for i in range(int(id1) + 1, int(id2)):  # 不包括UE和UAV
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


# ----------------------------------------------------------------------------------------------------------------------
# Scattering 处理函数
def GenFeatureForLargeDataset(locs, MapSize):

    Height_Maps, RotAngle, Transl, Scalr = locs_to_map(locs, MapSize)

    return torch.tensor(Height_Maps).float(), torch.tensor(RotAngle).float(), torch.tensor(Transl).float(), torch.tensor(Scalr).float()


def locs_to_map(locs, MapSize):
    """
    To generate the Position Map and Height Map.  Range[10,640]
    """
    locs[:, 0] = np.floor(locs[:, 0] / 1.0)
    locs[:, 1] = np.floor(locs[:, 1] / 1.0)
    locs[:, 3] = np.floor(locs[:, 3] / 1.0)
    locs[:, 4] = np.floor(locs[:, 4] / 1.0)
    locs[:, 2] = locs[:, 2]
    locs[:, 5] = locs[:, 5]

    batch_size = len(locs[:, 0])
    # Position_Maps = np.zeros([batch_size, 1, MapSize[0], MapSize[1]])
    Height_Maps = np.zeros([batch_size, 1, MapSize[0], MapSize[1]])
    # Distance = np.zeros([batch_size])
    RotAngle = np.zeros([batch_size, 2, 3])
    Transl = np.zeros([batch_size, 2, 3])
    Scalr = np.zeros([batch_size, 2, 3])

    for i in range(batch_size):
        Height_Maps[i, 0, :], Agl, ip, L = loc_pair_to_map(locs[i, :], MapSize)
        # Rotate + Shift
        RotAngle[i, 0, 0] = np.cos(Agl)
        RotAngle[i, 0, 1] = -np.sin(Agl)
        RotAngle[i, 1, 0] = np.sin(Agl)
        RotAngle[i, 1, 1] = np.cos(Agl)
        #RotTransl[i, 0, 2] = (ip[1] - 32) / 32
        #RotTransl[i, 1, 2] = - (ip[0] - 32) / 32
        Transl[i, 0, 0] = 1
        Transl[i, 1, 1] = 1
        Transl[i, 0, 2] = (ip[1] - 32) / 32
        Transl[i, 1, 2] = (ip[0] - 32) / 32
        # Scaling
        if L == 0:
            Scalr[i, 0, 0] = 1/32
            Scalr[i, 1, 1] = 1/32
        else:
            Scalr[i, 0, 0] = L/64
            Scalr[i, 1, 1] = L/32

    return Height_Maps, RotAngle, Transl, Scalr


def loc_pair_to_map(loc, map_size):
    """
    This function realizes the function of transforming the location pair of a user
    and a UAV into a map with the shape of map_size. Each value indicates the height
    of line between them at the specific index.

    Args:
        loc_u: the location of the user in a reality form.
        loc_d: the location of the UAV in a reality form.
        map_size: the size of the map we need to generate.
        mode: indicate the output mode, 'height' for height map and 'indication' for
            only indication of the connection of them.

    Returns:
        Position_map: a 2D map with specific size of map_size.
    """

    # Initialize the map
    Position_map = np.zeros(map_size)
    Height_map = np.zeros(map_size)

    loc_u = loc[0:3]
    loc_d = loc[3:6]

    # Calculate distance
    L = np.sqrt((loc_u[0] - loc_d[0]) ** 2 + (loc_u[1] - loc_d[1]) ** 2) / 2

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

    # 中点
    ip = (pos_u + pos_d) / 2
    if k1 != 0:
        k3 = - 1 / k1
        b3 = ip[1] - ip[0] * k3
        # 找垂直线上的一点
        xip = ip[0] + 1
        if xip >= map_size[0] - 1:
            xip = ip[0] - 1
        yip = k3 * xip + b3
        zip = ip[2]
    else:
        k3 = 0
        if pos_u[0] == pos_d[0]:
            xip = ip[0] + 1
            if xip >= map_size[0] - 1:
                xip = ip[0] - 1
            yip = ip[1]
            zip = ip[2]
        else:
            yip = ip[1] + 1
            if yip >= map_size[1] - 1:
                yip = ip[1] - 1
            xip = ip[0]
            zip = ip[2]
    # 已知平面的两个向量，求平面的法向量
    A1 = [pos_d[0] - pos_u[0], pos_d[1] - pos_u[1], pos_d[2] - pos_u[2]]
    A2 = [pos_d[0] - xip, pos_d[1] - yip, pos_d[2] - zip]
    AF = [A1[1] * A2[2] - A2[1] * A1[2], A1[2] * A2[0] - A2[2] * A1[0], A1[0] * A2[1] - A2[0] * A1[1]]

    # 边界
    if pos_u[0] - pos_d[0] > 0:
        id1 = pos_d[0]
        id2 = pos_u[0]
        # 角度
        if pos_u[1] - pos_d[1] > 0:
            theta = np.pi - np.arctan(abs(pos_u[1] - pos_d[1]) / abs(pos_u[0] - pos_d[0]))
        elif pos_u[1] == pos_d[1]:
            theta = np.pi
        else:
            theta = np.pi + np.arctan(abs(pos_u[1] - pos_d[1]) / abs(pos_u[0] - pos_d[0]))
    elif pos_u[0] - pos_d[0] < 0:
        id1 = pos_u[0]
        id2 = pos_d[0]
        if pos_d[1] - pos_u[1] > 0:
            theta = - np.arctan(abs(pos_u[1] - pos_d[1]) / abs(pos_u[0] - pos_d[0]))
        elif pos_u[1] == pos_d[1]:
            theta = 0
        else:
            theta = np.arctan(abs(pos_u[1] - pos_d[1]) / abs(pos_u[0] - pos_d[0]))
    else:
        if pos_u[1] > pos_d[1]:
            id1 = pos_d[1]
            id2 = pos_u[1]
            theta = np.pi / 2
        else:
            id1 = pos_u[1]
            id2 = pos_d[1]
            if pos_u[1] < pos_d[1]:
                theta = - np.pi / 2
            else:
                theta = 0

    # Two case
    if pos_u[0] != pos_d[0]:
        for i in range(int(id1), int(id2) + 1):
            x = i
            y = k1 * x + b1
            if y < 0:
                y = 0
            x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
            y = int(np.floor(y))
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
            for i in range(int(idy1), int(idy2) + 1):
                y = i
                x = (y - b1) / k1
                x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                x = int(np.floor(x))
                if Position_map[x, y] == 1:
                    continue
                else:
                    z = k2 * x2 + b2
                    Position_map[x, y] = 1
                    Height_map[x, y] = z

        # ---------------------
        if int(id1) + 1 <= int(id2) + 1 - 1:
            for i in range(int(id1) + 1, int(id2) + 1 - 1):
                x = i
                y = k1 * x + b1
                y = int(np.floor(y))
                if y - 1 >= 0:
                    Position_map[x, y - 1] = 1
                    Height_map[x, y - 1] = pos_d[2] + ((pos_d[0] - x) * AF[0] + (pos_d[1] - (y - 1)) * AF[1]) / AF[2]
                if y + 1 <= 63:
                    Position_map[x, y + 1] = 1
                    Height_map[x, y + 1] = pos_d[2] + ((pos_d[0] - x) * AF[0] + (pos_d[1] - (y + 1)) * AF[1]) / AF[2]

        if int(id1) + 2 <= int(id2) + 1 - 2:
            for i in range(int(id1) + 2, int(id2) + 1 - 2):
                x = i
                y = k1 * x + b1
                if y < 0:
                    y = 0
                x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                y = int(np.floor(y))
                z = k2 * x2 + b2
                if (y - 2 < 0) | (y + 2 > 63):
                    continue
                else:
                    Position_map[x, y - 2] = 1
                    Height_map[x, y - 2] = z
                    Position_map[x, y + 2] = 1
                    Height_map[x, y + 2] = z

        if int(id1) + 3 <= int(id2) + 1 - 3:
            for i in range(int(id1) + 3, int(id2) + 1 - 3):
                x = i
                y = k1 * x + b1
                if y < 0:
                    y = 0
                x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                y = int(np.floor(y))
                z = k2 * x2 + b2
                if (y - 3 < 0) | (y + 3 > 63):
                    continue
                else:
                    Position_map[x, y - 3] = 1
                    Height_map[x, y - 3] = z
                    Position_map[x, y + 3] = 1
                    Height_map[x, y + 3] = z

    else:
        if pos_u[1] == pos_d[1]:
            x = int(pos_d[0])
            y = int(pos_d[1])
            z = pos_d[2]
            Position_map[x, y] = 1
            Height_map[x, y] = z

        else:
            for i in range(int(id1), int(id2) + 1):
                x = int(pos_u[0])
                y = i
                x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                z = k2 * x2 + b2
                Position_map[x, y] = 1
                Height_map[x, y] = z

            if int(id1) + 1 <= int(id2) + 1 - 1:
                for i in range(int(id1) + 1, int(id2) + 1 - 1):
                    x = int(pos_u[0])
                    y = i
                    x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                    z = k2 * x2 + b2
                    if x - 1 >= 0:
                        Position_map[x - 1, y] = 1
                        Height_map[x - 1, y] = z
                    if x + 1 <= 63:
                        Position_map[x + 1, y] = 1
                        Height_map[x + 1, y] = z

            if int(id1) + 2 <= int(id2) + 1 - 2:
                for i in range(int(id1) + 2, int(id2) + 1 - 2):
                    x = int(pos_u[0])
                    y = i
                    x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                    z = k2 * x2 + b2
                    if (x - 2 < 0) | (x + 2 > 63):
                        continue
                    else:
                        Position_map[x - 2, y] = 1
                        Height_map[x - 2, y] = z
                        Position_map[x + 2, y] = 1
                        Height_map[x + 2, y] = z

            if int(id1) + 3 <= int(id2) + 1 - 3:
                for i in range(int(id1) + 3, int(id2) + 1 - 3):
                    x = int(pos_u[0])
                    y = i
                    x2 = np.sqrt((x - pos_u[0]) ** 2 + (y - pos_u[1]) ** 2)
                    z = k2 * x2 + b2
                    if (x - 3 < 0) | (x + 3 > 63):
                        continue
                    else:
                        Position_map[x - 3, y] = 1
                        Height_map[x - 3, y] = z
                        Position_map[x + 3, y] = 1
                        Height_map[x + 3, y] = z

    # 2. ellipse path
    return Height_map, theta, ip, L
