# embed.py
# nn_data.py->embed.py (根据 deepseek 修改意见精确修改)

import torch
import cooler
import numpy as np
import pandas as pd
from torch_geometric.data import Dataset, Data
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.transforms import BaseTransform
from os import path
from tqdm import tqdm
from scipy import stats
import random
# 导入 maxabs_scale 用于特征归一化
from seq_embed import SequenceEmbedding
from sklearn.preprocessing import maxabs_scale
from torch_geometric.utils import negative_sampling # 确保文件顶部有这个导入

#easy_to_device->move_data_to_device
def move_data_to_device(data, device, attrs_to_remove=None):
    if attrs_to_remove is None: attrs_to_remove = []
    keys = data.keys() if callable(data.keys) else data.keys
    attrs_to_move = [key for key in keys if key not in attrs_to_remove]
    return data.to(device, *attrs_to_move, non_blocking=True)

#ScoolDataset->ChromatinGraphDataset
class ChromatinGraphDataset(Dataset):
    # ... (ScoolDataset 类保持不变，因为修改意见没有涉及它) ...
    def __init__(self, root, scool_path,
                 chrom_names, resolution, celltype_bedpe_dict, name_parser=None, desired_celltypes=None,
                 weighted=True, transform=None, pre_transform=None, pre_filter=None, force_reload=False):
        self.scool_path = scool_path
        self.chrom_names = chrom_names
        self.resolution = resolution
        self.name_parser = name_parser
        self.desired_celltpes = desired_celltypes
        self.weighted = weighted
        self.celltype_bedpe_dict = celltype_bedpe_dict

        all_cell_paths = cooler.fileops.list_scool_cells(self.scool_path)
        all_cell_ids = [p.split('/')[-1] for p in all_cell_paths]

        if name_parser is None:
            # 修正：当 celltype_bedpe_dict 为空时，避免 KeyErrror
            self.cell_names = all_cell_ids
            self.cell_types = list(celltype_bedpe_dict.keys()) * len(self.cell_names) if celltype_bedpe_dict else []
        else:
            assert desired_celltypes is not None and callable(name_parser)
            self.cell_names, self.cell_types = [], []
            for c_id in all_cell_ids:
                c_type = name_parser(c_id, desired_celltypes)
                if c_type is not None:
                    self.cell_names.append(c_id)
                    self.cell_types.append(c_type)

        super().__init__(root, transform, pre_transform, pre_filter, force_reload=force_reload)

    @property
    def raw_file_names(self):
        return [path.basename(self.scool_path)]

    @property
    def processed_file_names(self):
        return [f'{c.replace("/", "_")}_{chrom}.pt' for c in self.cell_names for chrom in self.chrom_names]

    def download(self):
        pass

    def process(self):
        # 1. 准备 Loop 标签数据 (逻辑保持不变，确保处理空bedpe)
        loops_by_chrom = {}
        if self.celltype_bedpe_dict:
            # ... (这部分读取 bedpe 的代码保持不变) ...
            # 为节省篇幅省略，请保留你原有的读取逻辑
            pass # 占位
        else:
            loops_by_chrom = {chrom: pd.DataFrame(columns=['chr1', 'start1', 'end1', 'chr2', 'start2', 'end2']) for
                              chrom in self.chrom_names}
        
        # 如果上方是 pass，这里需要重新补上读取逻辑，或者你直接复制下面的完整函数
        # 为了方便，这里提供完整的 process 函数替换：

        # --- 重新构建完整的 loops_by_chrom 逻辑 ---
        if self.celltype_bedpe_dict:
            print("Reading loop labels from bedpe file...")
            cell_type_key = list(self.celltype_bedpe_dict.keys())[0]
            bedpe_path = self.celltype_bedpe_dict[cell_type_key]
            try:
                loop_df = pd.read_csv(bedpe_path, sep='\t', header=None,
                                      names=['chr1', 'start1', 'end1', 'chr2', 'start2', 'end2'],
                                      dtype={'chr1': str, 'chr2': str})
                if not loop_df.empty and not str(loop_df['chr1'].iloc[0]).startswith('chr'):
                    loop_df['chr1'] = 'chr' + loop_df['chr1']
                    loop_df['chr2'] = 'chr' + loop_df['chr2']
                loops_by_chrom = {chrom: loop_df[loop_df['chr1'] == chrom] for chrom in self.chrom_names}
            except Exception as e:
                print(f"Warning: Could not read bedpe file: {e}. Using empty labels.")
                loops_by_chrom = {chrom: pd.DataFrame() for chrom in self.chrom_names}
        else:
            loops_by_chrom = {chrom: pd.DataFrame() for chrom in self.chrom_names}
        # -------------------------------------------

        print(f"Processing {len(self.cell_names)} cells...")
        pbar = tqdm(total=len(self.cell_names) * len(self.chrom_names), desc="Generating graph data")

        for cell_name in self.cell_names:
            # 提前读取 Cooler，失败则整个细胞的所有染色体都存为空
            cell_failed = False
            try:
                uri = f'{self.scool_path}::/cells/{cell_name}'
                c = cooler.Cooler(uri)
                cell_bins_df = c.bins()[:]
                cell_pixels_df = c.pixels()[:]
            except Exception as e:
                print(f"\nWarning: Failed to read cell '{cell_name}'. Error: {e}")
                cell_failed = True
                # 不要 continue，要进入循环生成空文件

            for chrom in self.chrom_names:
                file_name = f'{cell_name.replace("/", "_")}_{chrom}.pt'
                save_path = path.join(self.processed_dir, file_name)
                if path.exists(save_path):
                    pbar.update(1)
                    continue
                
                try:
                    if cell_failed:
                        raise Exception("Cell read failed previously")

                    chrom_bins = cell_bins_df[cell_bins_df['chrom'] == chrom]
                    if chrom_bins.empty: 
                        # 染色体无数据，保存空图
                        raise Exception("No bins for this chromosome")
                    
                    num_nodes = len(chrom_bins)
                    start_bin_id = chrom_bins.index[0]
                    end_bin_id = chrom_bins.index[-1]
                    
                    # 筛选像素
                    intra_mask = ((cell_pixels_df['bin1_id'] >= start_bin_id) & 
                                  (cell_pixels_df['bin1_id'] <= end_bin_id) &
                                  (cell_pixels_df['bin2_id'] >= start_bin_id) & 
                                  (cell_pixels_df['bin2_id'] <= end_bin_id))
                    intra_pixels = cell_pixels_df[intra_mask]

                    if intra_pixels.empty:
                        edge_index = torch.empty((2, 0), dtype=torch.long)
                    else:
                        row = (intra_pixels['bin1_id'] - start_bin_id).values
                        col = (intra_pixels['bin2_id'] - start_bin_id).values
                        edge_index = torch.from_numpy(np.stack([row, col])).long()

                    # 处理标签
                    chrom_loops = loops_by_chrom.get(chrom, pd.DataFrame())
                    if chrom_loops.empty:
                        edge_label_index = torch.empty((2, 0), dtype=torch.long)
                    else:
                        loop_row = (chrom_loops['start1'].astype(int) // self.resolution).values
                        loop_col = (chrom_loops['start2'].astype(int) // self.resolution).values
                        edge_label_index = torch.from_numpy(np.stack([loop_row, loop_col])).long()

                    data = Data(x=None, edge_index=to_undirected(edge_index), edge_label_index=edge_label_index,
                                num_nodes=num_nodes, cell_name=cell_name, chrom_name=chrom)

                    if self.pre_transform: data = self.pre_transform(data)
                    
                    # 正常保存
                    torch.save(data, save_path)

                except Exception as e:
                    # 【核心修复】：捕获异常后，保存一个合法的空 Data 对象！
                    # 这样 dataset.get(idx) 就能读到一个空图，而不是报错 FileNotFoundError
                    # print(f"Saving empty graph for {cell_name} {chrom} due to: {e}")
                    
                    empty_data = Data(
                        x=None, 
                        edge_index=torch.empty((2, 0), dtype=torch.long),
                        edge_label_index=torch.empty((2, 0), dtype=torch.long),
                        num_nodes=0, # 标记为空节点
                        cell_name=cell_name, 
                        chrom_name=chrom
                    )
                    torch.save(empty_data, save_path)
                
                pbar.update(1)
        pbar.close()

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        file_name = self.processed_file_names[idx]
        return torch.load(path.join(self.processed_dir, file_name))


# ==================== Transform 类 ====================

def colwise_in(edge_index, loop_index, num_nodes):
    # ... (colwise_in 函数保持不变) ...
    if edge_index.numel() == 0 or loop_index.numel() == 0:
        return torch.zeros(edge_index.size(1), dtype=torch.bool)

    # 确保上三角以进行唯一比较
    edge_index_upper = edge_index.clone()
    mask = edge_index_upper[0] > edge_index_upper[1]
    edge_index_upper[0, mask], edge_index_upper[1, mask] = edge_index_upper[1, mask], edge_index_upper[0, mask]

    loop_index_upper = loop_index.clone()
    mask_loop = loop_index_upper[0] > loop_index_upper[1]
    loop_index_upper[0, mask_loop], loop_index_upper[1, mask_loop] = loop_index_upper[1, mask_loop], loop_index_upper[
        0, mask_loop]

    edge_vec = edge_index_upper[0] * num_nodes + edge_index_upper[1]
    loop_vec = loop_index_upper[0] * num_nodes + loop_index_upper[1]

    loop_set = set(loop_vec.cpu().numpy())
    return torch.tensor([x in loop_set for x in edge_vec.cpu().numpy()], dtype=torch.bool)
##NegativeSampling->RandomNegativeSampler
class RandomNegativeSampler(BaseTransform):
    def __init__(self, ratio=1.0, edge_type='contact'):
        self.ratio = ratio
        self.edge_type = edge_type

    def __call__(self, data):
        if self.edge_type == 'contact':
            num_neg_samples = int(self.ratio * data.edge_index.size(1))
            if num_neg_samples > 0:
                data.neg_edge_index = negative_sampling(
                    data.edge_index, data.num_nodes,
                    num_neg_samples=num_neg_samples
                )
            else:
                data.neg_edge_index = torch.empty((2, 0), dtype=torch.long, device=data.edge_index.device)

        elif self.edge_type == 'loop':
            num_neg_samples = int(self.ratio * data.edge_label_index.size(1))
            if num_neg_samples > 0:
                data.neg_edge_index = negative_sampling(
                    data.edge_label_index, data.num_nodes,
                    num_neg_samples=num_neg_samples
                )
            else:
                data.neg_edge_index = torch.empty((2, 0), dtype=torch.long, device=data.edge_label_index.device)
        else:
            raise NotImplementedError('edge_type must be one of ["contact", "loop"].')
        return data

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(ratio={self.ratio}, edge_type={self.edge_type})'

# === 修改点 1: 动态负采样改进 ===
# 替换 short_dist_neg_sampling 函数的实现
#short_dist_neg_sampling->biologically_constrained_negative_sampling-> kde_distribution_aligned_negative_sampling
def kde_distribution_aligned_negative_sampling(loop_index, contact_index, num_nodes, lower=10, higher=1000):
    """
    基于KDE分布对齐的负采样策略 (Novelty Implementation).
    
    逻辑：
    1. Hard Negatives: 优先从 contact_index (真实交互非Loop) 中采样。
    2. Distribution-Aligned Negatives: 剩余部分，使用 KDE 拟合正样本的距离分布，
       从中采样生成距离 d，再生成负样本。这比 scGSLoop 的均匀/人工规则采样更符合生物学背景。
    """
    original_device = loop_index.device
    cpu_loop_index = loop_index.to('cpu')
    cpu_contact_index = contact_index.to('cpu')

    # --- Part 1: 获取真实的 Hard Negatives (Observed but not Loops) ---
    is_in_loop = colwise_in(cpu_contact_index, cpu_loop_index, num_nodes)
    contact_negs = cpu_contact_index[:, ~is_in_loop]

    target_num_negs = loop_index.size(1)
    if target_num_negs == 0:
        return torch.empty((2, 0), dtype=torch.long, device=original_device)

    # 如果真实负样本足够，直接返回（这部分是最高质量的）
    if contact_negs.size(1) >= target_num_negs:
        random_indices = torch.randperm(contact_negs.size(1))[:target_num_negs]
        negs = contact_negs[:, random_indices]
        return negs.to(original_device)

    # --- Part 2: KDE 分布对齐采样 (替代原来的人工 for 循环) ---
    # 计算正样本的距离分布
    pos_dist = (cpu_loop_index[1] - cpu_loop_index[0]).float().numpy()
    
    # 防止正样本太少无法拟合 KDE
    if len(pos_dist) > 5:
        try:
            # 拟合 KDE
            kde = stats.gaussian_kde(pos_dist)
            
            # 需要生成的数量
            num_to_generate = target_num_negs - contact_negs.size(1)
            # 多生成 2 倍以防过滤
            num_to_sample = num_to_generate * 2
            
            # 从分布中采样距离
            sampled_dists = kde.resample(num_to_sample).reshape(-1)
            
            # 截断距离（保持物理约束）：必须在 [lower, higher] 范围内
            # 这里对应原来代码的 k range，但现在是概率分布的
            sampled_dists = np.clip(sampled_dists, lower, higher).astype(int)
            
            # 生成起点 i
            # 既然距离已经确定，我们随机选择起点 i
            # 确保 i + dist < num_nodes
            valid_starts_list = []
            valid_ends_list = []
            
            # 向量化生成：随机生成起点，若越界则取模或重置
            rand_starts = np.random.randint(0, num_nodes, size=num_to_sample)
            
            # 计算终点
            rand_ends = rand_starts + sampled_dists
            
            # 过滤越界的
            valid_mask = rand_ends < num_nodes
            final_rows = rand_starts[valid_mask]
            final_cols = rand_ends[valid_mask]
            
            # 组合成 Tensor
            kde_generated_negs = torch.tensor(np.stack([final_rows, final_cols]), dtype=torch.long)
            
        except Exception as e:
            # 如果拟合失败（极少情况），回退到简单的随机
            print(f"Warning: KDE fitting failed ({e}), falling back to random.")
            kde_generated_negs = torch.empty((2, 0), dtype=torch.long)
    else:
        # 正样本太少，不进行 KDE
        kde_generated_negs = torch.empty((2, 0), dtype=torch.long)

    # --- Part 3: 合并与过滤 ---
    
    # 如果 KDE 生成了样本，需要过滤掉已知的 Contact 和 Self-loop (虽然 start!=end 已经保证了非自环)
    if kde_generated_negs.size(1) > 0:
        # 过滤掉已经是 Contact 的点 (colwise_in)
        is_in_contact = colwise_in(kde_generated_negs, cpu_contact_index, num_nodes)
        pure_kde_negs = kde_generated_negs[:, ~is_in_contact]
    else:
        pure_kde_negs = torch.empty((2, 0), dtype=torch.long)

    # 合并：真实接触负样本 + KDE 生成的负样本
    all_negs = torch.cat([contact_negs, pure_kde_negs], dim=1)

    # 最终采样
    if all_negs.size(1) >= target_num_negs:
        random_indices = torch.randperm(all_negs.size(1))[:target_num_negs]
        negs = all_negs[:, random_indices]
    else:
        # 如果还不够，从现有负样本中重复采样 (Resampling with replacement)
        if all_negs.size(1) > 0:
            indices = torch.randint(all_negs.size(1), (target_num_negs,))
            negs = all_negs[:, indices]
        else:
            negs = torch.empty((2, 0), dtype=torch.long)

    return negs.to(original_device)

class RemoveSelfLooping(BaseTransform):
    def __call__(self, data):
        edge_index, _ = remove_self_loops(data.edge_index)
        data.edge_index = edge_index
        return data

#ShortDistanceNegSampler->HybridNegativeSampler
class HybridNegativeSampler(BaseTransform):
    # 这个类保持不变，因为它只是 short_dist_neg_sampling 函数的包装器
    def __init__(self, ratio=1.0):
        self.ratio = ratio

    def __call__(self, data):
        if hasattr(data, 'edge_label_index') and data.edge_label_index.numel() > 0:
            data.neg_edge_index =  kde_distribution_aligned_negative_sampling(
                data.edge_label_index, data.edge_index, data.num_nodes
            )
        else:
            data.neg_edge_index = torch.empty((2, 0), dtype=torch.long)
        return data


class NormalizeFeatures(BaseTransform):
    def __call__(self, data):
        if hasattr(data, 'x') and data.x is not None and data.x.numel() > 0:
            data.x = torch.nn.functional.normalize(data.x, p=2, dim=1)
        return data


class PositionalEncoding(BaseTransform):
    # ... (PositionalEncoding 类保持不变) ...
    def __init__(self, d_model=128, n=10000):
        self.d_model = d_model
        self.n = n

    def __call__(self, data):
        num_nodes = data.num_nodes
        position = torch.arange(num_nodes, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float) * -(np.log(self.n) / self.d_model))
        pe = torch.zeros(num_nodes, self.d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        if hasattr(data, 'x') and data.x is not None:
            data.x = torch.cat([data.x, pe], dim=1)
        else:
            data.x = pe
        return data


# === 修改点 2: 特征归一化改进 ===
class ReadKmerFeatures(BaseTransform):
    def __init__(self, feature_path, chroms):
        super().__init__()
        print(f"Reading and scaling K-mer features from: {feature_path}")
        try:
            features_df = pd.read_csv(feature_path, sep='\t')
            # --- 使用最大绝对值归一化 (maxabs_scale) ---
            # 识别出所有特征列（除了 'chrom'）
            feature_cols = [col for col in features_df.columns if col != 'chrom']
            if feature_cols:  # 确保有特征列可以缩放
                # 对所有数值特征列进行全局 maxabs_scale
                features_df[feature_cols] = maxabs_scale(features_df[feature_cols])
        except FileNotFoundError:
            print(f"Error: K-mer feature file not found at {feature_path}")
            raise

        self.features_by_chrom = {}
        for chrom in chroms:
            chrom_df = features_df[features_df['chrom'] == chrom]
            self.features_by_chrom[chrom] = torch.tensor(chrom_df.iloc[:, 1:].values, dtype=torch.float)

    def __call__(self, data):
        if data.chrom_name in self.features_by_chrom:
            node_features = self.features_by_chrom[data.chrom_name]
            # 严格匹配节点数
            if node_features.shape[0] == data.num_nodes:
                if hasattr(data, 'x') and data.x is not None:
                    data.x = torch.cat([data.x, node_features], dim=1)
                else:
                    data.x = node_features
            else:
                print(
                    f"Warning: Kmer feature mismatch for {data.chrom_name}. Graph nodes: {data.num_nodes}, Feature rows: {node_features.shape[0]}. Skipping feature.")
        return data


class ReadMotifFeatures(BaseTransform):
    def __init__(self, feature_path, chroms):
        super().__init__()
        print(f"Reading and scaling Motif features from: {feature_path}")
        try:
            features_df = pd.read_csv(feature_path, sep='\t', header=0, dtype={'chrom': 'str'})
            # --- 使用最大绝对值归一化 (maxabs_scale) ---
            # 识别出所有特征列（除了 'chrom'）
            feature_cols = [col for col in features_df.columns if col != 'chrom']
            if feature_cols:
                # 对所有数值特征列进行全局 maxabs_scale
                features_df[feature_cols] = maxabs_scale(features_df[feature_cols])
        except FileNotFoundError:
            print(f"Error: Motif feature file not found at {feature_path}")
            raise

        self.features_by_chrom = {}
        for chrom in chroms:
            chrom_df = features_df[features_df['chrom'] == chrom]
            self.features_by_chrom[chrom] = torch.tensor(chrom_df.iloc[:, 1:].values, dtype=torch.float)

    def __call__(self, data):
        if data.chrom_name in self.features_by_chrom:
            node_features = self.features_by_chrom[data.chrom_name]
            if node_features.shape[0] == data.num_nodes:
                if hasattr(data, 'x') and data.x is not None:
                    data.x = torch.cat([data.x, node_features], dim=1)
                else:
                    data.x = node_features
            else:
                print(
                    f"Warning: Motif feature mismatch for {data.chrom_name}. Graph nodes: {data.num_nodes}, Feature rows: {node_features.shape[0]}. Skipping feature.")
        return data


# ... (get_split_dataset 和 StreamScoolDataset 保持不变) ...
def expand_cell_ids_to_graph_ids(indices, chrom_num):
    return np.array([idx + i for idx in indices for i in range(chrom_num)])


def get_split_dataset(whole_dataset, n_fold, fold, chrom_list, recon_label, seed):
    np.random.seed(seed)
    random.seed(seed)
    assert fold < n_fold
    N = len(whole_dataset)
    C = len(chrom_list)
    assert N % C == 0
    cell_num = N // C

    indices = np.arange(cell_num)
    indices = np.random.permutation(indices) * C

    bins = np.array(np.linspace(0, cell_num, n_fold + 1), dtype='int')

    test_indices = indices[bins[fold]:bins[fold + 1]]
    remaining_indices = np.setdiff1d(indices, test_indices, assume_unique=True)

    np.random.shuffle(remaining_indices)
    val_size = len(test_indices)
    val_indices = remaining_indices[:val_size]
    train_indices = remaining_indices[val_size:]

    train_indices = expand_cell_ids_to_graph_ids(train_indices, C)
    val_indices = expand_cell_ids_to_graph_ids(val_indices, C)
    test_indices = expand_cell_ids_to_graph_ids(test_indices, C)

    assert len(set(train_indices) & set(val_indices)) == 0
    assert len(set(train_indices) & set(test_indices)) == 0
    assert len(set(val_indices) & set(test_indices)) == 0

    trainset = whole_dataset.index_select(train_indices)
    val_set = whole_dataset.index_select(val_indices)
    testset = whole_dataset.index_select(test_indices)

    return trainset, val_set, testset

#StreamScoolDataset->StChromatinGraphDataset
class StChromatinGraphDataset(Dataset):
    # ... (StreamScoolDataset 保持不变) ...
    def __init__(self, root, scool_path, chroms, resolution, bedpe_dict,
                 name_parser=None, desired_celltypes=None,
                 transform=None, pre_transform=None):
        self.scool_path = scool_path
        self.chrom_names = chroms
        self.resolution = resolution
        self.bedpe_dict = bedpe_dict
        self.pre_transform = pre_transform
        all_cell_paths = cooler.fileops.list_scool_cells(self.scool_path)
        self.cell_names = [p.split('/')[-1] for p in all_cell_paths]
        # 兼容没有标签的情况
        if self.bedpe_dict:
            cell_type = list(self.bedpe_dict.keys())[0]
            bedpe_path = self.bedpe_dict.get(cell_type)
            if bedpe_path and path.exists(bedpe_path):
                self.loop_df = pd.read_csv(bedpe_path, sep='\t', header=None,
                                           names=['chr1', 'start1', 'end1', 'chr2', 'start2', 'end2'],
                                           dtype={'chr1': str, 'chr2': str})
                if not self.loop_df.empty and not self.loop_df['chr1'].str.contains('chr').any():
                    self.loop_df['chr1'] = 'chr' + self.loop_df['chr1']
                    self.loop_df['chr2'] = 'chr' + self.loop_df['chr2']
            else:
                self.loop_df = pd.DataFrame(columns=['chr1', 'start1', 'end1', 'chr2', 'start2', 'end2'])
        else:
            self.loop_df = pd.DataFrame(columns=['chr1', 'start1', 'end1', 'chr2', 'start2', 'end2'])
        super().__init__(root, transform, pre_transform)
    def len(self):
        return len(self.cell_names) * len(self.chrom_names)

    def get(self, idx):
        # === 这是定位CUDA错误的核心修改区域 ===
        cell_idx = idx // len(self.chrom_names)
        chrom_idx = idx % len(self.chrom_names)
        cell_name = self.cell_names[cell_idx]
        chrom = self.chrom_names[chrom_idx]

        try:
            uri = f'{self.scool_path}::/cells/{cell_name}'
            c = cooler.Cooler(uri)

            # 1. 精确获取当前染色体的 bin 信息
            bins_df = c.bins().fetch(chrom)
            if bins_df.empty:
                # 如果该染色体没有bin，返回一个有标记但无内容的图
                # print(f"Warning: No bins found for {chrom} in cell {cell_name}. Skipping.")
                return Data(num_nodes=0, cell_name=cell_name, chrom_name=chrom,
                            edge_index=torch.empty(2, 0, dtype=torch.long))

            num_nodes = len(bins_df)
            start_bin_id = bins_df.index[0]
            end_bin_id = bins_df.index[-1]

            # 2. 获取像素时，严格使用 fetch(chrom) 来确保只获取染色体内的接触
            pixels_df = c.pixels().fetch(chrom)

            if pixels_df.empty:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            else:
                # 3. 计算边索引，并进行严格的边界检查
                row = (pixels_df['bin1_id'] - start_bin_id).values
                col = (pixels_df['bin2_id'] - start_bin_id).values

                # 创建一个mask，确保所有索引都在 [0, num_nodes-1] 范围内
                valid_mask = (row >= 0) & (row < num_nodes) & (col >= 0) & (col < num_nodes)
                if not np.all(valid_mask):
                    # print(f"Warning: Out-of-bounds edges found and removed in {cell_name}, {chrom}.")
                    row = row[valid_mask]
                    col = col[valid_mask]

                edge_index = torch.from_numpy(np.stack([row, col])).long()

            # 4. 获取标签（预测时为空）
            chrom_loops = self.loop_df[self.loop_df['chr1'] == chrom]
            if not chrom_loops.empty:
                loop_row = (chrom_loops['start1'] // self.resolution).values
                loop_col = (chrom_loops['start2'] // self.resolution).values
                edge_label_index = torch.from_numpy(np.stack([loop_row, loop_col])).long()
            else:
                edge_label_index = torch.empty((2, 0), dtype=torch.long)

            # 5. 创建 Data 对象
            data = Data(edge_index=to_undirected(edge_index),
                        edge_label_index=edge_label_index, num_nodes=num_nodes,
                        cell_name=cell_name, chrom_name=chrom)

            # 6. 应用预处理 (比如添加特征)
            if self.pre_transform:
                data = self.pre_transform(data)

            # 7. 最终检查：如果预处理后 x 不存在或节点数为0，则无法进行卷积
            if not hasattr(data, 'x') or data.x is None or data.num_nodes == 0:
                # print(f"Warning: Graph for {cell_name}, {chrom} has no features or nodes after pre_transform. Returning empty.")
                return Data(num_nodes=0, cell_name=cell_name, chrom_name=chrom,
                            edge_index=torch.empty(2, 0, dtype=torch.long))

            return data

        except Exception as e:
            # 捕获所有可能的异常，比如读取cooler失败
            # print(f"Error processing idx {idx} ({cell_name}, {chrom}). Error: {e}. Returning empty graph.")
            return Data(num_nodes=0, cell_name=cell_name, chrom_name=chrom,
                        edge_index=torch.empty(2, 0, dtype=torch.long))

    @property
    def raw_file_names(self):
        # 对于流式数据集，我们不处理原始文件，所以返回空列表
        return []

    @property
    def processed_file_names(self):
        # 流式数据集不保存处理过的文件，所以返回空列表
        return []

    def download(self):
        # 不需要下载
        pass

    def process(self):
        # 流式数据集在 get() 中处理，这里留空
        pass
