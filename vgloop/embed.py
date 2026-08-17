# embed.py
# nn_data.py->embed.py (鏍规嵁 deepseek 淇敼鎰忚绮剧‘淇敼)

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
# 瀵煎叆 maxabs_scale 鐢ㄤ簬鐗瑰緛褰掍竴鍖?try:
    from .seq_embed import SequenceEmbedding
except ImportError:  # pragma: no cover - legacy direct-script execution
    from seq_embed import SequenceEmbedding
from sklearn.preprocessing import maxabs_scale
from torch_geometric.utils import negative_sampling # 纭繚鏂囦欢椤堕儴鏈夎繖涓鍏?
#easy_to_device->move_data_to_device
def move_data_to_device(data, device, attrs_to_remove=None):
    if attrs_to_remove is None: attrs_to_remove = []
    keys = data.keys() if callable(data.keys) else data.keys
    attrs_to_move = [key for key in keys if key not in attrs_to_remove]
    return data.to(device, *attrs_to_move, non_blocking=True)

#ScoolDataset->ChromatinGraphDataset
class ChromatinGraphDataset(Dataset):
    # ... (ScoolDataset 绫讳繚鎸佷笉鍙橈紝鍥犱负淇敼鎰忚娌℃湁娑夊強瀹? ...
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
            # 淇锛氬綋 celltype_bedpe_dict 涓虹┖鏃讹紝閬垮厤 KeyErrror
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
        # 1. 鍑嗗 Loop 鏍囩鏁版嵁 (閫昏緫淇濇寔涓嶅彉锛岀‘淇濆鐞嗙┖bedpe)
        loops_by_chrom = {}
        if self.celltype_bedpe_dict:
            # ... (杩欓儴鍒嗚鍙?bedpe 鐨勪唬鐮佷繚鎸佷笉鍙? ...
            # 涓鸿妭鐪佺瘒骞呯渷鐣ワ紝璇蜂繚鐣欎綘鍘熸湁鐨勮鍙栭€昏緫
            pass # 鍗犱綅
        else:
            loops_by_chrom = {chrom: pd.DataFrame(columns=['chr1', 'start1', 'end1', 'chr2', 'start2', 'end2']) for
                              chrom in self.chrom_names}
        
        # 濡傛灉涓婃柟鏄?pass锛岃繖閲岄渶瑕侀噸鏂拌ˉ涓婅鍙栭€昏緫锛屾垨鑰呬綘鐩存帴澶嶅埗涓嬮潰鐨勫畬鏁村嚱鏁?        # 涓轰簡鏂逛究锛岃繖閲屾彁渚涘畬鏁寸殑 process 鍑芥暟鏇挎崲锛?
        # --- 閲嶆柊鏋勫缓瀹屾暣鐨?loops_by_chrom 閫昏緫 ---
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
            # 鎻愬墠璇诲彇 Cooler锛屽け璐ュ垯鏁翠釜缁嗚優鐨勬墍鏈夋煋鑹蹭綋閮藉瓨涓虹┖
            cell_failed = False
            try:
                uri = f'{self.scool_path}::/cells/{cell_name}'
                c = cooler.Cooler(uri)
                cell_bins_df = c.bins()[:]
                cell_pixels_df = c.pixels()[:]
            except Exception as e:
                print(f"\nWarning: Failed to read cell '{cell_name}'. Error: {e}")
                cell_failed = True
                # 涓嶈 continue锛岃杩涘叆寰幆鐢熸垚绌烘枃浠?
            for chrom in self.chrom_names:
                file_name = f'{cell_name.replace("/", "_")}_{chrom}.pt'
                save_path = path.join(self.processed_dir, file_name)
                
                try:
                    if cell_failed:
                        raise Exception("Cell read failed previously")

                    chrom_bins = cell_bins_df[cell_bins_df['chrom'] == chrom]
                    if chrom_bins.empty: 
                        # 鏌撹壊浣撴棤鏁版嵁锛屼繚瀛樼┖鍥?                        raise Exception("No bins for this chromosome")
                    
                    num_nodes = len(chrom_bins)
                    start_bin_id = chrom_bins.index[0]
                    end_bin_id = chrom_bins.index[-1]
                    
                    # 绛涢€夊儚绱?                    intra_mask = ((cell_pixels_df['bin1_id'] >= start_bin_id) & 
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

                    # 澶勭悊鏍囩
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
                    
                    # 姝ｅ父淇濆瓨
                    torch.save(data, save_path)

                except Exception as e:
                    # 銆愭牳蹇冧慨澶嶃€戯細鎹曡幏寮傚父鍚庯紝淇濆瓨涓€涓悎娉曠殑绌?Data 瀵硅薄锛?                    # 杩欐牱 dataset.get(idx) 灏辫兘璇诲埌涓€涓┖鍥撅紝鑰屼笉鏄姤閿?FileNotFoundError
                    # print(f"Saving empty graph for {cell_name} {chrom} due to: {e}")
                    
                    empty_data = Data(
                        x=None, 
                        edge_index=torch.empty((2, 0), dtype=torch.long),
                        edge_label_index=torch.empty((2, 0), dtype=torch.long),
                        num_nodes=0, # 鏍囪涓虹┖鑺傜偣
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


# ==================== Transform 绫?====================

def colwise_in(edge_index, loop_index, num_nodes):
    # ... (colwise_in 鍑芥暟淇濇寔涓嶅彉) ...
    if edge_index.numel() == 0 or loop_index.numel() == 0:
        return torch.zeros(edge_index.size(1), dtype=torch.bool)

    # 纭繚涓婁笁瑙掍互杩涜鍞竴姣旇緝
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

# === 淇敼鐐?1: 鍔ㄦ€佽礋閲囨牱鏀硅繘 ===
# 鏇挎崲 short_dist_neg_sampling 鍑芥暟鐨勫疄鐜?#short_dist_neg_sampling->biologically_constrained_negative_sampling-> kde_distribution_aligned_negative_sampling
def kde_distribution_aligned_negative_sampling(loop_index, contact_index, num_nodes, lower=10, higher=1000):
    """
    鍩轰簬KDE鍒嗗竷瀵归綈鐨勮礋閲囨牱绛栫暐 (Novelty Implementation).
    
    閫昏緫锛?    1. Hard Negatives: 浼樺厛浠?contact_index (鐪熷疄浜や簰闈濴oop) 涓噰鏍枫€?    2. Distribution-Aligned Negatives: 鍓╀綑閮ㄥ垎锛屼娇鐢?KDE 鎷熷悎姝ｆ牱鏈殑璺濈鍒嗗竷锛?       浠庝腑閲囨牱鐢熸垚璺濈 d锛屽啀鐢熸垚璐熸牱鏈€傝繖姣?scGSLoop 鐨勫潎鍖€/浜哄伐瑙勫垯閲囨牱鏇寸鍚堢敓鐗╁鑳屾櫙銆?    """
    original_device = loop_index.device
    cpu_loop_index = loop_index.to('cpu')
    cpu_contact_index = contact_index.to('cpu')

    # --- Part 1: 鑾峰彇鐪熷疄鐨?Hard Negatives (Observed but not Loops) ---
    is_in_loop = colwise_in(cpu_contact_index, cpu_loop_index, num_nodes)
    contact_negs = cpu_contact_index[:, ~is_in_loop]

    target_num_negs = loop_index.size(1)
    if target_num_negs == 0:
        return torch.empty((2, 0), dtype=torch.long, device=original_device)

    # 濡傛灉鐪熷疄璐熸牱鏈冻澶燂紝鐩存帴杩斿洖锛堣繖閮ㄥ垎鏄渶楂樿川閲忕殑锛?    if contact_negs.size(1) >= target_num_negs:
        random_indices = torch.randperm(contact_negs.size(1))[:target_num_negs]
        negs = contact_negs[:, random_indices]
        return negs.to(original_device)

    # --- Part 2: KDE 鍒嗗竷瀵归綈閲囨牱 (鏇夸唬鍘熸潵鐨勪汉宸?for 寰幆) ---
    # 璁＄畻姝ｆ牱鏈殑璺濈鍒嗗竷
    pos_dist = (cpu_loop_index[1] - cpu_loop_index[0]).float().numpy()
    
    # 闃叉姝ｆ牱鏈お灏戞棤娉曟嫙鍚?KDE
    if len(pos_dist) > 5:
        try:
            # 鎷熷悎 KDE
            kde = stats.gaussian_kde(pos_dist)
            
            # 闇€瑕佺敓鎴愮殑鏁伴噺
            num_to_generate = target_num_negs - contact_negs.size(1)
            # 澶氱敓鎴?2 鍊嶄互闃茶繃婊?            num_to_sample = num_to_generate * 2
            
            # 浠庡垎甯冧腑閲囨牱璺濈
            sampled_dists = kde.resample(num_to_sample).reshape(-1)
            
            # 鎴柇璺濈锛堜繚鎸佺墿鐞嗙害鏉燂級锛氬繀椤诲湪 [lower, higher] 鑼冨洿鍐?            # 杩欓噷瀵瑰簲鍘熸潵浠ｇ爜鐨?k range锛屼絾鐜板湪鏄鐜囧垎甯冪殑
            sampled_dists = np.clip(sampled_dists, lower, higher).astype(int)
            
            # 鐢熸垚璧风偣 i
            # 鏃㈢劧璺濈宸茬粡纭畾锛屾垜浠殢鏈洪€夋嫨璧风偣 i
            # 纭繚 i + dist < num_nodes
            valid_starts_list = []
            valid_ends_list = []
            
            # 鍚戦噺鍖栫敓鎴愶細闅忔満鐢熸垚璧风偣锛岃嫢瓒婄晫鍒欏彇妯℃垨閲嶇疆
            rand_starts = np.random.randint(0, num_nodes, size=num_to_sample)
            
            # 璁＄畻缁堢偣
            rand_ends = rand_starts + sampled_dists
            
            # 杩囨护瓒婄晫鐨?            valid_mask = rand_ends < num_nodes
            final_rows = rand_starts[valid_mask]
            final_cols = rand_ends[valid_mask]
            
            # 缁勫悎鎴?Tensor
            kde_generated_negs = torch.tensor(np.stack([final_rows, final_cols]), dtype=torch.long)
            
        except Exception as e:
            # 濡傛灉鎷熷悎澶辫触锛堟瀬灏戞儏鍐碉級锛屽洖閫€鍒扮畝鍗曠殑闅忔満
            print(f"Warning: KDE fitting failed ({e}), falling back to random.")
            kde_generated_negs = torch.empty((2, 0), dtype=torch.long)
    else:
        # 姝ｆ牱鏈お灏戯紝涓嶈繘琛?KDE
        kde_generated_negs = torch.empty((2, 0), dtype=torch.long)

    # --- Part 3: 鍚堝苟涓庤繃婊?---
    
    # 濡傛灉 KDE 鐢熸垚浜嗘牱鏈紝闇€瑕佽繃婊ゆ帀宸茬煡鐨?Contact 鍜?Self-loop (铏界劧 start!=end 宸茬粡淇濊瘉浜嗛潪鑷幆)
    if kde_generated_negs.size(1) > 0:
        # 杩囨护鎺夊凡缁忔槸 Contact 鐨勭偣 (colwise_in)
        is_in_contact = colwise_in(kde_generated_negs, cpu_contact_index, num_nodes)
        pure_kde_negs = kde_generated_negs[:, ~is_in_contact]
    else:
        pure_kde_negs = torch.empty((2, 0), dtype=torch.long)

    # 鍚堝苟锛氱湡瀹炴帴瑙﹁礋鏍锋湰 + KDE 鐢熸垚鐨勮礋鏍锋湰
    all_negs = torch.cat([contact_negs, pure_kde_negs], dim=1)

    # 鏈€缁堥噰鏍?    if all_negs.size(1) >= target_num_negs:
        random_indices = torch.randperm(all_negs.size(1))[:target_num_negs]
        negs = all_negs[:, random_indices]
    else:
        # 濡傛灉杩樹笉澶燂紝浠庣幇鏈夎礋鏍锋湰涓噸澶嶉噰鏍?(Resampling with replacement)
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
    # 杩欎釜绫讳繚鎸佷笉鍙橈紝鍥犱负瀹冨彧鏄?short_dist_neg_sampling 鍑芥暟鐨勫寘瑁呭櫒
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
    # ... (PositionalEncoding 绫讳繚鎸佷笉鍙? ...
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


# === 淇敼鐐?2: 鐗瑰緛褰掍竴鍖栨敼杩?===
class ReadKmerFeatures(BaseTransform):
    def __init__(self, feature_path, chroms):
        super().__init__()
        print(f"Reading and scaling K-mer features from: {feature_path}")
        try:
            features_df = pd.read_csv(feature_path, sep='\t')
            # --- 浣跨敤鏈€澶х粷瀵瑰€煎綊涓€鍖?(maxabs_scale) ---
            # 璇嗗埆鍑烘墍鏈夌壒寰佸垪锛堥櫎浜?'chrom'锛?            feature_cols = [col for col in features_df.columns if col != 'chrom']
            if feature_cols:  # 纭繚鏈夌壒寰佸垪鍙互缂╂斁
                # 瀵规墍鏈夋暟鍊肩壒寰佸垪杩涜鍏ㄥ眬 maxabs_scale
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
            # 涓ユ牸鍖归厤鑺傜偣鏁?            if node_features.shape[0] == data.num_nodes:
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
            # --- 浣跨敤鏈€澶х粷瀵瑰€煎綊涓€鍖?(maxabs_scale) ---
            # 璇嗗埆鍑烘墍鏈夌壒寰佸垪锛堥櫎浜?'chrom'锛?            feature_cols = [col for col in features_df.columns if col != 'chrom']
            if feature_cols:
                # 瀵规墍鏈夋暟鍊肩壒寰佸垪杩涜鍏ㄥ眬 maxabs_scale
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


# ... (get_split_dataset 鍜?StreamScoolDataset 淇濇寔涓嶅彉) ...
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
    # ... (StreamScoolDataset 淇濇寔涓嶅彉) ...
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
        # 鍏煎娌℃湁鏍囩鐨勬儏鍐?        if self.bedpe_dict:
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
        # === 杩欐槸瀹氫綅CUDA閿欒鐨勬牳蹇冧慨鏀瑰尯鍩?===
        cell_idx = idx // len(self.chrom_names)
        chrom_idx = idx % len(self.chrom_names)
        cell_name = self.cell_names[cell_idx]
        chrom = self.chrom_names[chrom_idx]

        try:
            uri = f'{self.scool_path}::/cells/{cell_name}'
            c = cooler.Cooler(uri)

            # 1. 绮剧‘鑾峰彇褰撳墠鏌撹壊浣撶殑 bin 淇℃伅
            bins_df = c.bins().fetch(chrom)
            if bins_df.empty:
                # 濡傛灉璇ユ煋鑹蹭綋娌℃湁bin锛岃繑鍥炰竴涓湁鏍囪浣嗘棤鍐呭鐨勫浘
                # print(f"Warning: No bins found for {chrom} in cell {cell_name}. Skipping.")
                return Data(num_nodes=0, cell_name=cell_name, chrom_name=chrom,
                            edge_index=torch.empty(2, 0, dtype=torch.long))

            num_nodes = len(bins_df)
            start_bin_id = bins_df.index[0]
            end_bin_id = bins_df.index[-1]

            # 2. 鑾峰彇鍍忕礌鏃讹紝涓ユ牸浣跨敤 fetch(chrom) 鏉ョ‘淇濆彧鑾峰彇鏌撹壊浣撳唴鐨勬帴瑙?            pixels_df = c.pixels().fetch(chrom)

            if pixels_df.empty:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            else:
                # 3. 璁＄畻杈圭储寮曪紝骞惰繘琛屼弗鏍肩殑杈圭晫妫€鏌?                row = (pixels_df['bin1_id'] - start_bin_id).values
                col = (pixels_df['bin2_id'] - start_bin_id).values

                # 鍒涘缓涓€涓猰ask锛岀‘淇濇墍鏈夌储寮曢兘鍦?[0, num_nodes-1] 鑼冨洿鍐?                valid_mask = (row >= 0) & (row < num_nodes) & (col >= 0) & (col < num_nodes)
                if not np.all(valid_mask):
                    # print(f"Warning: Out-of-bounds edges found and removed in {cell_name}, {chrom}.")
                    row = row[valid_mask]
                    col = col[valid_mask]

                edge_index = torch.from_numpy(np.stack([row, col])).long()

            # 4. 鑾峰彇鏍囩锛堥娴嬫椂涓虹┖锛?            chrom_loops = self.loop_df[self.loop_df['chr1'] == chrom]
            if not chrom_loops.empty:
                loop_row = (chrom_loops['start1'] // self.resolution).values
                loop_col = (chrom_loops['start2'] // self.resolution).values
                edge_label_index = torch.from_numpy(np.stack([loop_row, loop_col])).long()
            else:
                edge_label_index = torch.empty((2, 0), dtype=torch.long)

            # 5. 鍒涘缓 Data 瀵硅薄
            data = Data(edge_index=to_undirected(edge_index),
                        edge_label_index=edge_label_index, num_nodes=num_nodes,
                        cell_name=cell_name, chrom_name=chrom)

            # 6. 搴旂敤棰勫鐞?(姣斿娣诲姞鐗瑰緛)
            if self.pre_transform:
                data = self.pre_transform(data)

            # 7. 鏈€缁堟鏌ワ細濡傛灉棰勫鐞嗗悗 x 涓嶅瓨鍦ㄦ垨鑺傜偣鏁颁负0锛屽垯鏃犳硶杩涜鍗风Н
            if not hasattr(data, 'x') or data.x is None or data.num_nodes == 0:
                # print(f"Warning: Graph for {cell_name}, {chrom} has no features or nodes after pre_transform. Returning empty.")
                return Data(num_nodes=0, cell_name=cell_name, chrom_name=chrom,
                            edge_index=torch.empty(2, 0, dtype=torch.long))

            return data

        except Exception as e:
            # 鎹曡幏鎵€鏈夊彲鑳界殑寮傚父锛屾瘮濡傝鍙朿ooler澶辫触
            # print(f"Error processing idx {idx} ({cell_name}, {chrom}). Error: {e}. Returning empty graph.")
            return Data(num_nodes=0, cell_name=cell_name, chrom_name=chrom,
                        edge_index=torch.empty(2, 0, dtype=torch.long))

    @property
    def raw_file_names(self):
        # 瀵逛簬娴佸紡鏁版嵁闆嗭紝鎴戜滑涓嶅鐞嗗師濮嬫枃浠讹紝鎵€浠ヨ繑鍥炵┖鍒楄〃
        return []

    @property
    def processed_file_names(self):
        # 娴佸紡鏁版嵁闆嗕笉淇濆瓨澶勭悊杩囩殑鏂囦欢锛屾墍浠ヨ繑鍥炵┖鍒楄〃
        return []

    def download(self):
        # 涓嶉渶瑕佷笅杞?        pass

    def process(self):
        # 娴佸紡鏁版嵁闆嗗湪 get() 涓鐞嗭紝杩欓噷鐣欑┖
        pass
