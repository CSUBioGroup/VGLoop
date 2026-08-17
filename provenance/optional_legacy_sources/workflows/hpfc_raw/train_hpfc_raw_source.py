# -*- coding: utf-8 -*-
# !/usr/bin/env python3
# VGloop.py
# pipeline->VGloop
import os
import os.path
import sys
import numpy as np
import random

print("CUDA_VISIBLE_DEVICES =", os.environ.get('CUDA_VISIBLE_DEVICES'))
import torch

from torch_geometric import transforms as T
# ScoolDataset->ChromatinGraphDataset
# ShortDistanceNegSampler->HybridNegativeSampler
from embed import (
    ChromatinGraphDataset, NormalizeFeatures,
    RemoveSelfLooping, PositionalEncoding,
    ReadKmerFeatures, ReadMotifFeatures,
    HybridNegativeSampler, get_split_dataset
)

from seq_embed import SequenceEmbedding
# Imputer->ChromatinImputer
from imput import ChromatinImputer
# GnnLoopCaller->DeepLoopCaller
from loopcalling import DeepLoopCaller
from utils import (
    get_imputes_scool_paths,
    get_loop_calling_dataset_paths
)
from utils import hpc_celltype_parser, get_imputes_scool_paths

# from configs import DATA_SPLIT_SEED, SEED
# Global random seed for reproducibility
SEED = 1111
# Random seed specifically for data splitting
DATA_SPLIT_SEED = 1111


############################################################
# Feature Ablation Settings
#
# Supported ablation modes:
#   1. "seq_only"           only DNA sequence embedding
#   2. "seq_pos"            sequence + positional encoding
#   3. "pos_only"           only position
#   4. "kmer_motif"         kmer+motif
#   5. "kmer_motif_pos"     k-mer + motif + position (baseline)
#   6. "seq_kmer_motif"     sequence + k-mer + motif
#   7. "seq_kmer_motif_pos" sequence + kmer + motif + positional
############################################################

def build_feature_transform(
        ablation_mode,
        seq_cache_dir,
        chroms,
        kmer_path=None,
        motif_path=None,
        resolution=10000,
        seq_dim=128
):
    """
    Build transform pipeline according to ablation mode.
    """

    transform_list = [RemoveSelfLooping()]

    # 1. sequence only
    if ablation_mode == "seq_only":
        transform_list.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )

    # 2. sequence + positional
    elif ablation_mode == "seq_pos":
        transform_list.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )
        transform_list.append(PositionalEncoding())

    # 3. only position
    # elif ablation_mode == "seq_motif":
    #     transform_list.append(
    #         SequenceEmbedding(
    #             seq_cache_dir=seq_cache_dir,
    #             chroms=chroms,
    #             resolution=resolution,
    #             embed_dim=seq_dim
    #         )
    #     )
    #     transform_list.append(ReadMotifFeatures(motif_path, chroms))
    elif ablation_mode == "pos_only":
        transform_list.append(PositionalEncoding())


    # 4: kmer + motif
    elif ablation_mode == "kmer_motif":
        transform_list.append(ReadKmerFeatures(kmer_path, chroms))
        transform_list.append(ReadMotifFeatures(motif_path, chroms))

    # 5. kmer + motif + position(baseline)
    elif ablation_mode == "kmer_motif_pos":
        transform_list.append(ReadKmerFeatures(kmer_path, chroms))
        transform_list.append(ReadMotifFeatures(motif_path, chroms))
        transform_list.append(PositionalEncoding())

    # 6. sequence + kmer + motif
    elif ablation_mode == "seq_kmer_motif":
        transform_list.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )
        transform_list.append(ReadKmerFeatures(kmer_path, chroms))
        transform_list.append(ReadMotifFeatures(motif_path, chroms))

    # 7. sequence + kmer + motif + positional
    elif ablation_mode == "seq_kmer_motif_pos":
        transform_list.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )
        transform_list.append(ReadKmerFeatures(kmer_path, chroms))
        transform_list.append(ReadMotifFeatures(motif_path, chroms))
        transform_list.append(PositionalEncoding())



    else:
        raise ValueError(f"Unknown ablation mode: {ablation_mode}")

    # Normalize at the end
    transform_list.append(NormalizeFeatures())

    return T.Compose(transform_list)


############################################################
# Main Pipeline
############################################################

if __name__ == "__main__":
    # Example usage:
    #   python pipeline.py <fold_id> <K> <ablation_mode>
    #
    # Default ablation: seq_pos
    #

    run_time = int(sys.argv[1])
    K = int(sys.argv[2])
    ablation_mode = sys.argv[3] if len(sys.argv) > 3 else "seq_pos"
    skip_imputer = len(sys.argv) > 4 and sys.argv[4] in {"--skip-imputer", "skip_imputer", "skip-imputer"}

    print(f"\n========== Ablation Mode: {ablation_mode} ==========\n")
    print(f"Skip imputer: {skip_imputer}")

    # Set reproducibility seeds
    SEED = SEED + run_time
    DATA_SPLIT_SEED = DATA_SPLIT_SEED

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # run_id = f"mES_k{K}_run{run_time}_{ablation_mode}_GNNFINE"
    run_id = f"Human_k{K}_run{run_time}_{ablation_mode}_GNNFINE"
    model_dir = "models"

    ####################################################
    # Dataset Paths
    ####################################################

    imputation_dataset_path = "data/hpfc/filtered_imputation_dataset"
    coarse_scool = '/home/liyiting/scGSloop/scGSLoop_assets/data/human_prefrontal_cortex/lee_100kb_filtered.scool'
    finer_scool = '/home/liyiting/scGSloop/scGSLoop_assets/data/human_prefrontal_cortex/lee_10kb_filtered.scool'
    # Genome FASTA for sequence embedding
    # fasta_path = "/home/liyiting/data/mm10/mm10.fa"
    fasta_path = "/home/liyiting/data/hg19/hg19.fa"
    # External feature files
    kmer_feature_path = '/home/liyiting/scGSloop/scGSLoop_assets/data/graph_features/human/hg19.10kb.kmer.csv'
    motif_feature_path = '/home/liyiting/scGSloop/scGSLoop_assets/data/graph_features/human/CTCF_hg19.10kb.input.csv'
    seq_cache_dir = "/home/liyiting/VGloop_CNN_HPFC/0113/data/hpfc/seq_embedding_cache"

    refined_data_dir = "data/hpfc/refined_scools"
    imputed_coarse_scool_name = f"{run_id}_coarse_imputed"
    imputed_finer_scool_name = f"{run_id}_finer_imputed"

    graph_dir = "/home1/liyiting/VGNAE/tmp1/graph_data"
    image_dir = "image_data"
    loop_calling_dataset_name = f"{run_id}_graph"

    loop_calling_train, loop_calling_val, loop_calling_test = \
        get_loop_calling_dataset_paths(graph_dir, loop_calling_dataset_name)

    chroms = [f"chr{i}" for i in range(1, 23)]
    bedpe_dict = {
        'MG': '/home/liyiting/scGSloop/scGSLoop-main/data/human_prefrontal_cortex/MG.bedpe',
        'Neuron': '/home/liyiting/scGSloop/scGSLoop-main/data/human_prefrontal_cortex/Neuron.bedpe',
        'ODC': '/home/liyiting/scGSloop/scGSLoop-main/data/human_prefrontal_cortex/ODC.bedpe'
    }

    ####################################################
    # 1. IMPUTATION STAGE
    ####################################################

    if skip_imputer:
        print("\n===== Skipping Imputer =====")
        print("Loop caller will train directly on raw finer_scool.")
    else:
        raw_coarse_dataset = ChromatinGraphDataset(
            imputation_dataset_path,
            coarse_scool,
            chroms,
            100000,
            bedpe_dict,
            name_parser=hpc_celltype_parser,
            desired_celltypes=['MG', 'ODC', 'Neuron'],
            pre_transform=T.Compose([
                RemoveSelfLooping(),
                T.LocalDegreeProfile()
            ])
        )

        raw_coarse_train, raw_coarse_val, _ = get_split_dataset(
            raw_coarse_dataset,
            10,
            run_time,
            raw_coarse_dataset.chrom_names,
            "loop",
            DATA_SPLIT_SEED
        )

        imputed_finer_scool_train, imputed_finer_scool_val, _ = \
            get_imputes_scool_paths(refined_data_dir, imputed_finer_scool_name)
        # imputer->chromatin_imputer
        chromatin_imputer = ChromatinImputer(
            run_id,
            K,
            f"{model_dir}/{run_id}_impute.pt",
            raw_coarse_train.num_features,
            raw_coarse_train,
            raw_coarse_val,
            encoder_type="VGNAE"
        )

        print("\n===== Training Imputer =====")
        chromatin_imputer.train()
        chromatin_imputer.load_model()

        print("\n===== Imputing Dataset =====")
        chromatin_imputer.impute_dataset(raw_coarse_train, finer_scool, imputed_finer_scool_train, None, 4)
        chromatin_imputer.impute_dataset(raw_coarse_val, finer_scool, imputed_finer_scool_val, None, 4)

    ####################################################
    # 2. LOOP CALLING STAGE (核心修改：在原始数据集上训练)
    ####################################################
    # 修复原代码中的拼写错误：原来写的是 chroms_all，应为 chroms
    train_chroms = chroms[:15]
    val_chroms = chroms[15:]

    print("\n===== Preparing RAW Dataset for Loop Calling =====")

    # 1. 定义存储在 graph_data 下的原始数据缓存路径
    universal_train_root = os.path.join(graph_dir, "hpfc_train_chroms_raw")
    universal_val_root = os.path.join(graph_dir, "hpfc_val_chroms_raw")

    # 2. 读取完整的原始数据 (finer_scool)，注意这里不传入 imputed 数据！
    full_train_dataset = ChromatinGraphDataset(
        root=universal_train_root,
        scool_path=finer_scool,  # <--- 关键修改：直接使用原始稀疏数据集
        chrom_names=train_chroms,
        resolution=10000,
        celltype_bedpe_dict=bedpe_dict,
        name_parser=hpc_celltype_parser,
        desired_celltypes=['MG', 'ODC', 'Neuron'],
        pre_transform=build_feature_transform(
            ablation_mode, seq_cache_dir, train_chroms, kmer_feature_path, motif_feature_path, 10000, 128
        )
    )

    full_val_dataset = ChromatinGraphDataset(
        root=universal_val_root,
        scool_path=finer_scool,  # <--- 关键修改：直接使用原始稀疏数据集
        chrom_names=val_chroms,
        resolution=10000,
        celltype_bedpe_dict=bedpe_dict,
        name_parser=hpc_celltype_parser,
        desired_celltypes=['MG', 'ODC', 'Neuron'],
        pre_transform=build_feature_transform(
            ablation_mode, seq_cache_dir, val_chroms, kmer_feature_path, motif_feature_path, 10000, 128
        )
    )

    # 3. 严格对齐 10 折交叉验证的名单，防止测试集泄露！
    num_cells = len(full_train_dataset.cell_names)
    indices = np.arange(num_cells)
    np.random.seed(DATA_SPLIT_SEED)  # 固定种子 1111
    shuffled_indices = np.random.permutation(indices)
    bins = np.array(np.linspace(0, num_cells, 11), dtype='int')

    # 切分出当前折的测试细胞、验证细胞和训练细胞
    test_cells = shuffled_indices[bins[run_time]: bins[run_time + 1]]
    val_cells = shuffled_indices[bins[(run_time + 1) % 10]: bins[(run_time + 1) % 10 + 1]]
    train_cells = np.setdiff1d(shuffled_indices, np.concatenate([test_cells, val_cells]))


    # 将细胞索引映射为图（基因组对）索引
    def cell_to_graph_idx(cell_indices, chrom_list):
        c = len(chrom_list)
        return np.array([idx * c + i for idx in cell_indices for i in range(c)])


    # 4. 使用 index_select 从全集中提取纯净的训练集和验证集
    gnn_train_set = full_train_dataset.index_select(cell_to_graph_idx(train_cells, train_chroms))
    gnn_val_set = full_val_dataset.index_select(cell_to_graph_idx(val_cells, val_chroms))

    ####################################################
    # 3. TRAIN LOOP CALLER
    ####################################################

    gnn_caller = DeepLoopCaller(
        run_id,
        chroms,
        f"{model_dir}/{run_id}.pt",
        in_channels=gnn_train_set.num_features,
        train_dataset=gnn_train_set,
        val_dataset=gnn_val_set,
        log_dir=f"NOHUP/tmp/{run_id}",
        encoder_type="VGNAE",
        # 显式声明 full_dataset=False 以启用 RandomSampler，实现 1-2 天跑完
        ablation_settings={'full_dataset': False, 'monitor_output': False}
    )

    print("\n===== Training Loop Caller on RAW DATA =====")
    gnn_caller.train()

    import json

    model_config = {
        'run_id': run_id,
        'in_channels': gnn_train_set[0].num_features,
        'model_class': 'DeepLoopCaller',
        'data_source_used': 'raw_data_finer_scool',  # 记录一下是用原始数据训练的
        'test_cells': test_cells.tolist()  # 保存测试集细胞名单，方便核对
    }
    config_path = os.path.join(model_dir, f'{run_id}_loopcaller.json')
    with open(config_path, 'w') as f:
        json.dump(model_config, f, indent=4)
    print(f"Model config saved to {config_path}")

    print("\n===== Pipeline Finished Successfully =====")
