# predict_fold.py — ADAPTED TO NEW REFACTORED CODEBASE

import os
import sys
import json
import random
import numpy as np
import torch

from torch_geometric import transforms as T

# --- 修改点 1: 导入路径和类名更新 (embed.py) ---
# nn_data -> embed
# ScoolDataset -> ChromatinGraphDataset
# StreamScoolDataset -> StChromatinGraphDataset
from embed import (
    ChromatinGraphDataset, StChromatinGraphDataset,
    get_split_dataset,
    RemoveSelfLooping, NormalizeFeatures,
    PositionalEncoding, ReadKmerFeatures, ReadMotifFeatures
)

from seq_embed import SequenceEmbedding

# --- 修改点 2: 导入路径和类名更新 (imput.py) ---
# imputation -> imput
# Imputer -> ChromatinImputer
from imput import ChromatinImputer

# --- 修改点 3: 导入路径和类名更新 (loopcalling.py) ---
# loop_calling -> loopcalling
# GnnLoopCaller -> DeepLoopCaller
from loopcalling import DeepLoopCaller

from utils import get_imputes_scool_paths
# from configs import DATA_SPLIT_SEED, SEED

# Global random seed for reproducibility
SEED = 1111

# Random seed specifically for data splitting
DATA_SPLIT_SEED = 1111
###############################################
# Feature builder — EXACTLY SAME AS VGloop.py
###############################################
def build_feature_transform(
    ablation_mode,
    seq_cache_dir,
    chroms,
    kmer_path=None,
    motif_path=None,
    resolution=10000,
    seq_dim=128
):
    tf = [RemoveSelfLooping()]

    if ablation_mode == "pos_only":
        tf.append(PositionalEncoding())

    elif ablation_mode == "kmer_motif_pos":   # BASELINE
        tf.append(ReadKmerFeatures(kmer_path, chroms))
        tf.append(ReadMotifFeatures(motif_path, chroms))
        tf.append(PositionalEncoding())
        
    elif ablation_mode == "seq_only":
        tf.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )

    elif ablation_mode == "seq_pos":
        tf.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )
        tf.append(PositionalEncoding())

    elif ablation_mode == "kmer_motif":
        tf.append(ReadKmerFeatures(kmer_path, chroms))
        tf.append(ReadMotifFeatures(motif_path, chroms))

    elif ablation_mode == "seq_kmer_motif":
        tf.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )
        tf.append(ReadKmerFeatures(kmer_path, chroms))
        tf.append(ReadMotifFeatures(motif_path, chroms))

    elif ablation_mode == "seq_kmer_motif_pos":
        tf.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )
        tf.append(ReadKmerFeatures(kmer_path, chroms))
        tf.append(ReadMotifFeatures(motif_path, chroms))
        tf.append(PositionalEncoding())

    else:
        raise ValueError(f"Unknown ablation mode: {ablation_mode}")

    tf.append(NormalizeFeatures())
    return T.Compose(tf)


###############################################
# Main
###############################################
def main(run_time, K, ablation_mode):
    print(f"\n======== Predict Fold={run_time} | Mode={ablation_mode} ========")

    # seeds — MUST match pipeline
    seed = SEED + run_time
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # 确保 run_id 与训练时一致
    run_id = f"mES_k{K}_run{run_time}_{ablation_mode}_GNNFINE"

    model_dir = "models"
    pred_root = "kfold_predictions"
    refined_data_dir = "data/mES/refined_scools"
    imputation_dataset_path = "data/mES/filtered_imputation_dataset"

    os.makedirs(os.path.join(pred_root, f"fold_{run_time}"), exist_ok=True)

    chroms = [f"chr{i}" for i in range(1, 20)]

    coarse_scool = "/public/home/hpc254793002/scGSLoop_assets/data/mES/nagano_100kb_filtered.scool"
    finer_scool  = "/public/home/hpc254793002/scGSLoop_assets/data/mES/nagano_10kb_filtered.scool"

    kmer_path  = "/public/home/hpc254793002/scGSLoop_assets/data/graph_features/mouse/mm10.10kb.kmer.csv"
    motif_path = "/public/home/hpc254793002/scGSLoop_assets/data/graph_features/mouse/CTCF_mm10.10kb.input.csv"
    seq_cache_dir = "/public/home/hpc254793002/VGNAE_CNN_MES/data/mES/seq_embedding_cache"

    bedpe_dict = {
        "ES": "/public/home/hpc254793002/scGSloop/scGSLoop-main/data/mES/ES.bedpe"
    }

    # --------------------------------------------------
    # Load coarse dataset → get test split
    # --- 修改点 4: 使用 ChromatinGraphDataset ---
    raw_dataset = ChromatinGraphDataset(
        imputation_dataset_path,
        coarse_scool,
        chroms, 100000,
        bedpe_dict,
        pre_transform=T.Compose([RemoveSelfLooping(), T.LocalDegreeProfile()])
    )

    # get_split_dataset 逻辑未变，直接调用
    _, _, test_set = get_split_dataset(
        raw_dataset, 10, run_time,
        raw_dataset.chrom_names, "loop",
        DATA_SPLIT_SEED
    )

    # --------------------------------------------------
    # Load imputer
    # --- 修改点 5: 使用 ChromatinImputer 并指定 encoder_type ---
    imputer = ChromatinImputer(
        run_id,
        K,
        f"{model_dir}/{run_id}_impute.pt",
        raw_dataset.num_features,
        encoder_type="VGNAE" # 必须显式指定，以匹配训练时的设置
    )
    imputer.load_model()

    _, _, test_scool_path = get_imputes_scool_paths(
        refined_data_dir,
        f"{run_id}_finer_imputed"
    )

    # 执行插补
    imputer.impute_dataset(test_set, finer_scool, test_scool_path, None, 4)

    # --------------------------------------------------
    # Build test dataset
    transform = build_feature_transform(
        ablation_mode,
        seq_cache_dir,
        chroms,
        kmer_path,
        motif_path,
        10000,
        seq_dim=128
    )

    # --- 修改点 6: 使用 StChromatinGraphDataset (流式数据集) ---
    gnn_test = StChromatinGraphDataset(
        root=None,
        scool_path=test_scool_path,
        chroms=chroms,
        resolution=10000,
        bedpe_dict={},
        pre_transform=transform
    )

    # --------------------------------------------------
    # Load loop caller
    # 读取配置文件以获取输入维度
    with open(f"{model_dir}/{run_id}_loopcaller.json") as f:
        model_conf = json.load(f)

    # --- 修改点 7: 使用 DeepLoopCaller ---
    caller = DeepLoopCaller(
        run_id,
        chroms,
        f"{model_dir}/{run_id}.pt",
        model_conf["in_channels"],
        # 注意: 预测时通常不需要 train/val dataset, 传入 None
        train_dataset=None,
        val_dataset=None,
        encoder_type="VGNAE" # 确保与训练时一致
    )

    # --------------------------------------------------
    # Predict
    # --- 逻辑说明: 预测过程不需要负采样 (Negative Sampling) ---
    # 预测是针对数据集中存在的边（或全图）进行的，
    # 新的 kde_distribution_aligned_negative_sampling 仅用于训练时的 Loss 计算，
    # 不影响 predict() 方法的内部逻辑。
    out_dir = os.path.join(pred_root, f"fold_{run_time}")
    caller.predict(
        dataset=gnn_test,
        output_dir=out_dir,
        threshold=0.0, # Score cutoff is set here; post-processing must not add another cutoff.
        resolution=10000
    )

    print("Prediction finished.")


###############################################
# Entry
###############################################
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python predict_fold.py <fold> <K> <ablation_mode>")
        sys.exit(1)

    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
