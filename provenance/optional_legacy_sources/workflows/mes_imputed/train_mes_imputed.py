# -*- coding: utf-8 -*-
#!/usr/bin/env python3
#VGloop.py
#pipeline->VGloop
import os
import os.path
import sys
import numpy as np
import random
import torch

from torch_geometric import transforms as T
#ScoolDataset->ChromatinGraphDataset
#ShortDistanceNegSampler->HybridNegativeSampler
from embed import (
    ChromatinGraphDataset, NormalizeFeatures,
    RemoveSelfLooping, PositionalEncoding,
    ReadKmerFeatures, ReadMotifFeatures,
    HybridNegativeSampler, get_split_dataset
)

from seq_embed import SequenceEmbedding
#Imputer->ChromatinImputer
from imput import ChromatinImputer
#GnnLoopCaller->DeepLoopCaller
from loopcalling import DeepLoopCaller
from utils import (
    get_imputes_scool_paths,
    get_loop_calling_dataset_paths
)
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
##  8."seq_motif"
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

    # 3. seq_motif
    elif ablation_mode == "seq_motif":
        transform_list.append(
            SequenceEmbedding(
                seq_cache_dir=seq_cache_dir,
                chroms=chroms,
                resolution=resolution,
                embed_dim=seq_dim
            )
        )
        transform_list.append(ReadMotifFeatures(motif_path, chroms))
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

    print(f"\n========== Ablation Mode: {ablation_mode} ==========\n")

    # Set reproducibility seeds
    SEED = SEED + run_time
    DATA_SPLIT_SEED = DATA_SPLIT_SEED

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    run_id = f"mES_k{K}_run{run_time}_{ablation_mode}_GNNFINE"
    model_dir = "models"

    ####################################################
    # Dataset Paths
    ####################################################

    imputation_dataset_path = "data/mES/filtered_imputation_dataset"
    coarse_scool = "/public/home/hpc254793002/scGSLoop_assets/data/mES/nagano_100kb_filtered.scool"
    finer_scool = "/public/home/hpc254793002/scGSLoop_assets/data/mES/nagano_10kb_filtered.scool"

    # Genome FASTA for sequence embedding
    fasta_path = "/public/home/hpc254793002/data/mES/bulk_hic_fastq/mm10.fa"

    # External feature files
    kmer_feature_path = "/public/home/hpc254793002/scGSLoop_assets/data/graph_features/mouse/mm10.10kb.kmer.csv"
    motif_feature_path = "/public/home/hpc254793002/scGSLoop_assets/data/graph_features/mouse/CTCF_mm10.10kb.input.csv"
    seq_cache_dir = "/public/home/hpc254793002/VGNAE_CNN_MES/data/mES/seq_embedding_cache"


    refined_data_dir = "data/mES/refined_scools"
    imputed_coarse_scool_name = f"{run_id}_coarse_imputed"
    imputed_finer_scool_name = f"{run_id}_finer_imputed"

    graph_dir = "graph_data"
    image_dir = "image_data"
    loop_calling_dataset_name = f"{run_id}_graph"

    loop_calling_train, loop_calling_val, loop_calling_test = \
        get_loop_calling_dataset_paths(graph_dir, loop_calling_dataset_name)

    chroms = [f"chr{i}" for i in range(1, 20)]
    bedpe_dict = {
        "ES": "/public/home/hpc254793002/scGSloop/scGSLoop-main/data/mES/ES.bedpe"
    }

    ####################################################
    # 1. IMPUTATION STAGE
    ####################################################

    raw_coarse_dataset = ChromatinGraphDataset(
        imputation_dataset_path,
        coarse_scool,
        chroms,
        100000,
        bedpe_dict,
        name_parser=None,
        desired_celltypes=None,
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
    #imputer->chromatin_imputer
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
    # 2. LOOP CALLING STAGE
    ####################################################

    train_chroms = chroms[:10]
    val_chroms = chroms[10:]

    gnn_train_set = ChromatinGraphDataset(
        loop_calling_train,
        imputed_finer_scool_train,
        train_chroms,
        10000,
        bedpe_dict,
        name_parser=None,
        desired_celltypes=None,
        pre_transform=build_feature_transform(
            ablation_mode,
            seq_cache_dir,
            train_chroms,
            kmer_feature_path,
            motif_feature_path,
            10000,
            seq_dim=128
        )
    )

    gnn_val_set = ChromatinGraphDataset(
        loop_calling_val,
        imputed_finer_scool_val,
        val_chroms,
        10000,
        bedpe_dict,
        name_parser=None,
        desired_celltypes=None,
        pre_transform=build_feature_transform(
            ablation_mode,
            seq_cache_dir,
            val_chroms,
            kmer_feature_path,
            motif_feature_path,
            10000,
            seq_dim=128
        )
    )

    ####################################################
    # 3. TRAIN LOOP CALLER
    ####################################################

    gnn_caller = DeepLoopCaller(
        run_id,
        chroms,
        f"{model_dir}/{run_id}.pt",
        gnn_train_set.num_features,
        gnn_train_set,
        gnn_val_set,
        log_dir=f"/public/home/hpc254793002/VGNAE_MES/NOHUP/{run_id}",
        encoder_type="VGNAE"
    )

    print("\n===== Training Loop Caller =====")
    gnn_caller.train()
    import json
    model_config = {
        'run_id': run_id,
        'in_channels': gnn_train_set[0].num_features,
        'model_class': 'DeepLoopCaller',
    }
    config_path = os.path.join(model_dir, f'{run_id}_loopcaller.json')
    with open(config_path, 'w') as f:
        json.dump(model_config, f, indent=4)
    print(f"Model config saved to {config_path}")
    # --- END OF FINAL ADDITION ---
    print("\n===== Pipeline Finished Successfully =====")
