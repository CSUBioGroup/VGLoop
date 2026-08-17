# predict.py

import os
import sys
import torch
import json
import shutil
import numpy as np
from torch_geometric import transforms as T

# 瀵煎叆閰嶇疆
import predict_configs as C
#nn_data->embed
#ScoolDataset->ChromatinGraphDataset
#StreamScoolDataset->StChromatinGraphDataset
# 瀵煎叆鏍稿績妯″潡 (纭繚杩欎簺鏂囦欢鍦ㄥ綋鍓嶇洰褰曟垨 pythonpath 涓?
from embed import (
    ChromatinGraphDataset, StChromatinGraphDataset, 
    RemoveSelfLooping, NormalizeFeatures,
    PositionalEncoding, ReadKmerFeatures, ReadMotifFeatures
)
#imputation->imput
#Imputer->ChromatinImputer
from imput import ChromatinImputer
#loop_calling->loopcalling
#GnnLoopCaller->DeepLoopCaller
from loopcalling import DeepLoopCaller
#post_process->post
from post import PostProcessor

# 灏濊瘯瀵煎叆 SequenceEmbedding
try:
    from seq_embed import SequenceEmbedding
except ImportError:
    print("Warning: seq_embed.py not found. Modes using sequence embedding will fail.")

###############################################
# Feature builder 鈥?COPIED FROM predict_fold.py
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

    # Crucial: Normalize features at the end
    tf.append(NormalizeFeatures())
    return T.Compose(tf)

###############################################
# Main Prediction Flow
###############################################
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Starting Human Prediction Pipeline ---")
    print(f"Model ID: {C.MODEL_ID}")
    print(f"Ablation Mode: {C.ABLATION_MODE}")
    print(f"Intermediate Dir: {C.INTERMEDIATE_ROOT}")
    print(f"Output Dir: {C.OUT_DIR}")
    print(f"Device: {device}")
    
    # 1. Check Model Files
    impute_model_path = os.path.join(C.MODEL_DIR, f'{C.MODEL_ID}_impute.pt')
    loop_model_path = os.path.join(C.MODEL_DIR, f'{C.MODEL_ID}.pt')
    config_path = os.path.join(C.MODEL_DIR, f'{C.MODEL_ID}_loopcaller.json')

    if C.IMPUTE and not os.path.exists(impute_model_path):
        print(f"FATAL: Impute model not found at {impute_model_path}")
        sys.exit(1)
    if not os.path.exists(loop_model_path):
        print(f"FATAL: Loop model not found at {loop_model_path}")
        sys.exit(1)

    # 2. Prepare Directories
    os.makedirs(os.path.dirname(C.OUT_IMPUTED_SCOOL_10KB), exist_ok=True)
    os.makedirs(C.IMPUTATION_DATASET_DIR, exist_ok=True)
    
    final_output_dir = os.path.join(C.OUT_DIR, f'{C.MODEL_ID}_{C.TASK_TAG}')
    os.makedirs(final_output_dir, exist_ok=True)

    # ================= Stage 1: Imputation =================
    target_scool = C.SCOOL_10KB 

    if C.IMPUTE:
        print("\n--- Phase 1: Imputation ---")
        
        # Clean up old temp dataset to prevent PyG caching errors
        if os.path.exists(C.IMPUTATION_DATASET_DIR):
            print(f"Cleaning up temp dataset: {C.IMPUTATION_DATASET_DIR}")
            shutil.rmtree(C.IMPUTATION_DATASET_DIR)
            os.makedirs(C.IMPUTATION_DATASET_DIR, exist_ok=True)
        
        print("Preparing coarse dataset for imputation...")
        raw_coarse_dataset = ChromatinGraphDataset(
            root=C.IMPUTATION_DATASET_DIR,
            scool_path=C.SCOOL_100KB,
            chrom_names=C.CHROMOSOMES,
            resolution=100000, 
            celltype_bedpe_dict={}, # No labels for prediction
            pre_transform=T.Compose([RemoveSelfLooping(), T.LocalDegreeProfile()])
        )
        
        print(f"Initializing Imputer (K={C.K}, VGNAE)...")
        #imputer->chromatin_imputer
        chromatin_imputer = ChromatinImputer(
            run_id=C.MODEL_ID,
            K=C.K,
            model_path=impute_model_path,
            in_channels=raw_coarse_dataset.num_features,
            encoder_type='VGNAE' 
        )
        chromatin_imputer.load_model()
        
        print(f"Imputing dataset to: {C.OUT_IMPUTED_SCOOL_10KB}")
        chromatin_imputer.impute_dataset(
            raw_coarse_dataset, 
            C.SCOOL_10KB, 
            C.OUT_IMPUTED_SCOOL_10KB, 
            None, 
            workers=4
        )
        target_scool = C.OUT_IMPUTED_SCOOL_10KB

    # ================= Stage 2: Loop Calling =================
    print("\n--- Phase 2: Loop Calling ---")
    
    # Load model config for input dimensions
    with open(config_path, 'r') as f:
        model_config = json.load(f)
    num_features = model_config['in_channels']

    # Build feature transform (Consistent with Training)
    predict_transform = build_feature_transform(
        ablation_mode=C.ABLATION_MODE,
        seq_cache_dir=C.SEQ_CACHE_DIR,
        chroms=C.CHROMOSOMES,
        kmer_path=C.KMER_FEATURE_PATH,
        motif_path=C.MOTIF_FEATURE_PATH,
        resolution=C.RESOLUTION,
        seq_dim=C.SEQ_DIM
    )

    print(f"Loading prediction dataset from: {target_scool}")
    # Use stChromatinGraphDataset for memory efficiency
    pred_dataset = StChromatinGraphDataset(
        root=None,
        scool_path=target_scool,
        chroms=C.CHROMOSOMES,
        resolution=C.RESOLUTION,
        bedpe_dict={},
        pre_transform=predict_transform
    )
    
    # Optional: Check feature dimension
    try:
        sample = pred_dataset.get(0)
        if sample.x.shape[1] != num_features:
            print(f"WARNING: Feature dimension mismatch! Data: {sample.x.shape[1]}, Model: {num_features}")
    except Exception as e:
        print(f"Dataset check skipped (first graph might be empty): {e}")

    print("Initializing DeepLoopCaller (VGNAE)...")
    gnn_caller = DeepLoopCaller(
        run_id=C.MODEL_ID,
        chroms=C.CHROMOSOMES,
        model_path=loop_model_path,
        in_channels=num_features,
        encoder_type='VGNAE'
    )
    
    gnn_caller.predict(
        dataset=pred_dataset,
        output_dir=final_output_dir,
        threshold=C.PREDICTION_THRESHOLD,
        resolution=C.RESOLUTION
    )
    print(f"Raw predictions saved to: {final_output_dir}")

    # ================= Stage 3: Post-processing =================
    if C.GENOME_REGION_FILTER and os.path.exists(C.GENOME_REGION_FILTER):
        print("\n--- Phase 3: Post-processing (Filtering) ---")
        processor = PostProcessor()
        processor.read_filter_file(C.GENOME_REGION_FILTER)
        
        filtered_dir = final_output_dir + '_filtered'
        os.makedirs(filtered_dir, exist_ok=True)
        
        processor.remove_invalid_loops_in_dir(
            in_dir=final_output_dir,
            out_dir=filtered_dir,
            filter_path=C.GENOME_REGION_FILTER,
            # Probability thresholding belongs to gnn_caller.predict().
            proba_threshold=None
        )
        print(f"Filtered results saved to: {filtered_dir}")
    
    print("\n=== Pipeline Completed ===")

if __name__ == '__main__':
    main()

