# predict_configs.py

import os

# ================= 1. 模型配置 =================
# 模型文件名标识 (不带 .pt 后缀)
MODEL_ID = 'mES_k3_run0_GNNFINE' 
# MODEL_ID = 'mES_k50_run0_GNNFINE' 
# 训练时使用的 K 值
K = 3
#K = 50
# 【关键】请确认该模型训练时使用的特征模式
# 选项: 'seq_only', 'seq_pos', 'pos_only', 'kmer_motif', 'seq_kmer_motif', 'seq_kmer_motif_pos'
# 如果你不确定，请检查训练日志或文件名。假设这里是 seq_kmer_motif
ABLATION_MODE = 'seq_kmer_motif'

# 模型文件夹路径
MODEL_DIR = '/public/home/hpc254793002/VGloop_CNN_Dcon/models/models'

# ================= 2. 预测目标: 人类 (HPFC) =================
TASK_TAG = 'Human_Lee_PFC'

# 人类原始数据路径
SCOOL_100KB = '/public/home/hpc254793002/scGSLoop_assets/data/human_prefrontal_cortex/lee_100kb_filtered.scool'
SCOOL_10KB = '/public/home/hpc254793002/scGSLoop_assets/data/human_prefrontal_cortex/lee_10kb_filtered.scool'

# 人类特征路径
SEQ_CACHE_DIR = '/public/home/hpc254793002/VGNAE_CNN_MES/data/hpfc/seq_embedding_cache'
KMER_FEATURE_PATH = '/public/home/hpc254793002/scGSLoop_assets/data/graph_features/human/hg19.10kb.kmer.csv'
MOTIF_FEATURE_PATH = '/public/home/hpc254793002/scGSLoop_assets/data/graph_features/human/CTCF_hg19.10kb.input.csv'

# 【用户指定】染色体范围 (chr1 - chr19)
# 注意：人类通常有22条常染色体，但这里遵循你的要求只预测前19条
# 人类染色体列表 (hg19)
# CHROMOSOMES = ['chr' + str(i) for i in range(1, 20)]
# 染色体范围 (全集)
CHROMOSOMES = ['chr' + str(i) for i in range(1, 23)]

# ================= 3. 输出与中间文件路径 (已按要求修改) =================

# 最终预测结果存放目录
#OUT_DIR = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/hpfc_output'
#OUT_DIR = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/HPFC_output'
OUT_DIR = '/public/home/hpc254793002/VGloop_CNN_Dcon/preds/hpfc_origan_output'
# 插补中间文件存放目录 (ROOT)
#INTERMEDIATE_ROOT = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/hpfc'
#INTERMEDIATE_ROOT = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/HPFC'
INTERMEDIATE_ROOT = '/public/home/hpc254793002/VGloop_CNN_Dcon/preds/hpfc_origan'
# 具体的插补文件路径
OUT_IMPUTED_SCOOL_100KB = f'{INTERMEDIATE_ROOT}/refined_scools/{MODEL_ID}_{TASK_TAG}_coarse.scool'
OUT_IMPUTED_SCOOL_10KB  = f'{INTERMEDIATE_ROOT}/refined_scools/{MODEL_ID}_{TASK_TAG}_finer.scool'
IMPUTATION_DATASET_DIR  = f'{INTERMEDIATE_ROOT}/imputation_dataset_temp'

# 是否执行插补
#IMPUTE = True
IMPUTE = False
# 后处理过滤 (人类 hg19)
GENOME_REGION_FILTER = '/public/home/hpc254793002/scGSLoop_assets/region_filter/hg19_filter_regions.txt'

# ================= 4. 其他参数 =================
PREDICTION_THRESHOLD = 0.5
RESOLUTION = 10000
DEVICE = 'cuda' # 自动检测在 main 中处理，这里只做默认
LOADER_WORKER = 0
SEQ_DIM = 128