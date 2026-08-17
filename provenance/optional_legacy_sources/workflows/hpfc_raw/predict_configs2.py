# predict_configs2.py

import os

# ================= 1. 模型配置 =================
# 模型文件名标识 (不带 .pt 后缀)
MODEL_ID = 'Human_k3_run0_GNNFINE'
# MODEL_ID = 'mES_k50_run0_GNNFINE' 
# 训练时使用的 K 值
K = 3
#K = 50
# 【关键】请确认该模型训练时使用的特征模式
# 选项: 'seq_only', 'seq_pos', 'pos_only', 'kmer_motif', 'seq_kmer_motif', 'seq_kmer_motif_pos'
# 如果你不确定，请检查训练日志或文件名。假设这里是 seq_kmer_motif
ABLATION_MODE = 'seq_kmer_motif'

# 模型文件夹路径
MODEL_DIR = '/home/liyiting/VGloop_CNN_Dcon/models/seq_kmer_motif'

# ================= 2. 预测目标: 人类 (HPFC) =================
#TASK_TAG = 'Human_Lee_PFC'
TASK_TAG = 'Mouse_Nan_mES'
# 小鼠原始数据路径
SCOOL_100KB = '/home/liyiting/scGSloop/scGSLoop_assets/data/mES/nagano_100kb_filtered.scool'
SCOOL_10KB = '/home/liyiting/scGSloop/scGSLoop_assets/data/mES/nagano_10kb_filtered.scool'

# 小鼠特征路径
SEQ_CACHE_DIR = '/home/liyiting/VGloop_CNN_Dconmix/data/mES/seq_embedding_cache'
KMER_FEATURE_PATH = '/home/liyiting/scGSloop/scGSLoop_assets/data/graph_features/mouse/mm10.10kb.kmer.csv'
MOTIF_FEATURE_PATH = '/home/liyiting/scGSloop/scGSLoop_assets/data/graph_features/mouse/CTCF_mm10.10kb.input.csv'

# 【用户指定】染色体范围 (chr1 - chr19)
# 注意：人类通常有22条常染色体小鼠只预测前19条
# 人类染色体列表 (hg19)
CHROMOSOMES = ['chr' + str(i) for i in range(1, 20)]
# 染色体范围 (全集)
#CHROMOSOMES = ['chr' + str(i) for i in range(1, 23)]

# ================= 3. 输出与中间文件路径 (已按要求修改) =================

# 最终预测结果存放目录
#OUT_DIR = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/hpfc_output'
#OUT_DIR = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/HPFC_output'
OUT_DIR = '/home/liyiting/VGloop_CNN_Dcon/preds/mES_unim_output_0.5'
# 插补中间文件存放目录 (ROOT)
#INTERMEDIATE_ROOT = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/hpfc'
#INTERMEDIATE_ROOT = '/public/home/hpc254793002/VGNAE_CNN_MES/preds/HPFC'
INTERMEDIATE_ROOT = '/home/liyiting/VGloop_CNN_Dcon/preds/mES_unim_0.5'
# 具体的插补文件路径
OUT_IMPUTED_SCOOL_100KB = f'{INTERMEDIATE_ROOT}/refined_scools/{MODEL_ID}_{TASK_TAG}_coarse.scool'
OUT_IMPUTED_SCOOL_10KB  = f'{INTERMEDIATE_ROOT}/refined_scools/{MODEL_ID}_{TASK_TAG}_finer.scool'
IMPUTATION_DATASET_DIR  = f'{INTERMEDIATE_ROOT}/imputation_dataset_temp'

# 是否执行插补
#IMPUTE = True
IMPUTE = False
# 后处理过滤 (小鼠mm10)
GENOME_REGION_FILTER = '/home/liyiting/scGSloop/scGSLoop_assets/region_filter/mm10_filter_regions.txt'

# ================= 4. 其他参数 =================
PREDICTION_THRESHOLD = 0.5
RESOLUTION = 10000
# Keep the prediction writer and final region filter on the same distance range.
# 100 kb-1 Mb is the original scGSLoop caller's range and the primary fair benchmark.
POST_MIN_DIST = 100_000
POST_MAX_DIST = 1_000_000
DEVICE = 'cuda' # 自动检测在 main 中处理，这里只做默认
LOADER_WORKER = 0
SEQ_DIM = 128
