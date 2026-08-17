# imput.py (最终串行健壮版)
#imputation.py->imput.py
import os
import torch
import numpy as np
import cooler
import pandas as pd
import h5py
import tempfile
from torch_geometric.nn import VGAE, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm

# 从我们自己的模块库导入模型
#VariationalGraphNormalizedEncoder->VGloopEncoder
#VariationalGraphSageEncoder->VGloopSageEncoder
from model import VGloopEncoder, VGloopSageEncoder
from schickit.file_format_conversion import convert_cool_to_scool
#Imputer->ChromatinImputer
class ChromatinImputer:
    def __init__(self, run_id, K, model_path, in_channels, train_dataset=None, val_dataset=None, encoder_type='VGNAE'):
        self.run_id = run_id
        self.k = K
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"Initializing ChromatinImputer with encoder: {encoder_type}")
        if encoder_type == 'VGNAE':
            encoder = VGloopEncoder(in_channels, 64)
        elif encoder_type == 'VGSAGE':  # 保留您原来的模型作为备选项
            encoder = VGloopSageEncoder(in_channels, 64)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
        self.model = VGAE(encoder).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        # 使用单进程加载器以保证稳定性
        # self.train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
        # self.val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

        # 使用单进程加载器以保证稳定性

        # if train_dataset and val_dataset:
        #     self.train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
        #     self.val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
        # else:
        #     self.train_loader = None
        #     self.val_loader = None
        if train_dataset and val_dataset:
            self.train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
            self.val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
        else:
            self.train_loader = None
            self.val_loader = None
    def load_model(self):
        # 确保 train_utils.py 中有 load_model 函数
        from train_utils import load_model
        print(f"Loading imputer model from {self.model_path}...")
        self.model, self.optimizer, _, _ = load_model(self.model, self.optimizer, self.model_path)
        self.model.eval()
        print("Imputer model loaded.")

    def train(self, epochs=20):
        # 确保 train_utils.py 中有我们需要的函数
        from train_utils import gnn_train_batch, gnn_approx_evaluate_all, EarlyStopper, save_model

        print(f"Training imputer VGNAE model, saving to {self.model_path}...")
        early_stopper = EarlyStopper(patience=3)  # 设置耐心值为3
        last_loss = 0

        for epoch in range(1, epochs + 1):
            # --- 训练阶段 ---
            self.model.train()
            epoch_train_losses = []
            # 'contact' 表示训练目标是重构接触矩阵
            for data in tqdm(self.train_loader, desc=f"Epoch {epoch} Train", leave=False):
                loss = gnn_train_batch(data, self.model, self.optimizer, self.device, 'contact')
                epoch_train_losses.append(loss)

            avg_train_loss = np.mean(epoch_train_losses)
            last_loss = avg_train_loss

            # --- 评估阶段 (每个epoch都执行) ---
            # 'contact' 表示评估目标也是重构接触矩阵
            auc, ap, avg_val_loss = gnn_approx_evaluate_all(self.val_loader, self.model, self.device, 'contact')

            # --- 打印完整的日志 ---
            print(
                f"Epoch: {epoch:02d}, Train Loss: {avg_train_loss:.4f}, "
                f"Val Loss: {avg_val_loss:.4f}, Val AUC: {auc:.4f}, Val AP: {ap:.4f}"
            )

            # --- 早停判断 ---
            if early_stopper.early_stop(avg_val_loss):
                break

        print("Saving final model...")
        save_model(epoch, self.model, self.optimizer, last_loss, self.model_path)
        print("Imputer training finished.")

    @torch.no_grad()
    def _calculate_cell_embeddings(self, dataset):
        self.model.eval()
        loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
        cell_embed_dict = {}
        for data in tqdm(loader, desc="Encoding graphs for imputation"):
            data = data.to(self.device)
            mu, _ = self.model.encoder(data.x, data.edge_index)
            graph_embeds = global_mean_pool(mu, data.batch)
            for i, cell_name in enumerate(data.cell_name):
                if cell_name not in cell_embed_dict:
                    cell_embed_dict[cell_name] = []
                cell_embed_dict[cell_name].append(graph_embeds[i].cpu().numpy())

        final_embeds = {name: np.mean(embeds, axis=0) for name, embeds in cell_embed_dict.items()}
        return final_embeds

    def impute_dataset(self, dataset_to_impute, finer_scool_path, imputed_finer_path, imputed_coarse_path, workers):
        print(f"Starting imputation for {len(dataset_to_impute)} graphs with K={self.k}...")

        cell_embeddings = self._calculate_cell_embeddings(dataset_to_impute)
        cell_names = list(cell_embeddings.keys())
        embedding_matrix = np.array([cell_embeddings[name] for name in cell_names])

        print("Finding nearest neighbors...")
        knn = NearestNeighbors(n_neighbors=self.k).fit(embedding_matrix)
        _, indices = knn.kneighbors(embedding_matrix)

        finer_cooler_ref = cooler.Cooler(finer_scool_path + "::/")
        bins_df = finer_cooler_ref.bins()[:]

        with tempfile.TemporaryDirectory() as temp_dir:
            print("Imputing cells and saving temporary .cool files (in serial mode)...")

            for i in tqdm(range(len(cell_names)), desc="Imputing cells"):
                cell_name = cell_names[i]
                neighbor_names = [cell_names[j] for j in indices[i]]

                all_pixels = []
                for name in neighbor_names:
                    try:
                        uri = f"{finer_scool_path}::/cells/{name}"
                        c = cooler.Cooler(uri)
                        all_pixels.append(c.pixels()[:])
                    except Exception as e:
                        print(f"Warning: Could not read cell {name}. Error: {e}")

                if not all_pixels: continue

                combined_pixels = pd.concat(all_pixels)
                imputed_pixels_df = combined_pixels.groupby(['bin1_id', 'bin2_id'])['count'].mean().reset_index()

                # --- 上三角化修复 ---
                lower_mask = imputed_pixels_df['bin1_id'] > imputed_pixels_df['bin2_id']
                if lower_mask.any():
                    imputed_pixels_df.loc[lower_mask, ['bin1_id', 'bin2_id']] = \
                        imputed_pixels_df.loc[lower_mask, ['bin2_id', 'bin1_id']].values
                    imputed_pixels_df = imputed_pixels_df.groupby(['bin1_id', 'bin2_id'])['count'].mean().reset_index()

                out_path = os.path.join(temp_dir, f"{cell_name}.cool")
                cooler.create_cooler(out_path, bins=bins_df, pixels=imputed_pixels_df, dtypes={'count': float})

            cool_files = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.endswith('.cool')]
            if not cool_files:
                raise RuntimeError("Imputation failed: No temporary .cool files were generated.")

            print(f"Aggregating {len(cool_files)} .cool files into a new .scool file at {imputed_finer_path}...")

            def parse_cell_id_from_filename(filepath):
                return os.path.basename(filepath).replace('.cool', '')

            # 调用schickit中的函数，它会正确地创建scool文件
            convert_cool_to_scool(temp_dir, imputed_finer_path, parse_cell_id_from_filename)
            # 我们不再需要 cooler.merge_coolers
            # cooler.merge_coolers(imputed_finer_path, cool_files, mergebuf=20000000)
            print(f"Imputation for {imputed_finer_path} finished successfully.")

        if imputed_coarse_path:
            print(f"Coarsening is not implemented. Skipping creation of {imputed_coarse_path}")