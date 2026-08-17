# loopcalling.py (消融实验版)
#loop_calling->loopcalling
import os
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch_geometric.nn import VGAE
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import RandomSampler
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision
from sklearn.manifold import TSNE  # 添加TSNE可视化
from train_utils import EarlyStopper, save_model, load_model
# 从我们自己的模块库导入
#VariationalGraphNormalizedEncoder->VGloopEncoder
#VariationalGraphSageEncoder->VGloopSageEncoder
#DenseDecoder->VGloopDecoder
from model import VGloopEncoder, VGloopSageEncoder, VGloopDecoder
#easy_to_device->move_data_to_device
#ShortDistanceNegSampler->HybridNegativeSampler
from embed import move_data_to_device, HybridNegativeSampler
from post import remove_short_distance_loops, up_lower_tria_vote, deduplicate_bedpe_dir

#GnnLoopCaller->DeepLoopCaller
class DeepLoopCaller:
    def __init__(self, run_id, chroms, model_path, in_channels, train_dataset=None, val_dataset=None, log_dir=None,
                 ablation_settings=None,encoder_type='VGNAE'):
        """
        添加消融实验设置:
        ablation_settings = {
            'disable_kl_annealing': True/False,   # 实验1：关闭KL退火
            'full_dataset': True/False,            # 实验2：使用完整数据集
            'full_range_neg_sampling': True/False, # 实验3：放宽负采样范围
            'monitor_output': True/False           # 监控中间输出
        }
        """
        self.run_id = run_id
        self.chroms = chroms
        self.model_path = model_path
        self.in_channels = in_channels
        self.log_dir = log_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ablation_settings = ablation_settings or {}

        print(f"Initializing DeepLoopCaller with ablation settings: {self.ablation_settings}")

        # Hyper-parameters
        self.bs = 1
        self.epochs = 50
        self.out_channels = 64
        self.learning_rate = 1e-4
        self.weight_decay = 1e-3

        if encoder_type == 'VGNAE':
            encoder = VGloopEncoder(self.in_channels, self.out_channels)
        elif encoder_type == 'VGSAGE':
            encoder = VGloopSageEncoder(self.in_channels, self.out_channels)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        decoder = VGloopDecoder(self.out_channels)
        self.model = VGAE(encoder, decoder=decoder).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate,
                                          weight_decay=self.weight_decay)

        # 负采样器Transform - 根据实验设置调整
        if self.ablation_settings.get('full_range_neg_sampling'):
            print("Using GlobalRandomNegSampler for ablation experiment")
            self.neg_sampler = GlobalRandomNegSampler()  # 需要实现这个类
        else:
            self.neg_sampler = HybridNegativeSampler()

        self.train_dataset, self.val_dataset = train_dataset, val_dataset
        if self.train_dataset:
            # 实验2：使用完整数据集
            if self.ablation_settings.get('full_dataset'):
                self.train_loader = DataLoader(
                    self.train_dataset, self.bs, num_workers=0, shuffle=True
                )
                print(f"Using FULL dataset ({len(self.train_dataset)} samples per epoch)")
            else:
                self.train_loader = DataLoader(
                    self.train_dataset, self.bs, num_workers=0,
                    sampler=RandomSampler(self.train_dataset, replacement=True, num_samples=100))
                print(f"Using SAMPLED dataset (100 samples per epoch)")

                self.val_loader = DataLoader(self.val_dataset, self.bs, num_workers=0)

                # --- 消融实验1：关闭KL退火 ---

    def get_kl_coef(self, epoch):
        """根据实验设置调整KL系数"""
        if self.ablation_settings.get('disable_kl_annealing'):
            # 实验1：完全关闭KL正则化
            return 0.0

        # 原始KL退火逻辑
        kl_anneal_epochs = 10
        try:
            sample_data = self.train_dataset.get(0)
            target_kl_coef = 1.0 / sample_data.num_nodes if sample_data.num_nodes > 0 else 1e-4
        except IndexError:
            target_kl_coef = 1e-4

        if epoch < kl_anneal_epochs:
            return target_kl_coef * (epoch / kl_anneal_epochs)
        return target_kl_coef

    def randomly_select_labels(self, data, alpha=0.8):
        """从正样本中随机选择一部分用于训练"""
        if data.edge_label_index.numel() == 0:
            return data

        selected_num = int(data.edge_label_index.size(1) * alpha)
        if selected_num == 0:
            return data

        random_indices = torch.randperm(data.edge_label_index.size(1))[:selected_num]
        data.edge_label_index = data.edge_label_index[:, random_indices]
        return data

    def load_model(self):
        print(f"Loading loop caller model from {self.model_path}...")
        self.model, self.optimizer, _, _ = load_model(self.model, self.optimizer, self.model_path)
        self.model.eval()
        print("Loop caller model loaded.")

    def recon_loss(self, z, pos_edge_index, neg_edge_index):
        """重建损失函数"""
        EPS = 1e-15
        pos_loss = -torch.log(self.model.decoder(z, pos_edge_index, sigmoid=True) + EPS).mean()
        neg_loss = -torch.log(1 - self.model.decoder(z, neg_edge_index, sigmoid=True) + EPS).mean()
        return pos_loss + neg_loss

    # --- 添加中间输出监控 ---
    def monitor_batch_output(self, batch, z, preds=None):
        """监控和打印关键训练信息"""
        if not self.ablation_settings.get('monitor_output'):
            return

        # 打印正负样本比例
        pos_count = batch.edge_label_index.size(1) if hasattr(batch, 'edge_label_index') else 0
        neg_count = batch.neg_edge_index.size(1) if hasattr(batch, 'neg_edge_index') else 0

        print(f"\n[Monitor] Pos/Neg ratio: {pos_count}/{neg_count} = {pos_count / max(1, neg_count):.4f}")

        # 计算并打印平均预测值
        if preds is not None:
            print(f"[Monitor] Mean prediction: {preds.mean().item():.4f}")

        # 打印嵌入统计信息
        print(f"[Monitor] Embedding stats - mean: {z.mean().item():.4f}, std: {z.std().item():.4f}")

    def train_batch(self, data, kl_coef):
        """处理单个训练批次的核心逻辑"""
        self.model.train()
        self.optimizer.zero_grad()

        # 0. 移动到设备
        attrs_to_remove = ['chrom_name', 'cell_name', 'cell_type']
        data = move_data_to_device(data, self.device, attrs_to_remove)

        # 1. 编码
        z = self.model.encode(data.x, data.edge_index)

        # 2. 生成负样本
        data = self.neg_sampler(data)

        # 3. 随机选择一部分正样本
        data = self.randomly_select_labels(data)

        # 如果没有正样本，跳过
        if data.edge_label_index.numel() == 0:
            return 0.0

        # 4. 计算损失
        recon_loss = self.recon_loss(z, data.edge_label_index, data.neg_edge_index)
        kl_loss = kl_coef * self.model.kl_loss()
        total_loss = recon_loss + kl_loss

        # 5. 反向传播
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        # 监控中间输出
        self.monitor_batch_output(data, z)

        return total_loss.item()

    @torch.no_grad()
    def approx_evaluate_all(self, loader, model, device, recon_label, kl_coef=None):
        ap_metric = BinaryAveragePrecision()
        auroc_metric = BinaryAUROC()
        assert recon_label in ['contact', 'loop']
        attrs_to_remove = ['chrom_name', 'cell_name', 'cell_type', 'edge_weights']
        if recon_label == 'contact':
            attrs_to_remove.append('edge_label_index')
        model.eval()
        losses = []
        kl_losses = []
        roc_auc_list = []
        ap_list = []
        for batch in loader:
            batch = move_data_to_device(batch, device, attrs_to_remove)
            z = model.encode(batch.x, batch.edge_index)
            labels = batch.edge_index if recon_label == 'contact' else batch.edge_label_index
            pos_pred = model.decode(z, labels, sigmoid=True)

            neg_sampler = HybridNegativeSampler()
            batch = neg_sampler(batch)
            neg_pred = model.decode(z, batch.neg_edge_index, sigmoid=True)
            pos_y = z.new_ones(labels.size(1))
            neg_y = z.new_zeros(batch.neg_edge_index.size(1))
            y_label = torch.cat([pos_y, neg_y])
            y_pred = torch.cat([pos_pred, neg_pred])
            ap = ap_metric(y_pred, y_label.int())
            auroc = auroc_metric(y_pred, y_label.int())
            loss = self.recon_loss(z, labels, batch.neg_edge_index)
            if kl_coef is None:
                kl_coef = 1 / batch.num_nodes
            kl_loss = kl_coef * model.kl_loss()
            loss = loss + kl_loss
            losses.append(loss.detach().item())
            kl_losses.append(kl_loss.detach().item())
            roc_auc_list.append(auroc.detach().item())
            ap_list.append(ap.detach().item())
        mean_auroc = np.nanmean(np.asarray(roc_auc_list))
        mean_ap = np.nanmean(np.asarray(ap_list))
        # print(np.mean(np.asarray(kl_losses)))
        return mean_auroc, mean_ap, np.mean(np.asarray(losses))

    def train(self):
        writer = SummaryWriter(log_dir=self.log_dir) if self.log_dir else None
        early_stopper = EarlyStopper(patience=10, min_delta=0.0001)  # 增加耐心值
        print("Starting DeepLoopCaller training with ablation experiments...")

        # 存储嵌入用于可视化
        all_embeddings = []
        all_cell_types = []

        for epoch in range(1, self.epochs + 1):
            # 根据实验设置获取KL系数
            kl_coef = self.get_kl_coef(epoch)
            print(f"Epoch {epoch} using KL coef: {kl_coef:.6f}")

            epoch_loss_list = []
            pbar = tqdm(self.train_loader, leave=False, desc=f'Epoch {epoch}')
            for batch in pbar:
                loss = self.train_batch(batch, kl_coef)
                if loss > 0:
                    epoch_loss_list.append(loss)

                    # 收集嵌入用于可视化
                    if self.ablation_settings.get('monitor_output'):
                        with torch.no_grad():
                            z = self.model.encode(batch.x.to(self.device),
                                                  batch.edge_index.to(self.device))
                            all_embeddings.append(z.cpu().numpy())
                            all_cell_types.extend(batch.cell_type)

            mean_loss = np.mean(epoch_loss_list) if epoch_loss_list else 0.0
            # --- 【最终修正点】: 模仿 gsloop_loop_calling.py 的调用方式 ---
            kl_coef = self.get_kl_coef(epoch)
            #评估
            auc, ap, val_loss = self.approx_evaluate_all(
                self.val_loader,
                self.model,      # 传入 self.model
                self.device,     # 传入 self.device
                'loop',          # 传入 'loop'
                kl_coef=kl_coef  # 传入 kl_coef
            )
            print(f'Epoch: {epoch:03d}, Train Loss: {mean_loss:.4f}, Val Loss: {val_loss:.4f}, '
                  f'Val AUC: {auc:.4f}, Val AP: {ap:.4f}')

            if writer:
                writer.add_scalar("Loss/train_loopcaller", mean_loss, epoch)
                writer.add_scalar("Loss/val_loopcaller", val_loss, epoch)
                writer.add_scalar("AUC/val_loopcaller", auc, epoch)
                writer.add_scalar("AP/val_loopcaller", ap, epoch)

            if early_stopper.early_stop(val_loss):
                print("Early stopping triggered.")
                break

        print(f"Training finished. Saving model to {self.model_path}")
        save_model(epoch, self.model, self.optimizer, val_loss, self.model_path)

        # 可视化潜在空间
        if self.ablation_settings.get('monitor_output') and all_embeddings:
            self.visualize_latent_space(all_embeddings, all_cell_types)

        if writer:
            writer.close()

    def visualize_latent_space(self, embeddings_list, cell_types):
        """可视化潜在空间"""
        print("Visualizing latent space with t-SNE...")

        # 合并所有嵌入
        all_embs = np.concatenate(embeddings_list, axis=0)

        # 使用t-SNE降维
        tsne = TSNE(n_components=2, perplexity=30, n_iter=1000)
        embeddings_2d = tsne.fit_transform(all_embs)

        # 绘制散点图
        plt.figure(figsize=(10, 8))
        unique_types = list(set(cell_types))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_types)))

        for i, cell_type in enumerate(unique_types):
            indices = [idx for idx, ct in enumerate(cell_types) if ct == cell_type]
            plt.scatter(embeddings_2d[indices, 0], embeddings_2d[indices, 1],
                        color=colors[i], label=cell_type, alpha=0.6)

        plt.title('t-SNE Visualization of Cell Embeddings')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.legend()

        # 保存图像
        os.makedirs('visualizations', exist_ok=True)
        save_path = os.path.join('visualizations', f'{self.run_id}_latent_space.png')
        plt.savefig(save_path)
        print(f"Saved latent space visualization to {save_path}")
        plt.close()

    # --- 其余方法保持不变 ---
    def convert_batch_preds_to_df(self, preds, edges, chrom_name, resolution):
        proba_vector = preds.cpu().numpy()
        edges = edges.cpu().numpy()
        x1_vector = edges[0, :] * resolution
        x2_vector = x1_vector + resolution
        y1_vector = edges[1, :] * resolution
        y2_vector = y1_vector + resolution
        chroms = [chrom_name] * len(proba_vector)
        df = pd.DataFrame({'chrom1': chroms, 'x1': x1_vector, 'x2': x2_vector, 'chrom2': chroms,
                           'y1': y1_vector, 'y2': y2_vector, 'proba': proba_vector})
        return df.astype({'x1': int, 'x2': int, 'y1': int, 'y2': int})

    @torch.no_grad()
    def predict(
        self,
        dataset,
        output_dir,
        threshold,
        resolution=10000,
        min_dist=100_000,
        max_dist=1_000_000,
        clean_output=False,
    ):
        self.load_model()
        self.model.eval()
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        if clean_output:
            for old_prediction in output_path.glob("*.csv"):
                old_prediction.unlink()
        loader = DataLoader(dataset, batch_size=self.bs, shuffle=False, num_workers=0)
        attrs_to_remove = ['cell_name', 'chrom_name', 'cell_type', 'edge_label_index', 'neg_edge_index', 'x']

        print(f'Predicting loops with threshold >= {threshold}...')

        # 临时存储每个细胞的所有染色体的原始预测结果
        cell_raw_predictions = {}

        for batch in tqdm(loader, desc="Predicting on graphs"):
            if batch.num_nodes == 0 or batch.edge_index.numel() == 0:
                continue

            # 移动到设备时，只移动必要的数据
            batch.edge_index = batch.edge_index.to(self.device)
            if hasattr(batch, 'x'):
                batch.x = batch.x.to(self.device)

            z = self.model.encode(batch.x, batch.edge_index)
            preds = self.model.decode(z, batch.edge_index, sigmoid=True)

            # 将批次预测转换为DataFrame
            df = self.convert_batch_preds_to_df(preds, batch.edge_index, batch.chrom_name[0], resolution)

            cell_name = batch.cell_name[0]
            if cell_name not in cell_raw_predictions:
                cell_raw_predictions[cell_name] = []
            cell_raw_predictions[cell_name].append(df)

        print("\nPost-processing and writing prediction files...")
        # 对每个细胞的所有染色体预测进行合并和后处理
        for cell_name, df_list in tqdm(cell_raw_predictions.items(), desc="Processing cells"):
            # 1. 合并单个细胞的所有染色体预测
            cell_df = pd.concat(df_list, ignore_index=True)

            if cell_df.empty:
                continue

            # Match the prediction write-out order used by origan_dcon_skm.
            cell_df = remove_short_distance_loops(
                cell_df, min_dist=min_dist, max_dist=max_dist
            )

            # 3. 【关键】上下三角投票
            cell_df = up_lower_tria_vote(cell_df)

            # 4. 【关键】最后应用概率阈值
            cell_df = cell_df[cell_df['proba'] >= threshold]

            # 5. 排序和重置索引
            cell_df = cell_df.sort_values(by='proba', ascending=False).reset_index(drop=True)

            # 6. 写入文件
            if not cell_df.empty:
                safe_cell_name = cell_name.replace('/', '_')
                cell_csv_path = os.path.join(output_dir, f'{safe_cell_name}.csv')
                cell_df.to_csv(cell_csv_path, sep='\t', header=True, index=False)

        # 7. 【关键】对目录中所有文件进行最终的全局去重
        print("\nDeduplicating all prediction files in the directory...")
        deduplicate_bedpe_dir(output_dir)

        print('Prediction logic finished!')


# --- 实现全范围负采样器 ---
#FullRangeNegSampler->GlobalRandomNegSampler
class GlobalRandomNegSampler:
    """负采样器，允许全范围采样"""

    def __init__(self, max_dist=2000000):  # 2Mb
        self.max_dist = max_dist

    def __call__(self, data):
        # 实现全范围负采样逻辑
        # 这里简化实现，实际需要根据具体数据结构调整
        pos_edges = data.edge_label_index
        num_pos = pos_edges.size(1)
        num_nodes = data.num_nodes

        # 生成候选负样本
        neg_candidates = []
        for _ in range(num_pos * 5):  # 生成5倍正样本数量的候选
            i, j = torch.randint(0, num_nodes, (2,))
            if i != j:  # 避免自环
                neg_candidates.append((i, j))

        # 转换为张量
        neg_edge_index = torch.tensor(neg_candidates, dtype=torch.long).t()

        # 确保设备一致
        data.neg_edge_index = neg_edge_index.to(data.edge_label_index.device)
        return data
