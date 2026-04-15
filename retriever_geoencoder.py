"""
Retriever_s with GeoEncoder - 集成训练好的 geo encoder

主要改动:
1. 加载 train_spatial_gte 训练的 best_model.pt
2. 提取 GeoEncoder (visual) 部分
3. 用 GeoEncoder 处理 (head_spatial_vec, tail_spatial_vec) -> 256维特征
4. 拼接到 h_r 后面
"""

import os

import numpy as np
import torch
import torch.nn as nn

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
from torch_geometric.nn import MessagePassing


class PEConv(MessagePassing):
    def __init__(self):
        super().__init__(aggr="mean")

    def forward(self, edge_index, x):
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return x_j


class DDE(nn.Module):
    def __init__(self, num_rounds, num_reverse_rounds):
        super().__init__()
        self.layers = nn.ModuleList([PEConv() for _ in range(num_rounds)])
        self.reverse_layers = nn.ModuleList(
            [PEConv() for _ in range(num_reverse_rounds)]
        )

    def forward(self, topic_entity_one_hot, edge_index, reverse_edge_index):
        result_list = []
        h_pe = topic_entity_one_hot
        for layer in self.layers:
            h_pe = layer(edge_index, h_pe)
            result_list.append(h_pe)
        h_pe_rev = topic_entity_one_hot
        for layer in self.reverse_layers:
            h_pe_rev = layer(reverse_edge_index, h_pe_rev)
            result_list.append(h_pe_rev)
        return result_list


class Retriever_s(nn.Module):
    def __init__(
        self,
        emb_size,
        topic_pe,
        DDE_kwargs,
        geo_encoder_path=None,
        spatial_matrix_path=None,
    ):
        super().__init__()

        # 1. 加载空间向量矩阵 (用于 GeoEncoder 输入)
        if spatial_matrix_path:
            numpy_matrix = np.load(spatial_matrix_path)
            tensor_matrix = torch.from_numpy(numpy_matrix)
            self.spatial_emb_layer = torch.nn.Embedding.from_pretrained(
                tensor_matrix, padding_idx=0, freeze=True
            )
        else:
            self.spatial_emb_layer = None

        # 2. 加载 GeoEncoder (从 train_spatial_gte 的 best_model.pt)
        self.geo_encoder = None
        if geo_encoder_path and os.path.exists(geo_encoder_path):
            self.geo_encoder = self._load_geo_encoder(geo_encoder_path, device="cpu")
            print(f"Loaded GeoEncoder from {geo_encoder_path}")

        self.non_text_entity_emb = nn.Embedding(1, emb_size)
        self.topic_pe = topic_pe
        # self.dde = DDE(**DDE_kwargs)

        # 4. 计算 pred_in_size (without DDE, with geo_features 256)
        pred_in_size = 4 * emb_size
        if topic_pe:
            pred_in_size += 2 * 2
        pred_in_size += 256  # geo_features 拼接到 relation

        self.pred = nn.Sequential(
            nn.Linear(pred_in_size, emb_size), nn.ReLU(), nn.Linear(emb_size, 1)
        )

        # 5. spa_pred: 注释掉
        # spa_pred_in_size = (
        #     emb_size + emb_size + 256 + emb_size + 1
        # )  # q + h_e[h] + geo(替代r,256) + h_e[t] + score_text_from_stage1
        # if topic_pe:
        #     spa_pred_in_size += 2 * 2
        #
        # self.spa_pred = nn.Sequential(
        #     nn.Linear(spa_pred_in_size, emb_size),
        #     nn.ReLU(),
        #     nn.Linear(emb_size, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 1),
        # )

    def _load_geo_encoder(self, ckpt_path, device="cpu"):
        """从 best_model.pt 加载 GeoEncoder (只加载 visual 部分)"""
        import sys

        # 添加 clip/src 到 path
        clip_src = r"D:\Schoolbus\FZU\Git\clip\src"
        if clip_src not in sys.path:
            sys.path.insert(0, clip_src)

        # 直接导入 model_spatial_gte 模块
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "model_spatial_gte",
            os.path.join(clip_src, "open_clip", "model_spatial_gte.py"),
        )
        model_spatial_gte = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model_spatial_gte)
        SpatialCLIPWithGTE = model_spatial_gte.SpatialCLIPWithGTE

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"]

        # 创建模型（不需要 GTE 预训练）
        model = SpatialCLIPWithGTE(
            embed_dim=256,
            vec_dim=256,
            device=device,
            use_gte_pretrained=False,
        )

        # 只加载 visual (GeoEncoder) 部分的权重
        visual_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("visual."):
                # 去掉前缀 'visual.'
                new_key = k[len("visual.") :]
                visual_state_dict[new_key] = v

        model.visual.load_state_dict(visual_state_dict)

        geo_encoder = model.visual
        geo_encoder.to(device)
        geo_encoder.eval()

        return geo_encoder

    def forward(
        self,
        h_id_tensor,
        r_id_tensor,
        t_id_tensor,
        q_emb,
        entity_embs,
        num_non_text_entities,
        relation_embs,
        topic_entity_one_hot,
        spatial_index,
    ):
        device = entity_embs.device

        # 1. 从矩阵查 spatial vectors
        if self.spatial_emb_layer is not None and self.geo_encoder is not None:
            # 查 head 和 tail 的 spatial 向量
            spatial_vectors = self.spatial_emb_layer(
                spatial_index.to(device)
            )  # (num_entities, 64) 或 (num_entities, 256)
            head_spatial = spatial_vectors[h_id_tensor]  # (num_triples, 64/256)
            tail_spatial = spatial_vectors[t_id_tensor]  # (num_triples, 64/256)

            # GeoEncoder 处理得到 256 维特征
            with torch.no_grad():
                geo_features = self.geo_encoder(
                    head_spatial, tail_spatial
                )  # (num_triples, 256)
        else:
            # fallback: 全零
            num_triples = len(h_id_tensor)
            geo_features = torch.zeros(num_triples, 256, device=device)

        # 2. 构建 entity embeddings
        h_e = torch.cat(
            [
                entity_embs,
                self.non_text_entity_emb(torch.LongTensor([0]).to(device)).expand(
                    num_non_text_entities, -1
                ),
            ],
            dim=0,
        )
        h_e_list = [h_e]
        if self.topic_pe:
            h_e_list.append(topic_entity_one_hot)

        # 3. DDE (注释掉)
        # edge_index = torch.stack([h_id_tensor, t_id_tensor], dim=0)
        # reverse_edge_index = torch.stack([t_id_tensor, h_id_tensor], dim=0)
        # dde_list = self.dde(topic_entity_one_hot, edge_index, reverse_edge_index)
        # h_e_list.extend(dde_list)
        h_e = torch.cat(h_e_list, dim=1)

        # 4. 构建 triple (text分支 + geo_features拼接到relation)
        h_q = q_emb
        h_r = relation_embs[r_id_tensor]
        h_r_with_geo = torch.cat([h_r, geo_features], dim=1)  # relation + geo_features

        h_triple = torch.cat(
            [
                h_q.expand(len(h_r), -1),
                h_e[h_id_tensor],
                h_r_with_geo,
                h_e[t_id_tensor],
            ],
            dim=1,
        )

        score_text = self.pred(h_triple)  # (num_triples, 1)

        # 5. spa_pred 注释掉
        # h_spa_triple_with_score = torch.cat(
        #     [
        #         h_q.expand(len(h_r), -1),
        #         h_e[h_id_tensor],
        #         geo_features,  # 用geo_features替代原始relation
        #         h_e[t_id_tensor],
        #         score_text,  # 注入第一阶段的分数
        #     ],
        #     dim=1,
        # )
        #
        # res_score = self.spa_pred(h_spa_triple_with_score)  # (num_triples, 1)
        # final_score = score_text + res_score  # 最终得分 = 基准分 + 修正分

        return score_text
