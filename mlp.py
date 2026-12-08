import torch
from engine import Engine


import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np


class Dice(nn.Module):
    def __init__(self, input_dim, eps=1e-9):
        super(Dice, self).__init__()

        self.alpha = nn.Parameter(torch.zeros(input_dim))
        self.eps = eps

    def forward(self, x, mask=None):


        orig_shape = x.shape


        if x.dim() == 3:

            if mask is None:
                mask = torch.ones(orig_shape[:2], device=x.device)


            mask = mask.unsqueeze(-1).float()


            sum_x = (x * mask).sum(dim=(0, 1))
            count = mask.sum()
            mean = sum_x / (count + self.eps)


            var_x = (mask * (x - mean.view(1, 1, -1)) ** 2).sum(dim=(0, 1))
            var = var_x / (count + self.eps)


            x_normed = (x - mean.view(1, 1, -1)) / torch.sqrt(var.view(1, 1, -1) + self.eps)

        else:

            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            x_normed = (x - mean) / torch.sqrt(var + self.eps)

        p = torch.sigmoid(x_normed)


        output = p * x + (1 - p) * (self.alpha * x)

        return output
class LinearLayer(nn.Module):

    def __init__(self, input_dimension, num_classes, bias=True):
        super(LinearLayer, self).__init__()
        self.input_dimension = input_dimension
        self.num_classes = num_classes
        self.fc = nn.Linear(input_dimension, num_classes, bias=bias)

    def forward(self, x):
        return self.fc(x)


class MLPForLogFeats(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLPForLogFeats, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_dim)

        self.dice = Dice(hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):


        batch_size, seq_len, input_dim = x.size()
        x = x.view(-1, input_dim)  # (128*200, 2*numofhidden)

        x = self.fc1(x)  # (128*200, 2*numofhidden)
        x = self.dice(x)
        x = self.fc2(x)  # (128*200, output_dim)


        x = x.view(batch_size, seq_len, -1)  # (128, 200, output_dim)
        return x.squeeze(-1)


class InterestMoE(nn.Module):

    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()


        self.expert_detail = MLPForLogFeats(input_dim=50, hidden_dim=50, output_dim=50)


        self.expert_long = MLPForLogFeats(input_dim=50, hidden_dim=32, output_dim=8)

        # gate
        self.gate = nn.Linear(input_dim, 2)

    def forward(self, x):

        gate = torch.softmax(self.gate(x), dim=-1)   # [B,L,2]

        detail = self.expert_detail(x)               # [B,L,50]
        long   = self.expert_long(x)                 # [B,L,8]

        return detail, long, gate


class TimeMixerCompressor(nn.Module):
    def __init__(self, seq_len=15, input_dim=50, bottleneck_dim=8):
        super(TimeMixerCompressor, self).__init__()
        self.seq_len = seq_len


        self.temporal_mlp = nn.Sequential(
            nn.Linear(seq_len, seq_len // 2),
            nn.GELU(),
            nn.Linear(seq_len // 2, 1)
        )


    def forward(self, x):
        # x shape: [B, L, 32]


        x_t = x.transpose(1, 2)  # [B, 32, L]
        x_t = self.temporal_mlp(x_t)  # [B, 32, 1]
        x_t = x_t.transpose(1, 2)


        return x_t


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):

        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)  # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs


class SASRec(torch.nn.Module):
    def __init__(self, args):
        super(SASRec, self).__init__()

        self.session_num = args.session_num
        self.item_num = args.item_num
        self.cate_dim = args.cate_dim
        self.cate_num = args.cate_num
        self.dev = args.device
        self.b1 = args.b1
        self.s1 = nn.Parameter(torch.tensor(args.s1, dtype=torch.float32))
        self.s2 = nn.Parameter(torch.tensor(args.s2, dtype=torch.float32))
        self.s3 = nn.Parameter(torch.tensor(args.s3, dtype=torch.float32))
        self.s4 = nn.Parameter(torch.tensor(args.s4, dtype=torch.float32))

        self.item_emb = torch.nn.Embedding(self.item_num+1, args.hidden_units, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(args.maxlen+1, args.hidden_units, padding_idx=0)
        self.Ec = nn.Embedding(self.cate_num, self.cate_dim)


        self.category_query = nn.Embedding(self.cate_num, self.cate_dim)
        self.combined_proj = nn.Linear(args.hidden_units + self.cate_dim, self.cate_dim)
        self.ln = nn.LayerNorm(self.cate_dim)

        self.num_categories = self.cate_num
        self.K = args.num_proto
        self.category_proto = nn.Parameter(
            torch.randn(self.num_categories, self.K, self.cate_dim)
        )

        self.pred_token = nn.Parameter(torch.randn(1, 1, args.hidden_units))


        self.num_losses = 1 + len(args.nesting_list) + 2


        self.log_vars = nn.Parameter(torch.zeros(self.num_losses))


        self.prefix_proj = nn.Sequential(
            nn.Linear(self.cate_dim, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Linear(32, args.hidden_units)
        )

        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)


        self.attention_layernorms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
        self.mlp4logfeats = MLPForLogFeats(input_dim=args.hidden_units, hidden_dim=50, output_dim=50)
        self.mlp4logfeats1 = MLPForLogFeats(input_dim=50, hidden_dim=32, output_dim=8)

        self.item_proj_32 = nn.Linear(50, 32, bias=False)
        self.item_proj_16 = nn.Linear(50, 16, bias=False)
        self.item_proj_8  = nn.Linear(50, 8,  bias=False)
        self.time_mlp = TimeMixerCompressor(seq_len=args.maxlen, input_dim=50, bottleneck_dim=8)
        self.res_mlp = MLPForLogFeats(input_dim=66, hidden_dim=58, output_dim=50)

        for _ in range(args.num_blocks):
            self.attention_layernorms.append(torch.nn.LayerNorm(args.hidden_units, eps=1e-8))
            self.attention_layers.append(torch.nn.MultiheadAttention(args.hidden_units, args.num_heads, args.dropout_rate))
            self.forward_layernorms.append(torch.nn.LayerNorm(args.hidden_units, eps=1e-8))
            self.forward_layers.append(PointWiseFeedForward(args.hidden_units, args.dropout_rate))

    def get_category_embedding(self, cate_ids, seqs):

        proto = self.category_proto[cate_ids]
        base_query = self.category_query(cate_ids)

        dynamic_feat = self.combined_proj(torch.cat([seqs, base_query], dim=-1))
        query = self.ln(base_query + dynamic_feat)

        score = torch.sum(proto * query.unsqueeze(2), dim=-1)
        alpha = torch.softmax(score, dim=-1)
        cate_emb = torch.sum(alpha.unsqueeze(-1) * proto, dim=2)
        return cate_emb

    def log2feats(self, log_seqs, cate):


        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.dev))
        seqs *= self.item_emb.embedding_dim ** 0.5

        poss = np.tile(np.arange(1, log_seqs.shape[1] + 1), [log_seqs.shape[0], 1])
        poss *= (log_seqs != 0)
        seqs += self.pos_emb(torch.LongTensor(poss).to(self.dev))

        cate_ids = torch.LongTensor(cate).to(self.dev)
        cate_emb = self.get_category_embedding(cate_ids, seqs)


        valid_mask = (torch.LongTensor(log_seqs).to(self.dev) != 0).unsqueeze(-1).float() # [B, T, 1]
        T_len = log_seqs.shape[1]


        time_weights = torch.arange(1, T_len + 1, device=self.dev).unsqueeze(0).unsqueeze(-1).float()
        actual_weights = time_weights * valid_mask


        pooled_cate = (cate_emb * actual_weights).sum(dim=1) / (actual_weights.sum(dim=1) + 1e-8) # [B, cate_dim]


        prefix = self.prefix_proj(pooled_cate).unsqueeze(1)


        seqs = torch.cat([prefix, seqs], dim=1)

        seqs = self.emb_dropout(seqs)


        tl = seqs.shape[1]
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))


        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1) # [T+1, B, H]

            x = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](x, x, x, attn_mask=attention_mask)
            seqs = seqs + mha_outputs

            seqs = torch.transpose(seqs, 0, 1) # [B, T+1, H]
            seqs = seqs + self.forward_layers[i](self.forward_layernorms[i](seqs))


        cls_token = seqs[:, 0, :]
        seqs = seqs[:, 1:, :]
        log_feats = self.last_layernorm(seqs)

        return log_feats, cls_token

    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs, cate): # for training

        log_feats, pred_out = self.log2feats(log_seqs, cate)  # user_ids hasn't been used yet
        assert neg_seqs.any() < self.item_emb.num_embeddings, "Index out of range!"

        pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))
        mrl_feats = self.mlp4logfeats(log_feats)


        return pos_embs, neg_embs, mrl_feats, pred_out  # pos_pred, neg_pred


    def create_mrl_loss(self, pos_embs, neg_embs, mrl_feats, nesting_list, pos_seqs, pred_out, decay=1e-4):


        B, L, D = mrl_feats.shape


        mrl_feats1_for_bce = self.mlp4logfeats1(mrl_feats.detach())

        mrl_feats1 = mrl_feats1_for_bce.detach()
        time_feats = self.time_mlp(mrl_feats1)

        bce_criterion = torch.nn.BCEWithLogitsLoss()
        indices = np.where(pos_seqs != 0)


        pos_scores = (mrl_feats * pos_embs).sum(dim=-1)              # [B, L]
        neg_scores = (mrl_feats.unsqueeze(2) * neg_embs).sum(dim=-1) # [B, L, K]
        hard_neg_scores, _ = neg_scores.max(dim=-1)                  # [B, L]
        pos_labels = torch.ones_like(pos_scores)
        neg_labels = torch.zeros_like(hard_neg_scores)
        loss_50 = bce_criterion(pos_scores[indices], pos_labels[indices])
        loss_50 += bce_criterion(hard_neg_scores[indices], neg_labels[indices])


        bce_loss = torch.tensor(0.0, device=self.dev)
        for d in nesting_list:
            if d == 32:
                u_d = mrl_feats1_for_bce
                pos_d = self.item_proj_32(pos_embs)
                neg_d = self.item_proj_32(neg_embs)
            elif d == 16:
                u_d = mrl_feats1_for_bce
                pos_d = self.item_proj_16(pos_embs)
                neg_d = self.item_proj_16(neg_embs)
            elif d == 8:
                u_d = mrl_feats1_for_bce
                pos_d = self.item_proj_8(pos_embs)
                neg_d = self.item_proj_8(neg_embs)
            pos_scores_8 = (u_d * pos_d).sum(dim=-1)              # [B, L]
            neg_scores_8 = (u_d.unsqueeze(2) * neg_d).sum(dim=-1) # [B, L, K]
            hard_neg_scores_8, _ = neg_scores_8.max(dim=-1)
            neg_labels_8 = torch.zeros_like(hard_neg_scores_8)
            bce_loss += bce_criterion(pos_scores_8[indices], pos_labels[indices])
            bce_loss += bce_criterion(hard_neg_scores_8[indices], neg_labels_8[indices])


        time_feats_expand = time_feats.expand(-1, mrl_feats.size(1), -1)
        pos_d = self.item_proj_8(pos_embs)
        neg_d = self.item_proj_8(neg_embs)
        time_pos_scores = (time_feats_expand * pos_d).sum(dim=-1)              # [B, L]
        time_neg_scores = (time_feats_expand.unsqueeze(2) * neg_d).sum(dim=-1) # [B, L, K]
        time_hard_neg_scores, _ = time_neg_scores.max(dim=-1)
        neg_labels_time = torch.zeros_like(time_hard_neg_scores)
        time_mf_loss = bce_criterion(time_pos_scores[indices], pos_labels[indices])
        time_mf_loss += bce_criterion(time_hard_neg_scores[indices], neg_labels_time[indices])


        raw_w = torch.stack([self.s1, self.s2, self.s3])
        w = torch.softmax(raw_w, dim=0)
        mf_loss = 4.0 * (w[0] * loss_50 + w[1] * bce_loss + w[2] * time_mf_loss)

        emb_loss = torch.tensor(0.0).to(self.dev)

        return mf_loss + emb_loss, mf_loss, emb_loss, mrl_feats1, time_feats


    def predict(self, user_ids, log_seqs, item_indices, nesting_list, cate, history_feats): # for inference


        log_feats, pred_out = self.log2feats(log_seqs, cate)


        mrl_feats = self.mlp4logfeats(log_feats)
        mrl_feats1 = self.mlp4logfeats1(mrl_feats) # [B, L, 8]
        time_feats = self.time_mlp(mrl_feats1)     # [B, 1, 8]


        mrl_feats = mrl_feats[:, -1, :]   # [B, 50]
        mrl_feats1 = mrl_feats1[:, -1, :] # [B, 8]


        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev))


        raw_w = torch.stack([self.s1, self.s2, self.s3])
        w = torch.softmax(raw_w, dim=0)  # [4]

        item_d = self.item_proj_8(item_embs)  # [N, 8]
        time_feats = time_feats.squeeze(1)    # [B, 8]
        history_feats = history_feats.squeeze(1)  # [B, 8]


        logits  = torch.matmul(item_embs, mrl_feats.unsqueeze(-1)).squeeze(-1) * w[0]

        logits += torch.matmul(item_d, mrl_feats1.unsqueeze(-1)).squeeze(-1)   * w[1]

        logits += torch.matmul(item_d, time_feats.unsqueeze(-1)).squeeze(-1)   * w[2]


        return logits


class SASRecEngine(Engine):
    """Engine for training & evaluating GMF model"""
    def __init__(self, args, clients):
        self.model = SASRec(args)
        for name, param in self.model.named_parameters():
            try:
                torch.nn.init.xavier_normal_(param.data)
            except:
                pass
        self.model.pos_emb.weight.data[0, :] = 0
        self.model.item_emb.weight.data[0, :] = 0

        self.model.to(args.device)
        super(SASRecEngine, self).__init__(args, clients)
        print(self.model)
