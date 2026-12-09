import copy

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from transformers.models.bert.modeling_bert import BertLayer

WORKING_WIDTH = 768  # width every view is brought onto before it is compared with another


class BertLayerStack(nn.Module):
    """``num_layers`` freshly initialised BERT layers of the text encoder's width."""

    def __init__(self, config, num_layers):
        super().__init__()
        template = BertLayer(config)
        self.layer = nn.ModuleList([copy.deepcopy(template) for _ in range(num_layers)])

    def forward(self, hidden_states, attention_mask, return_all_layers=True):
        states_per_layer, attentions = [], []
        for bert_layer in self.layer:
            hidden_states, attention = bert_layer(hidden_states, attention_mask, output_attentions=True)
            attentions.append(attention)
            if return_all_layers:
                states_per_layer.append(hidden_states)
        if not return_all_layers:
            states_per_layer.append(hidden_states)
        return states_per_layer, attentions


class ScaledDotAttention(nn.Module):

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.query_adapter = nn.Linear(dim, dim)
        self.context_adapter = nn.Linear(dim, dim)
        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        if query.shape[-1] != WORKING_WIDTH:
            query = self.query_adapter(query)
        if key.shape[-1] != WORKING_WIDTH:
            key = self.context_adapter(key)
            value = self.context_adapter(value)
        query = self.query_proj(query)
        key = self.key_proj(key)
        value = self.value_proj(value)
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / torch.sqrt(torch.tensor(key.size(-1), dtype=torch.float32, device=key.device))
        weights = F.softmax(scores, dim=-1)
        attended = torch.matmul(weights, value)
        return self.dropout(attended)


class SelfAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = activation_by_name(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def with_position(tensor: Tensor, pos: Tensor):
        return tensor if pos is None else tensor + pos

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        q = k = self.with_position(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = self.norm1(src + self.dropout1(src2))
        src = self.norm2(src + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(src))))))
        return src


class CrossAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False, kdim=None, vdim=None):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, kdim=kdim, vdim=vdim, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = activation_by_name(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def with_position(tensor: Tensor, pos: Tensor):
        return tensor if pos is None else tensor + pos

    def forward(self, tgt, memory, memory_mask=None, memory_key_padding_mask=None,
                pos=None, query_pos=None):
        attended, _ = self.multihead_attn(
            query=self.with_position(tgt, query_pos),
            key=self.with_position(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        tgt = self.norm2(tgt + self.dropout2(attended))
        tgt = self.norm3(tgt + self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(tgt))))))
        return tgt


def activation_by_name(name):
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {name}.")
