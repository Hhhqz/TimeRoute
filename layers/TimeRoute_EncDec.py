import torch
import numpy as np
from math import sqrt
import torch.nn as nn
from einops import repeat
import torch.nn.functional as F
from layers.Attn_Bias import ChannelAttentionBias
from layers.Attn_Projection import QueryKeyProjection, RotaryProjection
from utils.masking import MultivariateMaskCross
from layers.Proposed_Modules import AdaptiveMultiScaleMemory, AdaptiveHeadGating


class DataEmbedding_MultiScale(nn.Module):
    def __init__(self, window_size, stride_channel, patch_len, stride_time, patch_num, d_model, dropout=0.1):
        super(DataEmbedding_MultiScale, self).__init__()
        self.window_size = window_size
        self.stride_channel = stride_channel
        self.patch_len = patch_len
        self.stride_time = stride_time
        self.patch_num = patch_num
        self.d_model = d_model
        self.value_embedding = nn.Linear(patch_len, d_model)
        self.group_channel = nn.Parameter(torch.randn(1, 1, patch_num, d_model))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = x.unfold(dimension=-1, size=self.window_size, step=self.stride_channel)
        x = x.permute(0, 2, 3, 1)
        B, K, _, _ = x.shape
        x = x.flatten(0, 1)

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride_time)
        x = self.value_embedding(x)

        group_channel = self.group_channel.repeat(B * K, 1, 1, 1)
        x = torch.cat([x, group_channel], dim=1)

        x = x.flatten(1, 2)
        return self.dropout(x)


class ChannelBlock(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(ChannelBlock, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, n_vars, n_tokens, group_num, attn_mask=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, n_vars, n_tokens, group_num, attn_mask=attn_mask)
            attns.append(attn)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns


class ChannelLayer(nn.Module):
    def __init__(self, attention, cross_attention, d_model, d_ff=None, dropout=0.1, activation="relu",
                 patch_num=None, use_tq=False, cycle_candidates=None, stride=1,
                 use_ci_gate=True, routing_mode='dense'):
        super(ChannelLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attention = cross_attention
        self.norm2 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.activation = F.relu if activation == "relu" else F.gelu
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.routing_mode = routing_mode

        self.use_ci_gate = use_ci_gate
        if self.use_ci_gate:
            self.ci_gate = nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 1),
                nn.Sigmoid()
            )

        self.use_tq = use_tq
        if self.use_tq and patch_num is not None:
            candidates = cycle_candidates if cycle_candidates is not None else [24, 168]
            print(f" [Info] Initializing Multi-Scale Memory with cycles: {candidates}")
            self.global_memory = AdaptiveMultiScaleMemory(
                d_model,
                patch_num=patch_num,
                cycle_candidates=candidates,
                stride=stride
            )

    def forward(self, x, n_vars, n_tokens, group_num, attn_mask=None):
        attns = []

        new_x, attn = self.attention(
            x, x, x,
            n_vars=n_vars, group_num=n_vars, n_tokens=n_tokens,
            attn_mask=attn_mask, state='self-attention',
        )
        attns.append(attn)
        x = self.norm1(x + self.dropout(new_x))

        x_data = x[:, :(n_vars - 1) * n_tokens, :]
        x_context = x[:, (n_vars - 1) * n_tokens:, :]

        if self.use_tq:
            x_context = self.global_memory(x_context)

        x_ci_bypass = x_context

        x_context_view = x_context.contiguous().view(-1, group_num, n_tokens, x_context.shape[-1])


        if getattr(self, 'routing_mode', 'dense') == 'macro':

            x_context_global = x_context_view.mean(dim=1, keepdim=True)
            x_context_combined = torch.cat([
                x_context_view,
                x_context_global.expand(-1, group_num, -1, -1)
            ], dim=2)
            x_context_expanded = x_context_combined.flatten(0, 1)
            pseudo_group_num = 2
        else:

            x_context_flat = x_context_view.flatten(1, 2)  # [Batch_real, group_num*n_tokens, D]
            x_context_expanded = x_context_flat.repeat_interleave(group_num, dim=0)  # [Batch*K, group_num*n_tokens, D]
            pseudo_group_num = group_num

        new_x_data, attn_x_data = self.cross_attention(
            x_data, x_context_expanded, x_context_expanded,
            n_vars=n_vars - 1,
            group_num=pseudo_group_num,
            n_tokens=n_tokens,
            attn_mask=attn_mask,
            state='cross-attention',
        )
        attns.append(attn_x_data)
        x_data = x_data + self.dropout(new_x_data)

        if self.use_ci_gate:
            alpha = self.ci_gate(x_context)
            x_context_mixed = (1.0 - alpha) * x_ci_bypass + alpha * x_context
        else:
            x_context_mixed = x_context

        x = torch.cat([x_data, x_context_mixed], dim=1)
        x = self.norm2(x)

        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm3(x + y), attns


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super(AttentionLayer, self).__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.n_heads = n_heads
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.inner_attention = attention
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

    def forward(self, queries, keys, values, attn_mask=None, n_vars=None, group_num=None, n_tokens=None, state=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries, keys, values, attn_mask,
            n_vars=n_vars, group_num=group_num, n_tokens=n_tokens, state=state
        )

        out = out.view(B, L, -1)
        return self.out_projection(out), attn


class ChannelAttention(nn.Module):
    def __init__(self, mask_flag=True, scale=None, attention_dropout=0.1, output_attention=False, d_model=512,
                 num_heads=8, scope=None, max_len=100, covariate=False, flash_attention=False):
        super(ChannelAttention, self).__init__()
        self.mask_flag = mask_flag
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)
        self.output_attention = output_attention
        self.covariate = covariate
        self.flash_attention = flash_attention
        self.qk_proj = QueryKeyProjection(dim=d_model, num_heads=num_heads, proj_layer=RotaryProjection,
                                          kwargs=dict(max_len=max_len), partial_factor=(0.0, 0.5))
        self.channel_attn_bias = ChannelAttentionBias(dim=d_model, num_heads=num_heads)
        self.scope = scope

    def forward(self, queries, keys, values, attn_mask, n_vars, group_num, n_tokens, state=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape

        queries = queries.permute(0, 2, 1, 3)
        keys = keys.permute(0, 2, 1, 3)

        if state == 'self-attention':
            q_seq_id = torch.arange(n_tokens * n_vars)
            q_seq_id = repeat(q_seq_id, 'n -> b h n', b=B, h=H)
            kv_seq_id = torch.arange(n_tokens * group_num)
            kv_seq_id = repeat(kv_seq_id, 'n -> b h n', b=B, h=H)
            queries, keys = self.qk_proj(queries, keys, query_id=q_seq_id, kv_id=kv_seq_id)

        scale = self.scale or 1. / sqrt(E)
        scores = torch.einsum("bhle,bhse->bhls", queries, keys)

        attn_mask = MultivariateMaskCross(n_vars, group_num, n_tokens, scope=self.scope, device=queries.device)
        scores.masked_fill_(attn_mask.mask, -np.inf)
        if self.scope < 0:
            attn_bias = self.channel_attn_bias(B=B, n_vars=n_vars, group_num=group_num, n_tokens=n_tokens,
                                               device=queries.device)
            scores += attn_bias

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class Decoder_TimeRoute(nn.Module):
    def __init__(self, d_model, patch_len, patch_num, stride_channel, OS_pred_lenth, has_os_head, dropout=0.1,
                 use_adaptive_head=False):
        super(Decoder_TimeRoute, self).__init__()
        self.patch_num = patch_num
        self.stride_channel = stride_channel
        self.ARG_Head = nn.Linear(d_model, patch_len)
        self.has_os_head = has_os_head
        self.dropout = nn.Dropout(dropout)
        self.use_adaptive_head = use_adaptive_head

        if has_os_head:
            self.OSG_Head = nn.Linear(patch_num * d_model, OS_pred_lenth)

            if self.use_adaptive_head:
                print(f" [Info] Adaptive Dual-Head Decoder Initialized! (Dim: {d_model})")
                self.Pool_Head = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, OS_pred_lenth)
                )
                self.Head_Gate = AdaptiveHeadGating(input_dim=d_model, hidden_dim=64)

    def forward(self, x, group_num, enc_in, activate_os_head=False):
        x = x[:, :-self.patch_num, :]

        b = x.size(0) // group_num
        wp, d = x.size(1), x.size(2)
        x = x.view(b, group_num, wp, d)

        base_indices = torch.arange(0, group_num * self.stride_channel * self.patch_num,
                                    self.stride_channel * self.patch_num, device=x.device)
        offset_indices = torch.arange(wp, device=x.device)
        scatter_idx = (base_indices.view(1, -1, 1) + offset_indices.view(1, 1, -1)).expand(b, -1, -1)
        flat_idx = scatter_idx.reshape(b, -1)
        flat_x = x.reshape(b, -1, d)
        recon = torch.zeros(b, enc_in * self.patch_num, d, device=x.device)
        count = torch.zeros(b, enc_in * self.patch_num, d, device=x.device)
        recon.scatter_add_(1, flat_idx.unsqueeze(-1).expand(-1, -1, d), flat_x)
        count.scatter_add_(1, flat_idx.unsqueeze(-1).expand(-1, -1, d), torch.ones_like(flat_x))
        x = recon / count.clamp(min=1e-8)

        x = x.view(b, enc_in, self.patch_num, d)

        x_AR = self.ARG_Head(x)
        x_AR = x_AR.view(b, enc_in, -1)

        x_OS = None
        if self.has_os_head and activate_os_head:
            if self.use_adaptive_head:
                x_flat = x.flatten(-2, -1)
                pred_global = self.OSG_Head(x_flat)
                x_pool = torch.mean(x, dim=2)
                pred_pool = self.Pool_Head(x_pool)

                weights = self.Head_Gate(x_pool)

                x_OS = weights[:, :, 0:1] * pred_global + weights[:, :, 1:2] * pred_pool
                x_OS = self.dropout(x_OS.permute(0, 2, 1))
            else:
                x_OS = self.OSG_Head(x.flatten(-2, -1))
                x_OS = self.dropout(x_OS.permute(0, 2, 1))

        return self.dropout(x_AR), x_OS