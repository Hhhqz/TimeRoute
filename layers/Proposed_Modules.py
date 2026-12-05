import torch
import torch.nn as nn
import torch.nn.functional as F



class InternalRevIN(nn.Module):
    def __init__(self, d_model, eps=1e-5, affine=True):
        super(InternalRevIN, self).__init__()
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, d_model))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, d_model))

    def normalize(self, x):
        # x: [Batch, N, D]
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        std = torch.sqrt(var + self.eps)
        x_norm = (x - mean) / std
        if self.affine:
            x_norm = x_norm * self.affine_weight + self.affine_bias
        return x_norm, mean, std

    def denormalize(self, x_norm, mean, std):
        if self.affine:
            x_norm = (x_norm - self.affine_bias) / (self.affine_weight + self.eps)
        x = x_norm * std + mean
        return x


class Sparsemax(nn.Module):
    def __init__(self, dim=None):
        super(Sparsemax, self).__init__()
        self.dim = -1 if dim is None else dim

    def forward(self, input):
        original_size = input.size()
        input = input.transpose(self.dim, -1)
        input = input.reshape(-1, input.size(-1))
        dim = 1
        number_of_logits = input.size(dim)
        input_sorted, _ = torch.sort(input, dim=dim, descending=True)
        input_cumsum = input_sorted.cumsum(dim)
        k_range = torch.arange(1, number_of_logits + 1, device=input.device).float()
        input_check = 1 + k_range * input_sorted > input_cumsum
        k_z = input_check.sum(dim, keepdim=True).float()
        k_z_safe = k_z.long() - 1
        tau_sum = input_cumsum.gather(dim, k_z_safe)
        tau_z = (tau_sum - 1) / k_z
        output = torch.max(torch.zeros_like(input), input - tau_z)
        temp_size = list(original_size)
        temp_size[self.dim], temp_size[-1] = temp_size[-1], temp_size[self.dim]
        output = output.reshape(temp_size)
        output = output.transpose(self.dim, -1)
        return output



class DynamicHypergraphRouter(nn.Module):
    def __init__(
        self,
        enc_in,
        d_model,
        num_hyperedges=16,
        k=10,
        use_freq_denoise=True,
        freq_keep_ratio=0.85,
        freq_denoise_strength=0.15,
        use_star_core=True,
        star_core_hidden_ratio=2.0,
        dense_star_mix=0.5,
    ):
        super(DynamicHypergraphRouter, self).__init__()
        self.enc_in = enc_in
        self.d_model = d_model

        self.use_freq_denoise = use_freq_denoise
        self.freq_keep_ratio = freq_keep_ratio
        self.freq_denoise_strength = freq_denoise_strength

        self.use_star_core = use_star_core
        self.dense_star_mix = dense_star_mix

        self.sparsemax = Sparsemax(dim=-1)
        self.channel_embedding = nn.Parameter(torch.randn(enc_in, d_model))
        self.hyperedge_embedding = nn.Parameter(torch.randn(num_hyperedges, d_model))
        self.w_node2edge = nn.Linear(d_model, d_model)
        self.w_edge2node = nn.Linear(d_model, d_model)
        self.hyper_norm = nn.LayerNorm(d_model)
        self.hyper_interaction = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )

        self.revin = InternalRevIN(d_model)


        self.denoise_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model)
        )


        self.channel_mixer = nn.Conv1d(enc_in, enc_in, kernel_size=1)

        # Star-Core
        star_hidden = int(d_model * star_core_hidden_ratio)
        self.star_core_mlp = nn.Sequential(
            nn.Linear(d_model, star_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(star_hidden, d_model)
        )
        self.star_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()
        )

        self.gate_net = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()
        )

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def _freq_soft_denoise(self, x):
        # x: [B, N, D], FFT along N
        B, N, D = x.shape
        spec = torch.fft.rfft(x, dim=1)  # [B, F, D]
        f_bins = spec.size(1)

        keep_bins = max(2, int(f_bins * self.freq_keep_ratio))
        mask = torch.ones(1, f_bins, 1, device=x.device, dtype=x.dtype)
        if keep_bins < f_bins:
            mask[:, keep_bins:, :] = 1.0 - self.freq_denoise_strength

        spec = spec * mask
        x_rec = torch.fft.irfft(spec, n=N, dim=1)
        return x_rec

    def _star_core_fusion(self, x):
        # x: [B, N, D]
        core = x.mean(dim=1, keepdim=True)           # [B, 1, D]
        core_refined = self.star_core_mlp(core)      # [B, 1, D]
        gate = self.star_gate(x)                     # [B, N, 1]
        return x + gate * core_refined               # broadcast

    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape

        x_norm, mean, std = self.revin.normalize(x)


        sim_matrix = torch.matmul(self.channel_embedding, self.hyperedge_embedding.transpose(0, 1))
        H = self.sparsemax(sim_matrix)
        H_batch = H.unsqueeze(0).repeat(B, 1, 1)

        x_proj = self.w_node2edge(x)
        edge_feat = torch.matmul(H_batch.transpose(1, 2), x_proj)
        edge_feat = self.hyper_norm(edge_feat + self.hyper_interaction(edge_feat))
        edge_proj = self.w_edge2node(edge_feat)
        out_sparse = torch.matmul(H_batch, edge_proj)


        if self.training:
            noise = torch.randn_like(x_norm) * 0.1
            x_noisy = x_norm + noise
        else:
            x_noisy = x_norm


        if self.use_freq_denoise and self.training:
            x_noisy = self._freq_soft_denoise(x_noisy)


        x_dense = self.channel_mixer(x_noisy)
        x_dense = self.denoise_mlp(x_dense) + x_dense


        if self.use_star_core:
            x_star = self._star_core_fusion(x_noisy)
            x_star = self.denoise_mlp(x_star) + x_star
            x_restored = self.dense_star_mix * x_dense + (1.0 - self.dense_star_mix) * x_star
        else:
            x_restored = x_dense


        out_dense = self.revin.denormalize(x_restored, mean, std)


        gate = self.gate_net(x_norm)  # [B, N, 1]

        out_final = (1 - gate) * out_sparse + gate * out_dense

        return self.dropout(self.norm(x + out_final)), H



class AdaptiveMultiScaleMemory(nn.Module):
    def __init__(self, d_model, patch_num, cycle_candidates=None, stride=1):
        super().__init__()
        self.d_model = d_model

        if cycle_candidates is None:
            cycle_candidates = [24, 168, 336]
        self.cycle_candidates = cycle_candidates
        self.stride = stride
        self.patch_num = patch_num

        self.memory_banks = nn.ParameterList([
            nn.Parameter(torch.randn(cycle, d_model)) for cycle in cycle_candidates
        ])
        self.phase_bias = nn.Parameter(torch.randn(patch_num, d_model) * 0.02)


        self.cycle_attention = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, len(cycle_candidates)),
            nn.Softmax(dim=-1)
        )


        self.fusion = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        B_K, P, D = x.shape
        indices = (torch.arange(P, device=x.device) * self.stride).expand(B_K, -1)
        multi_scale_patterns = []

        for i, cycle in enumerate(self.cycle_candidates):
            gather_idx = (indices % cycle).long()
            pattern = self.memory_banks[i][gather_idx]
            multi_scale_patterns.append(pattern)

        multi_scale_stack = torch.stack(multi_scale_patterns, dim=0)  # [Num_cycles, B_K, P, D]


        x_pooled = x.mean(dim=1)  # [B_K, D]
        dyn_weights = self.cycle_attention(x_pooled)  # [B_K, Num_cycles]

        dyn_weights = dyn_weights.t().unsqueeze(-1).unsqueeze(-1)

        global_pattern = torch.sum(multi_scale_stack * dyn_weights, dim=0)

        global_pattern = global_pattern + self.phase_bias
        out = x + self.dropout(self.fusion(global_pattern))
        return self.norm(out)


class AdaptiveHeadGating(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.gate_net(x)