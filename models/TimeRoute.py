import torch
import torch.nn as nn
from layers.TimeRoute_EncDec import DataEmbedding_MultiScale
from layers.TimeRoute_EncDec import ChannelLayer, ChannelBlock, AttentionLayer, ChannelAttention
from layers.TimeRoute_EncDec import Decoder_TimeRoute
from layers.Proposed_Modules import DynamicHypergraphRouter



def get_cycle_candidates(data_name):

    if data_name is None: return [24, 168]

    name = data_name.lower()
    if 'etth' in name:
        return [24, 168]
    elif 'ettm' in name or 'zurich' in name:  
        return [96, 672]
    elif 'solar' in name:
        return [144, 1008]
    else:
        return [24, 168]


class MultiscaleBlock(nn.Module):
    def __init__(self, configs, depth):
        super().__init__()
        self.configs = configs
        self.window_size = configs.window_size[depth]
        self.stride_channel = configs.stride_channel[depth]

        self.patch_len = configs.patch_len[depth]
        self.stride_time = configs.stride_time[depth]
        assert configs.seq_len % self.patch_len == 0, f"RCR: Dimension mismatch"
        self.patch_num = int((configs.seq_len - self.patch_len) / self.stride_time) + 1

        self.embedding = DataEmbedding_MultiScale(
            window_size=self.window_size, stride_channel=self.stride_channel,
            patch_len=self.patch_len, stride_time=self.stride_time,
            patch_num=self.patch_num, d_model=configs.d_model, dropout=configs.dropout
        )


        use_tq = getattr(configs, 'use_tq', 0)
        use_adaptive_head = getattr(configs, 'use_adaptive_head', 0)


        data_name = getattr(configs, 'data', 'ETTh1')
        candidates = get_cycle_candidates(data_name)

        robust_mode = getattr(configs, 'robust_mode', 0)
        use_ci_gate = 1 if robust_mode == 1 else 0
        routing_mode = getattr(configs, 'routing_mode', 'dense')


        self.encoder = ChannelBlock(
            [
                ChannelLayer(
                    attention=AttentionLayer(
                        ChannelAttention(mask_flag=True, attention_dropout=configs.dropout,
                                         output_attention=configs.output_attention, d_model=configs.d_model,
                                         num_heads=configs.n_heads, scope=configs.scope, covariate=configs.covariate,
                                         flash_attention=configs.flash_attention),
                        configs.d_model, configs.n_heads),
                    cross_attention=AttentionLayer(
                        ChannelAttention(mask_flag=True, attention_dropout=configs.dropout,
                                         output_attention=configs.output_attention, d_model=configs.d_model,
                                         num_heads=configs.n_heads, scope=configs.scope, covariate=configs.covariate,
                                         flash_attention=configs.flash_attention),
                        configs.d_model, configs.n_heads),
                    d_model=configs.d_model,
                    d_ff=configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                    patch_num=self.patch_num,
                    use_tq=use_tq,
                    cycle_candidates=candidates,
                    stride=self.stride_time,
                    use_ci_gate=use_ci_gate,
                    routing_mode=routing_mode
                ) for l in range(configs.e_layers)
            ],
            norm_layer=None,
        )

        has_os_head = True if configs.task_name == 'finetune' and depth == configs.depth - 1 else False
        self.decoder = Decoder_TimeRoute(d_model=configs.d_model,
                                       patch_len=self.patch_len,
                                       patch_num=self.patch_num,
                                       stride_channel=self.stride_channel,
                                       OS_pred_lenth=configs.pred_len,
                                       has_os_head=has_os_head,
                                       dropout=configs.dropout,
                                       use_adaptive_head=use_adaptive_head
                                       )

    def forward(self, x, activate_os_head):
        B, L, C = x.shape
        assert (C - self.window_size) % self.stride_channel == 0, f"RCR: Mismatch"
        group_num = int((C - self.window_size) / self.stride_channel) + 1

        x_embedding = self.embedding(x)
        enc_out, attns = self.encoder(x_embedding, n_vars=self.window_size + 1, n_tokens=self.patch_num,
                                      group_num=group_num)
        dec_out_AR, dec_out_OS = self.decoder(enc_out, group_num=group_num, enc_in=C,
                                              activate_os_head=activate_os_head)
        return dec_out_AR.permute(0, 2, 1), dec_out_OS, attns


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.configs = configs
        self.learners = nn.ModuleList([MultiscaleBlock(configs, i) for i in range(configs.depth)])

        self.hyper_projector = nn.Linear(configs.seq_len, configs.d_model)

        robust_mode = getattr(configs, 'robust_mode', 0)
        use_freq_denoise = True if robust_mode == 1 else False
        use_star_core = True if robust_mode == 1 else False

        if robust_mode == 1:
            print(f" [Config] Robust Mode Activated: CI-Gate=On, Freq-Denoise=On, Star-Core=On")

        self.hyper_router = DynamicHypergraphRouter(
            enc_in=configs.enc_in,
            d_model=configs.d_model,
            num_hyperedges=getattr(configs, 'num_hyperedges', 16),
            k=0,
            use_freq_denoise=use_freq_denoise,
            use_star_core=use_star_core
        )
        self.hyper_out = nn.Linear(configs.d_model, configs.seq_len)

        self.correction_scale = nn.Parameter(torch.tensor(0.1))
        self.dropout = nn.Dropout(configs.dropout)

    def forecast(self, batch_x, activate_os_head=False):
        means = torch.mean(batch_x, dim=1, keepdim=True)
        batch_x = batch_x - means
        stdev = torch.sqrt(torch.var(batch_x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        batch_x = batch_x / stdev

        if getattr(self.configs, 'use_hyper', 1) == 1:
            x_latent = self.hyper_projector(batch_x.permute(0, 2, 1))
            x_latent_refined, _ = self.hyper_router(x_latent)
            x_correction = self.hyper_out(x_latent_refined).permute(0, 2, 1)

            robust_mode = getattr(self.configs, 'robust_mode', 0)
            if robust_mode == 1:
                batch_x = batch_x + self.correction_scale * self.dropout(x_correction)
            else:
                batch_x = batch_x + self.correction_scale * x_correction

        attns, output_OS = (None, None)
        for i, learner in enumerate(self.learners):
            batch_x, output_OS, attns = learner(batch_x, activate_os_head)

        dec_out_AR = batch_x * (stdev[:, 0, :].unsqueeze(1)) + (means[:, 0, :].unsqueeze(1))
        dec_out_OS = output_OS
        if activate_os_head and dec_out_OS is not None:
            dec_out_OS = dec_out_OS * (stdev[:, 0, :].unsqueeze(1)) + (means[:, 0, :].unsqueeze(1))

        return dec_out_AR, dec_out_OS, attns

    def forward(self, batch_x, activate_os_head, mask=None):
        if self.configs.task_name in ['pretrain', 'finetune']:
            return self.forecast(batch_x, activate_os_head)
        return None