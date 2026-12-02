import torch
from torch import nn
import math
import functools

from ssc_stage_discovery import StageDiscovery
from ssc_correspondence import SoftStageCorrespondence
from ssc_loss import StageCorrespondenceLoss

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x


class SelfAttnExtractWrapper(nn.Module):
    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        self.mha = mha
        self.attn_weights = None
        for attr in ["batch_first", "num_heads", "embed_dim", "kdim", "vdim"]:
            if hasattr(self.mha, attr):
                setattr(self, attr, getattr(self.mha, attr))

    def forward(self, query, key, value, **kwargs):
        out, attn = self.mha(query, key, value, **kwargs)
        if self.training:
            self.attn_weights = attn
        return out

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.mha, name)


class FtP(nn.Module):
    def __init__(self,
             num_features,
             attention,
             num_filters=3,
             input_size=1024,
             fc_output=256,
             nhead=4,
             nlayers=1,
             dim_feedforward=512,
             dropout=0.1,
             use_exo=True,
             use_gaze=False,
             gaze_dim=2,
             gaze_hidden=128):
        global args
        super(FtP, self).__init__()
        self.num_features = num_features
        self.attention = attention
        self.num_filters = num_filters
        self.input_size = input_size
        self.fc_output = fc_output
        self.nhead = nhead
        self.use_exo = use_exo
        self.stage_discovery   = StageDiscovery(input_size, num_stages=5)
        self.ssc  = SoftStageCorrespondence()
        self.ssc_loss   = StageCorrespondenceLoss()

        self.pos_encoder = PositionalEncoding(input_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        original_mha = encoder_layer.self_attn
        encoder_layer.self_attn = SelfAttnExtractWrapper(original_mha)

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=nlayers
        )

        self.att_net = nn.ModuleList()
        for _ in range(self.num_filters):
            self.att_net.append(
                nn.Sequential(
                    nn.Linear(input_size, fc_output),
                    nn.ReLU(),
                    nn.Linear(fc_output, 1),
                    nn.Softmax(dim=1)
                )
            )

        self.fc = nn.Sequential(
            nn.Linear(input_size, 1),
            nn.Tanh()
        )

        if use_gaze:
            self.gaze_proj = nn.Sequential(
                nn.Linear(gaze_dim, gaze_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(gaze_hidden, input_size)
            )

        self.sa_proj = nn.Conv2d(
            in_channels=self.nhead,
            out_channels=self.num_filters,
            kernel_size=1,
            bias=False
        )

    def _extract_self_attn(self):
        layer = self.transformer.layers[-1]
        attn = layer.self_attn.attn_weights
        if attn is None:
            return None
        B, H, T, _ = attn.shape
        imp = attn.mean(dim=1).mean(dim=2)
        imp = imp.unsqueeze(1)
        imp = imp.unsqueeze(3)
        imp = self.sa_proj(imp)
        imp = imp.transpose(1, 2)
        imp = torch.softmax(imp, dim=1)
        return imp

    def forward(self, input, exo_feat=None, gaze=None, compute_loss=False):
        B = input.size(0)
        ego_feat = input.view(B, self.num_features, self.input_size)

        if hasattr(self, 'gaze_proj') and gaze is not None:
            if gaze.dim() == 3:
                gaze_vec = gaze.mean(dim=1)
            else:
                gaze_vec = gaze.mean(dim=0)
            gaze_feat = self.gaze_proj(gaze_vec)
            gaze_feat = gaze_feat.unsqueeze(1)
            ego_feat = ego_feat + gaze_feat

        loss_align = None
        if self.use_exo and exo_feat is not None:
            aligned, _ = self.soft_align(ego_feat, exo_feat)
            ego_feat = ego_feat + aligned

        ego_stage, ego_stage_posterior = self.stage_discovery(ego_feat)
        if self.use_exo and exo_feat is not None:
            exo_stage, _ = self.stage_discovery(exo_feat)
            align_mat   = self.ssc(ego_stage, exo_stage)
            if compute_loss:
                target_ssc = torch.ones(B, device=ego_feat.device)
                loss_ssc   = self.ssc_loss(ego_stage, exo_stage, align_mat, target_ssc)
                loss_align   = loss_align + loss_ssc if loss_align is not None else loss_ssc

        src = self.pos_encoder(ego_feat)
        encoded = self.transformer(src)

        if self.attention:
            att_list = []
            for i in range(self.num_filters):
                att = self.att_net[i](encoded)
                att_list.append(att)
            raan_atts = torch.stack(att_list, dim=2)

            sa_atts = self._extract_self_attn()
            if sa_atts is not None:
                all_atts = (raan_atts + sa_atts) / 2.0
            else:
                all_atts = raan_atts
        else:
            all_atts = torch.ones(
                (B, self.num_features, self.num_filters, 1),
                device=input.device
            ) * (1.0 / self.num_features)

        outputs = []
        for i in range(self.num_filters):
            att = all_atts[:, :, i, :]
            tmp = encoded * att
            tmp = tmp.sum(1)
            out = self.fc(tmp).view(-1) * 2
            outputs.append(out)

        all_outputs = torch.stack(outputs, dim=1)
        tmp_outputs = encoded[:, 0, :]

        loss_agvi = None
        if compute_loss and self.use_exo and exo_feat is not None:
            from agvi_loss import agvi_contrast_loss
            loss_agvi = agvi_contrast_loss(ego_stage, ego_feat, ego_stage_posterior,
                                           tau=0.2, top_p=0.7, temp=0.1)
            loss_align = (loss_align or 0) + loss_agvi

        if compute_loss and self.use_exo and exo_feat is not None:
            with torch.no_grad():
                pred_exo = self._forward_exo(exo_feat).detach()
            loss_align = loss_align + self.align_loss(all_outputs, pred_exo,
                                                      aligned if 'aligned' in locals() else None,
                                                      ego_feat)

        return all_outputs, all_atts, tmp_outputs
