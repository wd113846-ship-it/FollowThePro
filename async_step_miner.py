import torch
import torch.nn as nn
import torch.nn.functional as F

class StepMiner(nn.Module):
    def __init__(self, feat_dim, num_steps=5, temp=0.1):
        super().__init__()
        self.K = num_steps
        self.temp = temp
        self.proto = nn.Parameter(torch.randn(1, num_steps, feat_dim))

    def forward(self, video_feat):
        B, T, D = video_feat.shape
        feat = F.normalize(video_feat, dim=-1)
        proto = F.normalize(self.proto.expand(B, -1, -1), dim=-1)  # (B,K,D)
        logits = torch.bmm(feat, proto.transpose(1, 2)) / self.temp  # (B,T,K)
        assign = F.softmax(logits, dim=-1)                           # (B,T,K)
        step_proto = torch.bmm(assign.transpose(1, 2), feat)         # (B,K,D)
        return step_proto, assign