import torch
import torch.nn as nn

class AsyncTemporalAlign(nn.Module):
    def __init__(self, gamma=0.1):
        super().__init__()
        self.gamma = gamma

    def forward(self, ego_step, exo_step):
        ego = ego_step / ego_step.norm(dim=-1, keepdim=True)
        exo = exo_step / exo_step.norm(dim=-1, keepdim=True)
        sim = torch.bmm(ego, exo.transpose(1, 2))          # (B,K,K)
        align_mat = torch.softmax(sim / self.gamma, dim=-1)
        return align_mat