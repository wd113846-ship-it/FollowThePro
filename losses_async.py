import torch
import torch.nn as nn

class AsyncAlignmentLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, ego_step, exo_step, align_mat, target):
        dist = 1 - torch.bmm(torch.bmm(ego_step, align_mat), exo_step.transpose(1, 2))
        dist = dist.diagonal(dim1=-2, dim2=-1).mean(dim=1)  # (B,)
        loss = torch.clamp(self.margin - target * (dist - dist.flip(0)), min=0).mean()
        return loss