import torch
import torch.nn.functional as F

def build_gate(A, tau=0.2, top_p=0.7):
    B, K, T = A.shape
    mask = (A >= tau).float()
    sorted_A, idx = torch.sort(A, dim=-1, descending=True)
    cumsum = torch.cumsum(sorted_A, dim=-1)
    top_mask = (cumsum <= top_p).float()
    top_mask = torch.gather(top_mask, -1, idx.argsort(-1))
    Q = mask * top_mask
    W = A * Q
    W = W / (W.sum(dim=-1, keepdim=True) + 1e-8)
    return Q, W