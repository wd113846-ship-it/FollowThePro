import torch
import torch.nn.functional as F

def sivi_contrast_loss(mu, h, A, tau=0.2, top_p=0.7, temp=0.1):
    from sivi_gating import build_gate # type: ignore
    B, K, d = mu.shape
    Q, W = build_gate(A, tau, top_p)   # (B,K,T)
    loss = 0.0
    for b in range(B):
        for k in range(K):
            pos_idx = torch.where(Q[b, k] == 1)[0]
            if pos_idx.numel() == 0:
                continue
            anchor = mu[b, k].unsqueeze(0)          # (1,d)
            pos = h[b, pos_idx]                     # (N,d)
            neg_idx = torch.arange(h.size(1), device=h.device)
            neg_idx = neg_idx[~torch.isin(neg_idx, pos_idx)]
            neg = h[b, neg_idx]                     # (M,d)
            logits = torch.cat([
                torch.mm(anchor, pos.T) / temp,
                torch.mm(anchor, neg.T) / temp
            ], dim=1)                               # (1, N+M)
            labels = torch.zeros(logits.size(1), device=h.device)
            labels[:pos_idx.numel()] = 1.0
            loss += F.cross_entropy(logits, labels.long())
    return loss / (B * K + 1e-8)