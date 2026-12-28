"""Loss functions: cross entropy (plain and class-weighted), Ordinal Log Loss (OLL),
Multitask Log Loss (MLL).

All take raw logits (B, K) and integer labels (B,) in 0..K-1.

OLL (Castagnos et al., COLING 2022):
    L = - sum_i log(1 - p_i) * |i - y|^alpha
  Probability mass put on classes far from the true label is penalized more.
  (The true class has distance 0, so it contributes nothing directly; its
  probability rises because the other probabilities are pushed down.)

MLL (Kasa et al., Findings of ACL 2024, Eq. 5):
    L = lam * CE + (1 - lam) * OLL,   lam in [0, 1]
  lam=1 is pure CE, lam=0 is pure OLL. The paper gives no value for lam, so it
  is tuned on the validation set (default 0.5).
  OLL's sum over k != y equals the sum over all k here, since |k-y|^alpha = 0 at k=y.

Class-weighted CE (wce) is a control: it corrects the class imbalance but knows nothing
about the order of the ratings. Weights are n / (K * n_class) from the training labels, and
the batch loss is divided by the sum of the weights in the batch (PyTorch default).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-7


class CrossEntropy(nn.Module):
    def __init__(self, weight=None):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, logits, y):
        return F.cross_entropy(logits, y, weight=self.weight)


def balanced_weights(labels, num_classes: int = 5):
    """n / (K * n_class) for every class, from integer labels 0..K-1."""
    cnt = torch.bincount(torch.as_tensor(labels), minlength=num_classes).float()
    if (cnt == 0).any():
        raise ValueError(f"a class has no training reviews: {cnt.tolist()}")
    return cnt.sum() / (num_classes * cnt)


class OLL(nn.Module):
    def __init__(self, num_classes: int = 5, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.register_buffer("classes", torch.arange(num_classes).float())

    def forward(self, logits, y):
        p = F.softmax(logits, dim=-1)
        dist = (self.classes[None, :] - y[:, None].float()).abs() ** self.alpha  # (B,K)
        return (-torch.log(1.0 - p + EPS) * dist).sum(dim=-1).mean()


class MLL(nn.Module):
    def __init__(self, num_classes: int = 5, alpha: float = 1.0, lam: float = 0.5):
        super().__init__()
        assert 0.0 <= lam <= 1.0, "lam must be in [0, 1]"
        self.ce = CrossEntropy()
        self.oll = OLL(num_classes, alpha)
        self.lam = lam

    def forward(self, logits, y):
        return self.lam * self.ce(logits, y) + (1.0 - self.lam) * self.oll(logits, y)


def get_loss(name: str, num_classes: int = 5, alpha: float = 1.0, lam: float = 0.5,
             class_weights=None):
    name = name.lower()
    if name == "ce":
        return CrossEntropy()
    if name == "wce":
        if class_weights is None:
            raise ValueError("wce needs class_weights")
        return CrossEntropy(class_weights)
    if name == "oll":
        return OLL(num_classes, alpha)
    if name == "mll":
        return MLL(num_classes, alpha, lam)
    raise ValueError(f"unknown loss {name}")
