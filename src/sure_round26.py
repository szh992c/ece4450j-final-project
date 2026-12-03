"""Round 26 tunable asymmetric ranking without new inference modules."""

import torch
from torch.nn import functional as F


def alpha_pair_loss(weak_logits, augmented_logits, context, margin=0.05, alpha=0.25):
    """Keep alpha of the gradient on the correct endpoint of a same-image pair.

    The forward value is invariant to alpha.  alpha=0 recovers the round22
    one-way loss, while alpha=1 is the ordinary bidirectional pair ranking.
    """
    if not 0. <= float(alpha) <= 1.:
        raise ValueError('The pair ranking alpha must lie in [0, 1].')
    alpha = float(alpha)
    direction = context['direction'].detach()
    weak = weak_logits.softmax(dim=1).amax(dim=1)
    augmented = augmented_logits.softmax(dim=1).amax(dim=1)
    weak_wrong = direction < 0
    augmented_wrong = direction > 0
    wrong = torch.where(weak_wrong, weak, augmented)
    correct = torch.where(weak_wrong, augmented, weak)
    anchor = alpha * correct + (1. - alpha) * correct.detach()
    valid = weak_wrong | augmented_wrong
    losses = F.relu(margin + wrong - anchor) * valid.to(wrong.dtype)
    return losses.sum() / valid.sum().clamp_min(1)


def alpha_ranking_loss(logits, indices, history, alpha=0.25):
    """Apply alpha to the high-confidence endpoint of SURE's correctness ranking.

    This preserves the author's dynamic margin and pairs with a zero target.
    Alpha changes only the backward path, so alpha=1 reproduces ranking_loss.
    """
    if not 0. <= float(alpha) <= 1.:
        raise ValueError('The correctness-ranking alpha must lie in [0, 1].')
    alpha = float(alpha)
    confidence = logits.softmax(dim=1).amax(dim=1)
    target, margin = history.target_margin(indices)
    adjusted_margin = margin * target / (target + 1e-7)
    rolled = confidence.roll(-1, dims=0)
    correct = torch.where(target > 0, confidence, rolled)
    incorrect = torch.where(target > 0, rolled, confidence)
    anchor = alpha * correct + (1. - alpha) * correct.detach()
    valid = (target != 0).to(confidence.dtype)
    losses = F.relu(adjusted_margin - anchor + incorrect) * valid
    return losses.mean()
