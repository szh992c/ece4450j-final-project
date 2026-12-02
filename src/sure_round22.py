"""Round 22 asymmetric same-image confidence ranking."""

import torch
from torch.nn import functional as F


def asymmetric_pair_loss(weak_logits, augmented_logits, context, margin=0.05):
    """Only the incorrect endpoint receives the auxiliary ranking gradient.

    The detached direction is determined during the first SAM step and reused
    in the second, so endpoint identities do not change within a batch.
    """
    direction = context['direction'].detach()
    weak = weak_logits.softmax(dim=1).amax(dim=1)
    augmented = augmented_logits.softmax(dim=1).amax(dim=1)
    weak_wrong = direction < 0
    augmented_wrong = direction > 0
    wrong = torch.where(weak_wrong, weak, augmented)
    right = torch.where(weak_wrong, augmented, weak).detach()
    valid = weak_wrong | augmented_wrong
    losses = F.relu(margin + wrong - right) * valid.to(wrong.dtype)
    return losses.sum() / valid.sum().clamp_min(1)
