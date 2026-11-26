"""Core G2D pieces (Rakib & Bagavathi, ICCV 2025), written to match the paper's equations."""
import torch
import torch.nn.functional as F


def confidence(teacher_logits, y):
    """Eq. 5: batch-average softmax probability of the true class for one unimodal teacher."""
    probs = F.softmax(teacher_logits, dim=1)
    return probs[torch.arange(len(y)), y].mean()


def g2d_loss(student_logits, student_feats, teacher_logits, teacher_feats, y, alpha, beta, feat_reduce="sum"):
    """Eq. 4: L_S + alpha * sum_m L_feat^m + beta * sum_m L_logit^m.

    student_feats, teacher_feats, teacher_logits are dicts: modality -> tensor.
    feat_reduce: "sum" = squared L2 norm exactly as in Eq. 2 (used for the toy example);
                 "mean" = average over feature dimensions (keeps the term on a stable scale for 512-d features).
    """
    l_s = F.cross_entropy(student_logits, y)                                   # Eq. 1
    red = (lambda d: d.sum(dim=1).mean()) if feat_reduce == "sum" else (lambda d: d.mean())
    l_feat = sum(red((student_feats[m] - teacher_feats[m]) ** 2) for m in teacher_feats)  # Eq. 2
    log_q = F.log_softmax(student_logits, dim=1)
    l_logit = sum(F.kl_div(log_q, F.softmax(teacher_logits[m], dim=1),          # Eq. 3: KL(teacher || student)
                           reduction="batchmean") for m in teacher_logits)
    return l_s + alpha * l_feat + beta * l_logit, (l_s.item(), l_feat.item(), l_logit.item())


def smp_masks(rho, epoch, taus):
    """Eq. 6-7: modulation coefficients kappa for each modality at a given epoch (epochs start at 1).

    rho:  dict modality -> teacher confidence. taus: [tau_1, ..., tau_k] (tau_k = joint phase length).
    The weakest modality trains alone for tau_1 epochs, the next weakest for tau_2, ..., then all together.
    """
    order = sorted(rho, key=rho.get)  # ascending confidence: weakest first
    end = 0
    for j in range(len(order) - 1):
        end += taus[j]
        if epoch <= end:
            return {m: float(m == order[j]) for m in order}
    return {m: 1.0 for m in order}


def apply_smp(encoders, kappas):
    """Eq. 8 for SGD: scale each modality encoder's gradients by kappa. Call after loss.backward(),
    before optimizer.step(). (Fusion/classifier head is left untouched: an assumption, the paper
    only defines the update for the modality encoder parameters.)"""
    for m, enc in encoders.items():
        for p in enc.parameters():
            if p.grad is not None:
                p.grad.mul_(kappas[m])
