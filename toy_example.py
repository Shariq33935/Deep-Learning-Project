"""Reproduces the hand-worked example from the report. Run: python toy_example.py"""
import torch
from g2d_core import confidence, g2d_loss, smp_masks

y = torch.tensor([0, 1])
L_a = torch.tensor([[2.0, 1.0, 0.0], [0.5, 2.0, 0.5]])
L_v = torch.tensor([[0.4, 0.2, 0.0], [0.3, 0.6, 0.0]])

# Step 2: confidence (Eq. 5)
rho = {"a": confidence(L_a, y).item(), "v": confidence(L_v, y).item()}
print("rho:", rho)
assert abs(rho["a"] - 0.678) < 1e-3 and abs(rho["v"] - 0.419) < 1e-3

# Step 3: SMP schedule (Eq. 6-7), tau = (2, 2)
for e in (1, 2, 3, 4):
    print("epoch", e, smp_masks(rho, e, [2, 2]))
assert smp_masks(rho, 1, [2, 2]) == {"a": 0.0, "v": 1.0}
assert smp_masks(rho, 3, [2, 2]) == {"a": 1.0, "v": 1.0}

# Step 4: G2D loss on sample 1 (Eq. 4), alpha = 0.5, beta = 1
s_logits = torch.tensor([[1.0, 0.5, 0.0]])
s_feats = {"a": torch.tensor([[0.8, 0.7]]), "v": torch.tensor([[0.2, 0.5]])}
t_feats = {"a": torch.tensor([[1.0, 0.5]]), "v": torch.tensor([[0.6, 0.2]])}
t_logits = {"a": L_a[:1], "v": L_v[:1]}
loss, parts = g2d_loss(s_logits, s_feats, t_logits, t_feats, y[:1], alpha=0.5, beta=1.0)
print("L_S, L_feat(sum), L_logit(sum):", parts, "| total:", loss.item())
assert abs(loss.item() - 0.934) < 1e-3

# Step 5: gradient update (Eq. 8), eta = 0.1, given gradients
eta, grad = 0.1, {"a": 0.30, "v": 0.40}
for epoch in (1, 3):
    k = smp_masks(rho, epoch, [2, 2])
    theta = {"a": 0.80 - eta * k["a"] * grad["a"], "v": 0.50 - eta * k["v"] * grad["v"]}
    print("epoch", epoch, {m: round(v, 2) for m, v in theta.items()})
    if epoch == 1: assert round(theta["v"], 2) == 0.46 and round(theta["a"], 2) == 0.80
    if epoch == 3: assert round(theta["a"], 2) == 0.77
print("All toy-example checks passed.")
