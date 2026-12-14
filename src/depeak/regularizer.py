"""Per-example stable rank of a projection's task-loss gradient."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def top_right_vector(inputs, derivatives):
    # If X.T = Qx Rx and D.T = Qd Rd, then D.T X = Qd (Rd Rx.T) Qx.T.
    qx, rx = torch.linalg.qr(inputs.transpose(1, 2))
    _, rd = torch.linalg.qr(derivatives.transpose(1, 2))
    _, singular_values, vh = torch.linalg.svd(rd @ rx.transpose(1, 2))
    vector = (qx @ vh[:, 0, :, None]).squeeze(-1)
    return vector, singular_values


def log_stable_rank(inputs, derivatives, eps=1e-30):
    """Return the mean log stable rank and per-example ranks for a batch.

    The leading singular vector serves as a fixed Rayleigh direction. The
    spectral-norm value still differentiates through both gradient factors.
    """
    x, d = inputs.float(), derivatives.float()
    vector, singular_values = top_right_vector(x, d)
    frobenius_sq = ((x @ x.transpose(1, 2)) * (d @ d.transpose(1, 2))).sum((1, 2))
    projected = torch.einsum("bti,bi->bt", x, vector)
    spectral_sq = torch.einsum("bto,bt->bo", d, projected).square().sum(-1)
    spectral_sq = spectral_sq / vector.square().sum(-1)
    active = (frobenius_sq.detach() > 0) & (singular_values[:, 0] > 0)
    log_rank = torch.log(frobenius_sq.clamp_min(eps)) - torch.log(spectral_sq.clamp_min(eps))
    log_rank = torch.where(active, log_rank, torch.zeros_like(log_rank))
    mean_log_rank = log_rank[active].mean() if active.any() else log_rank.sum() * 0
    return mean_log_rank, log_rank.detach().exp(), active


def target_projection(model, layer, module):
    groups = {
        "q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn",
        "o_proj": "self_attn", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp",
    }
    if module not in groups or not 0 <= layer < len(model.model.layers):
        raise ValueError(f"Unknown projection: layer={layer}, module={module}")
    return getattr(getattr(model.model.layers[layer], groups[module]), module)


class GradientFactors:
    """Capture input activations and per-example output derivatives for one projection."""

    def __init__(self, module):
        self.handle = module.register_forward_hook(self._capture)
        self.factors = None

    def _capture(self, _module, args, output):
        if self.factors is None:
            self.factors = (args[0], output)

    def forward(self, model, batch, *, create_graph):
        self.factors = None
        output = model(**batch, use_cache=False)
        inputs, activations = self.factors
        logits = output.logits[:, :-1].float()
        labels = batch["labels"][:, 1:]
        ce = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
        per_example = ce.sum(1) / labels.ne(-100).sum(1).clamp_min(1)
        derivatives, = torch.autograd.grad(
            per_example.sum(), activations, create_graph=create_graph, retain_graph=create_graph,
        )
        self.factors = None
        return output.loss, inputs, derivatives

    def close(self):
        self.handle.remove()
