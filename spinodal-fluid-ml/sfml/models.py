"""Stage-2 PET2 variants: species channels, pair interaction with a wrapped azimuth, and an explicit pair-feature attention bias.

``SfEventPET`` extends omni-wflow's ``EventPET`` (which is left untouched). With all stage-2 switches off it has the same parameters, in the
same creation order, and the same forward pass as ``EventPET`` (tested), so variant V0 is the stage-1 model.

Known pitfall of OmniLearned 0.2.0 handled here: its pair features (``get_mass``, ``get_dr``, ``get_kt``) take the raw difference of the
azimuths, and its kNN embedding uses Euclidean distances in (eta, phi); neither wraps phi by 2 pi. Rather than monkeypatching the library,
this module recomputes the same three "lhc" features (log m^2, log dR, log kT) with the azimuth difference wrapped to (-pi, pi]
(``lhc_pair_features``) and feeds them to the library's own interaction MLPs (``body.interaction.mlp`` for the global attention bias,
``body.local_physics.mlp`` for the local embedding). The kNN neighbourhood itself is already periodic in omni-wflow (``periodic_local``).

Switches (``spec`` keys):
  use_int     global attention bias from the library's InteractionBlock MLP applied to wrapped (log m^2, log dR, log kT)
  local_int   the same three features appended to every (particle, neighbour) pair of the local embedding
  pair_bias   additional attention bias MLP on physics-motivated pair features: log k*, |dy|, |dphi| (wrapped), same-species flag
  phi_input   'periodic' (stage 1: sin/cos of the absolute azimuth enter the embedding) or 'none' (only azimuth differences are used: the
              model is exactly invariant under a common rotation)
  knn         'etaphi' (stage 1) or 'kstar' (neighbours = smallest pair relative momentum k*)
Pair features are computed in float64 (k* is a small difference of large numbers) and outside autocast.
"""
import contextlib

import torch
from torch import nn

from .convert import OMNI, PID_START, N_PID  # noqa: F401  (puts omni-wflow on sys.path)
from omni_wflow.model import EventPET, periodic_local  # noqa: E402
from omni_wflow.train import spec_for  # noqa: E402
from omnilearned.network import PET2  # noqa: E402


def wrap(d):
    """Wrap an angle difference to (-pi, pi]."""
    return torch.atan2(d.sin(), d.cos())


def _no_autocast(x):
    """Disable autocast for the device of x (CUDA or CPU), so pair features stay in full precision under --amp on either device."""
    if x.device.type in ("cuda", "cpu"):
        return torch.autocast(device_type=x.device.type, enabled=False)
    return contextlib.nullcontext()


def lhc_pair_features(xi, xj, mask):
    """Wrapped-azimuth version of OmniLearned's 'lhc' pair features. xi, xj: (..., F) with channels [eta, phi, log pT, ...];
    mask (..., 1). Returns (..., 3) = [log m^2, log dR, log min(pT_i, pT_j) dR]; zero where mask is 0 (and for coincident particles)."""
    deta = xi[..., 0] - xj[..., 0]
    dphi = wrap(xi[..., 1] - xj[..., 1])
    pti, ptj = torch.exp(xi[..., 2]), torch.exp(xj[..., 2])
    # cosh(deta) - cos(dphi) = 2 sinh^2(deta/2) + 2 sin^2(dphi/2): the same quantity as in the library, without the float32 cancellation
    m2 = 4 * pti * ptj * ((0.5 * deta).sinh().square() + (0.5 * dphi).sin().square())
    dr2 = deta.square() + dphi.square()
    one = torch.ones_like(dr2)
    kt = torch.minimum(pti, ptj) * dr2.sqrt()
    out = torch.stack([torch.log(torch.where(m2 > 0, m2, one)), 0.5 * torch.log(torch.where(dr2 > 0, dr2, one)),
                       torch.log(torch.where(kt > 0, kt, one))], dim=-1)
    return out * mask


def pair_geometry(x, mask):
    """Physics pair features for all particle pairs of a batch of clouds x (B, N, F; channels eta, phi, log pT, log E, [species ...]).

    Returns dict(kstar (B,N,N), feat (B,N,N,4)); feat = [log(k* + 0.01 GeV), |dy|, |dphi| wrapped, same-species]. k* is the pair relative
    momentum in the pair rest frame, k*^2 = (M^2 - (m1+m2)^2)(M^2 - (m1-m2)^2) / 4 M^2 (k* = q_inv / 2 for equal masses). Masses are
    reconstructed from the (E, pT, eta) channels. float64 inside."""
    with _no_autocast(x):
        xd = x.double()
        pt, eta, phi, E = xd[..., 2].exp(), xd[..., 0], xd[..., 1], xd[..., 3].exp()
        px, py, pz = pt * phi.cos(), pt * phi.sin(), pt * eta.sinh()
        m2 = (E * E - px * px - py * py - pz * pz).clamp_min(0)
        m = m2.sqrt()
        y = 0.5 * torch.log((E + pz) / (E - pz).clamp_min(1e-12))
        dot = E[:, :, None] * E[:, None, :] - px[:, :, None] * px[:, None, :] - py[:, :, None] * py[:, None, :] - pz[:, :, None] * pz[:, None, :]
        mm = m[:, :, None] * m[:, None, :]
        s1 = (2 * (dot - mm)).clamp_min(0)
        s2 = 2 * (dot + mm)
        M2 = m2[:, :, None] + m2[:, None, :] + 2 * dot
        kstar = (s1 * s2 / (4 * M2.clamp_min(1e-12))).sqrt()
        dy = (y[:, :, None] - y[:, None, :]).abs()
        dphi = wrap(phi[:, :, None] - phi[:, None, :]).abs()
        if x.shape[-1] >= PID_START + N_PID:
            sp = xd[..., PID_START:PID_START + N_PID]
            same = ((sp[:, :, None, :] * sp[:, None, :, :]).sum(-1) > 0.5).double()
        else:
            same = torch.zeros_like(dy)
        me = (mask[:, :, None, 0] & mask[:, None, :, 0]).double()
        feat = torch.stack([torch.log(kstar + 0.01), dy, dphi, same], dim=-1) * me[..., None]
        return dict(kstar=kstar.float(), feat=feat.float())


def local_embedding(block, x, mask, local_int=False, dist=None):
    """omni-wflow's ``periodic_local`` with two options: the library's pair features appended to each (particle, neighbour) pair
    (``local_int``, wrapped azimuth) and a precomputed (B, N, N) neighbour distance (``dist``) instead of dR in (eta, phi)."""
    if not local_int and dist is None:
        return periodic_local(block, x, mask)
    b, n, f = x.shape
    k = min(block.K, max(1, n - 1))
    if dist is None:
        deta = x[:, :, None, 0] - x[:, None, :, 0]
        dphi = wrap(x[:, :, None, 1] - x[:, None, :, 1])
        distance = deta.square() + dphi.square()
    else:
        distance = dist.clone()
    distance = distance.masked_fill(~mask[:, None, :, 0], 1e9)
    distance = distance.masked_fill(torch.eye(n, device=x.device, dtype=torch.bool)[None], 2e9)
    indices = distance.topk(k, dim=-1, largest=False).indices
    batch = torch.arange(b, device=x.device)[:, None, None]
    neighbors = x[batch, indices]
    valid = mask[batch, indices] & mask[:, :, None, :]
    valid = valid & (indices != torch.arange(n, device=x.device)[None, :, None])[..., None]
    center = x[:, :, None, :].expand_as(neighbors)
    local = center - neighbors
    local = torch.cat([local[..., :1], wrap(local[..., 1:2]), local[..., 2:]], dim=-1)
    if local_int:
        with _no_autocast(x):
            local = torch.cat([local, lhc_pair_features(center, neighbors, valid.to(x.dtype))], dim=-1)
    local = local.reshape(b * n, k, local.shape[-1])
    valid = valid.reshape(b * n, k, 1)
    bias = (~(valid & valid.transpose(1, 2))).repeat_interleave(block.num_heads, 0).float() * -1e9
    z = block.mlp(local) * valid
    for layer in block.in_blocks:
        z = layer(z, mask=valid, attn_mask=bias)
    z = z.reshape(b, n, k, -1)
    valid = valid.reshape(b, n, k, 1)
    return (z * valid).sum(2) / valid.sum(2).clamp_min(1) * mask


class SfEventPET(EventPET):
    """EventPET with the stage-2 switches (see module docstring). Input channels: 4 kinematic (+ 8 species/charge when ``pid``)."""

    def __init__(self, spec):
        nn.Module.__init__(self)
        self.spec = spec
        self.use_int, self.local_int = bool(spec.get("use_int", False)), bool(spec.get("local_int", False))
        self.knn, self.use_pair_bias = spec.get("knn", "etaphi"), bool(spec.get("pair_bias", False))
        if self.knn not in ("etaphi", "kstar"):
            raise ValueError("knn must be 'etaphi' or 'kstar'")
        self.pet = PET2(input_dim=spec["features"], use_int=self.use_int, local_int=self.local_int,
                        num_coord=2, mode="classifier", num_classes=2, base_dim=spec["dim"],
                        num_transformers=spec["depth"], num_transformers_head=spec["head_depth"],
                        num_heads=spec["heads"], num_tokens=4, K=spec["neighbors"], mlp_drop=0., attn_drop=0.)
        self.denoise = nn.Linear(spec["dim"], 2)
        self.angle_embed = nn.Linear(2, spec["dim"], bias=False) if spec.get("periodic_embedding", False) else None
        self.no_phi = bool(spec.get("no_phi", False))   # the absolute azimuth is not an input at all (only phi differences enter)
        self.pair_bias = None
        if self.use_pair_bias:
            self.pair_bias = nn.Sequential(nn.Linear(4, 2 * spec["dim"]), nn.GELU(), nn.Linear(2 * spec["dim"], spec["heads"]))

    def encode(self, x, mask):
        body, b = self.pet.body, len(x)
        embedding_input = x
        if self.angle_embed is not None or self.no_phi:
            embedding_input = torch.cat([x[:, :, :1], torch.zeros_like(x[:, :, 1:2]), x[:, :, 2:]], dim=-1)
        embedded, _ = body.embed(embedding_input, mask)
        if self.angle_embed is not None:
            embedded = embedded + self.angle_embed(torch.stack([x[:, :, 1].sin(), x[:, :, 1].cos()], -1)) * mask
        geo = pair_geometry(x, mask) if (self.use_pair_bias or self.knn == "kstar") else None
        z = embedded + local_embedding(body.local_physics, x, mask, self.local_int, geo["kstar"] if self.knn == "kstar" else None)
        z = torch.cat([body.token.expand(b, -1, -1), z], dim=1)
        nt = body.num_tokens
        valid = torch.cat([torch.ones(b, nt, 1, dtype=torch.bool, device=x.device), mask], dim=1)
        bias = (~(valid & valid.transpose(1, 2))).repeat_interleave(body.num_heads, 0).float() * -1e9
        extra = self._pair_bias(x, mask, geo)
        if extra is not None:
            bias[:, nt:, nt:] = bias[:, nt:, nt:] + extra
        for layer in body.in_blocks:
            z = layer(z, mask=valid, attn_mask=bias)
        return body.norm(z) * valid, valid

    def _pair_bias(self, x, mask, geo):
        if not (self.use_int or self.use_pair_bias):
            return None
        me = (mask[:, :, None, :] & mask[:, None, :, :]).to(x.dtype)            # (B, N, N, 1)
        out = 0.0
        if self.use_int:
            with _no_autocast(x):
                f = lhc_pair_features(x[:, :, None, :], x[:, None, :, :], me)
            out = out + self.pet.body.interaction.mlp(f.to(x.dtype)) * me
        if self.use_pair_bias:
            out = out + self.pair_bias(geo["feat"].to(x.dtype)) * me
        b, n = x.shape[:2]
        return out.permute(0, 3, 1, 2).reshape(b * out.shape[-1], n, n).float()


def build_spec(cfg, flags):
    """Model spec from the training config (representation, model_size, periodic_embedding) and variant flags."""
    spec = spec_for(cfg)
    spec["features"] = 4 + (N_PID + 1 if flags.get("pid") else 0)
    for k in ("use_int", "local_int", "knn", "pair_bias"):
        spec[k] = flags.get(k, {"knn": "etaphi"}.get(k, False))
    if flags.get("phi_input", "periodic") == "none":
        spec["no_phi"], spec["periodic_embedding"] = True, False
    if flags.get("neighbors"):
        spec["neighbors"] = int(flags["neighbors"])
    return spec


def make_model(cfg, flags, seed):
    torch.manual_seed(seed)
    return SfEventPET(build_spec(cfg, flags))


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))
