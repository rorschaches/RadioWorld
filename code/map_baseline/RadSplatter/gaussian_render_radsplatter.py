"""Beam-domain RadSplatter renderer with dynamic batch and scatterer counts."""
import torch
from torch import nn
if __package__:
    from .sh_utils import eval_sh
    from .utils import build_scaling_rotation
else:
    from sh_utils import eval_sh
    from utils import build_scaling_rotation


class GaussRenderer(nn.Module):
    def __init__(self, bs_location, white_bkgd=True, n_beams=8, beam_grid=(2, 4)):
        super().__init__()
        if len(beam_grid) != 2 or min(beam_grid) < 1 or beam_grid[0] * beam_grid[1] != n_beams:
            raise ValueError("beam_grid must have two positive dimensions with product n_beams")
        self.white_bkgd = white_bkgd
        self.n_beams = n_beams
        self.register_buffer("bs", bs_location)
        grid = torch.cartesian_prod(*(torch.arange(n, device=bs_location.device) for n in beam_grid))
        self.register_buffer("rsrp_coord", grid.float())
        self.register_buffer("frequencies", 2.0 ** torch.arange(10, device=bs_location.device))

    def forward(self, model, position_grid, eval=False):
        selection, logits = model.get_selection_matrix_eval if eval else model.get_selection_matrix
        base, means, bias, bb = model.positions(selection)
        opacity, phase_opacity = model.get_opacity
        shs, phase = model.get_features
        project, conic, attenuate = model.get_project
        delta = means[None] - position_grid[:, None]
        depth = delta.norm(dim=-1)
        directions = delta / depth.clamp_min(1e-8)[..., None]
        # Degree zero is independent of direction and initially has a singleton batch.
        signal = eval_sh(model.active_sh_degree, shs.transpose(1, 2)[None], directions)
        signal = (signal + 0.5).clamp_min(0).expand(len(position_grid), -1, -1)
        signal = signal * torch.exp(1j * phase)

        direction = self.bs - means
        angles = direction[:, None] * self.frequencies[None, :, None]
        encoding = torch.stack((angles.sin(), angles.cos()), dim=2).flatten(1)
        attenuation = attenuate(torch.cat((direction, encoding), dim=1))

        transform = build_scaling_rotation(model.get_scaling, model.get_rotation)
        cov = transform @ transform.transpose(1, 2)
        factor = conic(cov.flatten(1)).reshape(-1, 2, 2)
        centres = project(means) * self.rsrp_coord.amax(dim=0)
        offsets = self.rsrp_coord[None] - centres[:, None]
        # A squared norm ensures nonnegative Gaussian exponents before negation.
        distance2 = (offsets @ factor).square().sum(-1)
        weights = torch.exp(-0.001 * distance2)
        alpha = (opacity * attenuation * weights).clamp(max=0.99) * torch.exp(1j * phase_opacity)

        order = depth.argsort(1).unsqueeze(-1).expand(-1, -1, self.n_beams)
        alpha = alpha.expand(len(position_grid), -1, -1).gather(1, order)
        signal = signal.gather(1, order)
        transmittance = torch.cat((torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]), dim=1).cumprod(1)
        contribution = transmittance * alpha
        field = (contribution * signal).sum(1)
        if self.white_bkgd:
            field = field + (1 - contribution.sum(1))
        return field.abs().square(), means, base, bias, bb, selection, logits
