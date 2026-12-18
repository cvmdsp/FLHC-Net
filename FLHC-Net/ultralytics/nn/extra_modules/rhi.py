"""FCM with spatially constrained node-region hypergraph message passing."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv
from .block import FCM


class RegionHypergraph(nn.Module):
    """N spatial nodes and grid_size**2 soft region hyperedges, no NxN matrix.

    Coordinates use normalized feature-cell centers. Pooling coordinates with
    the same operator as features also supports rectangular/dynamic inputs.
    """

    def __init__(self, channels, embed_dim=32, grid_size=8,
                 temperature=0.2, spatial_weight=2.0, mode="full"):
        super().__init__()
        if embed_dim < 1 or grid_size < 1 or temperature <= 0 or spatial_weight < 0:
            raise ValueError("Invalid region hypergraph configuration")
        self.grid_size = int(grid_size)
        self.temperature = float(temperature)
        self.spatial_weight = float(spatial_weight)
        self.mode = str(mode)
        if self.mode not in {"full", "no_spatial", "uniform", "node_only"}:
            raise ValueError(f"Unknown hypergraph ablation mode: {self.mode}")
        self.input_proj = nn.Conv2d(channels, embed_dim, 1, bias=False)
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value = nn.Linear(embed_dim, embed_dim, bias=False)
        self.edge_update = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.SiLU())
        self.output_proj = nn.Conv2d(embed_dim, channels, 1, bias=False)

    def __setstate__(self, state):
        """Pre-ablation checkpoints used the full hypergraph mechanism."""
        super().__setstate__(state)
        if not hasattr(self, "mode"):
            self.mode = "full"

    def forward(self, x):
        projected = self.input_proj(x)
        batch, dim, height, width = projected.shape
        # Avoid duplicated pooling bins if a feature axis is smaller than 8.
        grid_h, grid_w = min(height, self.grid_size), min(width, self.grid_size)
        nodes = projected.flatten(2).transpose(1, 2)
        regions = F.adaptive_avg_pool2d(projected, (grid_h, grid_w))
        regions = regions.flatten(2).transpose(1, 2)
        q, k, v = self.query(nodes), self.key(regions), self.value(nodes)
        # FP32 softmax and degree normalization under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            yy, xx = torch.meshgrid(
                (torch.arange(height, device=x.device, dtype=torch.float32) + 0.5) / height,
                (torch.arange(width, device=x.device, dtype=torch.float32) + 0.5) / width,
                indexing="ij")
            position_map = torch.stack((xx, yy), dim=0).unsqueeze(0)
            node_position = position_map.flatten(2).transpose(1, 2)
            region_position = F.adaptive_avg_pool2d(
                position_map, (grid_h, grid_w)).flatten(2).transpose(1, 2)
            spatial_distance = (node_position.unsqueeze(2) -
                                region_position.unsqueeze(1)).square().sum(-1)
            logits = torch.matmul(F.normalize(q.float(), dim=-1),
                                  F.normalize(k.float(), dim=-1).transpose(1, 2))
            logits = logits / self.temperature
            if self.mode == "no_spatial":
                pass
            else:
                logits = logits - self.spatial_weight * spatial_distance
            if self.mode == "uniform":
                incidence = torch.full_like(logits, 1.0 / logits.shape[-1])
            else:
                incidence = logits.softmax(dim=-1)  # B,N,M; row sums == 1
            degree = incidence.sum(dim=1).unsqueeze(-1).clamp_min(1e-6)
            edges = torch.matmul(incidence.transpose(1, 2), v.float()) / degree
        if self.mode != "node_only":
            edges = self.edge_update(edges.to(nodes.dtype))
        else:
            # Keep node-to-hyperedge aggregation and feedback, but remove the
            # learnable hyperedge update transform.
            edges = edges.to(nodes.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            message = torch.matmul(incidence, edges.float())
        message = message.transpose(1, 2).reshape(batch, dim, height, width)
        return self.output_proj(message.to(projected.dtype))


class RHI(nn.Module):
    """Input shortcut + original local FCM + small hypergraph residual.

    YAML arguments after c2: embed_dim, grid_size, gamma_init,
    temperature, spatial_weight, hyper_mode, FCM split ratio, and cross-fusion
    flag. c1/c2 are injected by parse_model.
    """

    def __init__(self, c1, c2, embed_dim=32, grid_size=8,
                 gamma_init=1e-3, temperature=0.2, spatial_weight=2.0,
                 hyper_mode="full", fcm_split_ratio=0.25,
                 fcm_cross_fusion=True):
        super().__init__()
        self.local = FCM(c1, c1, fcm_split_ratio, fcm_cross_fusion)
        self.hypergraph = RegionHypergraph(c1, embed_dim, grid_size,
                                           temperature, spatial_weight, hyper_mode)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.output_proj = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()

    def forward(self, x):
        return self.output_proj(x + self.local(x) + self.gamma * self.hypergraph(x))
