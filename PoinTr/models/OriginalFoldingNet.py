import math
import torch
import torch.nn as nn

from .build import MODELS
from extensions.chamfer_dist import (
    ChamferDistanceL1,
    ChamferDistanceL1Max,
    ChamferDistanceL2,
)


def _compute_knn_and_covariance(xyz, k, mask_zero_points=False):
    """Build the K-NN neighborhood graph and per-point 3x3 local sample covariance.

    Matches the official MERL FoldingNet preprocessing (``prepare_data.py``):
    - Excludes self from each point's ``k`` nearest neighbors (default ``k=16``).
    - Computes the unbiased (``ddof=1``) 3x3 covariance matrix over each point's
      ``k`` nearest neighbors and flattens it to 9 features.

    Args:
        xyz: ``(B, N, 3)`` input point coordinates.
        k: number of nearest neighbors per point.
        mask_zero_points: if True, treat exact ``(0, 0, 0)`` padded rows as
            invalid so they are excluded from neighbor queries and covariance.

    Returns:
        idx: ``(B, N, k_eff)`` long tensor of neighbor indices.
        cov: ``(B, N, 9)`` local covariance features.
        valid_mask: ``(B, N)`` bool mask if ``mask_zero_points`` else ``None``.
        edge_valid: ``(B, N, k_eff)`` bool mask if ``mask_zero_points`` else ``None``.
    """
    bs, num_points, _ = xyz.shape
    if num_points < 2:
        raise ValueError(f'OriginalFoldingNet requires at least 2 input points, got {num_points}')
    k_eff = min(int(k), num_points - 1)

    with torch.no_grad():
        pts = xyz.detach()
        dist = torch.cdist(pts, pts, p=2).pow(2)
        diag_idx = torch.arange(num_points, device=pts.device)
        dist[:, diag_idx, diag_idx] = float('inf')

        if mask_zero_points:
            valid_mask = (pts != 0).any(dim=-1)  # (B, N)
            dist = dist.masked_fill(~valid_mask.unsqueeze(1), float('inf'))
            top_dists, idx = torch.topk(dist, k=k_eff, dim=-1, largest=False)
            edge_valid = torch.isfinite(top_dists) & valid_mask.unsqueeze(-1)  # (B, N, k_eff)
        else:
            valid_mask = None
            edge_valid = None
            _, idx = torch.topk(dist, k=k_eff, dim=-1, largest=False)

        batch_idx = torch.arange(bs, device=pts.device).view(bs, 1, 1)
        neighbors = pts[batch_idx, idx]  # (B, N, k_eff, 3)

        if mask_zero_points:
            weights = edge_valid.to(pts.dtype).unsqueeze(-1)  # (B, N, k_eff, 1)
            counts = weights.sum(dim=2, keepdim=True)  # (B, N, 1, 1)
            mean = (neighbors * weights).sum(dim=2, keepdim=True) / counts.clamp_min(1.0)
            centered = (neighbors - mean) * weights
            denom = (counts - 1.0).clamp_min(1.0)
            cov = torch.matmul(centered.transpose(-1, -2), centered) / denom
            cov = cov.reshape(bs, num_points, 9)
            cov_valid = (counts.squeeze(-1).squeeze(-1) > 1.0) & valid_mask
            cov = cov * cov_valid.unsqueeze(-1).to(pts.dtype)
        else:
            mean = neighbors.mean(dim=2, keepdim=True)
            centered = neighbors - mean
            denom = float(max(k_eff - 1, 1))
            cov = torch.matmul(centered.transpose(-1, -2), centered) / denom
            cov = cov.reshape(bs, num_points, 9)

    return idx, cov, valid_mask, edge_valid


def _local_graph_max_pool(x, idx, symmetric=True, include_self=False, valid_mask=None, edge_valid=None):
    """Graph-based local max-pooling over the K-NN adjacency graph.

    Matches MERL FoldingNet's ``GraphPooling (mode: MAX)`` on the symmetric
    undirected K-NN graph (``knn_search(..., symmetric=True)`` + ``edges2A(..., mode='M')``).
    Uses a finite sentinel when masking invalid padded points so backward passes
    never encounter ``-inf``.
    """
    bs, num_points, channels = x.shape
    k_eff = idx.size(-1)
    batch_idx = torch.arange(bs, device=x.device).view(bs, 1, 1)

    neighbors = x[batch_idx, idx]  # (B, N, k_eff, C)

    if edge_valid is None:
        out = neighbors.max(dim=2).values  # (B, N, C)
        if symmetric:
            dst = idx.reshape(bs, num_points * k_eff).unsqueeze(-1).expand(-1, -1, channels)
            src = x.unsqueeze(2).expand(bs, num_points, k_eff, channels).reshape(bs, num_points * k_eff, channels)
            out = out.scatter_reduce(1, dst, src, reduce='amax', include_self=True)
        if include_self:
            out = torch.maximum(out, x)
        return out

    neg_fill = x.detach().amin() - 1.0
    edge_mask = edge_valid.unsqueeze(-1)  # (B, N, k_eff, 1)
    neighbors_masked = torch.where(edge_mask, neighbors, neg_fill)
    out = neighbors_masked.max(dim=2).values  # (B, N, C)
    has_neighbor = edge_valid.any(dim=2)  # (B, N)

    if symmetric:
        dst = idx.reshape(bs, num_points * k_eff)
        dst_exp = dst.unsqueeze(-1).expand(-1, -1, channels)
        src = x.unsqueeze(2).expand(bs, num_points, k_eff, channels)
        src_masked = torch.where(edge_mask, src, neg_fill).reshape(bs, num_points * k_eff, channels)
        out = out.scatter_reduce(1, dst_exp, src_masked, reduce='amax', include_self=True)

        rev_valid = torch.zeros((bs, num_points), device=x.device, dtype=torch.int32)
        rev_valid.scatter_add_(1, dst, edge_valid.reshape(bs, num_points * k_eff).to(torch.int32))
        has_neighbor = has_neighbor | (rev_valid > 0)

    if include_self:
        self_vals = torch.where(valid_mask.unsqueeze(-1), x, neg_fill)
        out = torch.maximum(out, self_vals)
        has_neighbor = has_neighbor | valid_mask

    keep_mask = (has_neighbor & valid_mask).unsqueeze(-1)
    return torch.where(keep_mask, out, torch.zeros_like(out))


@MODELS.register_module()
class OriginalFoldingNet(nn.Module):
    """Faithful PyTorch port of the original FoldingNet (Yang et al., CVPR 2018).

    Architecture aligned with the paper (arXiv:1712.07262v2) and official MERL
    implementation (``merlresearch/FoldingNet``):
    - **Graph-based Encoder** (no BatchNorm):
      ``[xyz (3), local_cov (9)]`` -> 3-layer MLP ``12 -> 64 -> 64 -> 64`` (ReLU)
      -> LocalMaxPooling -> ``64 -> 128`` (ReLU)
      -> LocalMaxPooling -> ``128 -> 1024``
      -> GlobalMaxPooling -> ``1024 -> 512 (ReLU) -> 512`` (codeword).
    - **Folding-based Decoder** (no BatchNorm):
      Regular 2D grid on ``[-grid_range, grid_range]^2`` (default ``[-0.3, 0.3]^2``,
      adapted to ``grid_size x grid_size = num_pred`` for PCN completion)
      -> 1st folding MLP ``(C+2) -> 512 -> 512 -> 3`` (ReLU on hidden layers)
      -> 2nd folding MLP ``(C+3) -> 512 -> 512 -> 3`` (ReLU on hidden layers).
    - **Loss** (Eq. 1 in paper):
      Default ``cd_l1_max`` computes per-sample
      ``max(mean_p2g(sqrt(d^2 + eps)), mean_g2p(sqrt(d^2 + eps)))`` on the final
      folded output ``fd2`` (with ``sparse_loss = 0`` for ``runner.py`` compatibility).
    """

    def __init__(self, config):
        super().__init__()
        self.num_pred = int(getattr(config, 'num_pred', 16384))
        self.encoder_channel = int(getattr(config, 'encoder_channel', 512))
        self.k = int(getattr(config, 'k', 16))
        self.grid_range = float(getattr(config, 'grid_range', 0.3))
        self.symmetric_graph = bool(getattr(config, 'symmetric_graph', True))
        self.include_self_in_pool = bool(getattr(config, 'include_self_in_pool', False))
        self.mask_zero_points = bool(getattr(config, 'mask_zero_points', False))
        self.loss_type = str(getattr(config, 'loss_type', 'cd_l1_max')).lower()
        self.loss_eps = float(getattr(config, 'loss_eps', 1e-6))

        self.grid_size = int(math.isqrt(self.num_pred))
        if self.grid_size * self.grid_size != self.num_pred:
            raise ValueError(
                f'OriginalFoldingNet requires num_pred to be a perfect square '
                f'for a 2D regular grid, got num_pred={self.num_pred}'
            )

        # Graph-based Encoder (exact MERL FoldingNet layers, no BatchNorm)
        self.encoder_mlp1 = nn.Sequential(
            nn.Linear(12, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.graph_mlp1 = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
        )
        self.graph_mlp2 = nn.Linear(128, 1024)
        self.codeword_mlp = nn.Sequential(
            nn.Linear(1024, self.encoder_channel),
            nn.ReLU(inplace=True),
            nn.Linear(self.encoder_channel, self.encoder_channel),
        )

        # Folding-based Decoder (exact MERL FoldingNet layers, no BatchNorm)
        self.folding1 = nn.Sequential(
            nn.Linear(self.encoder_channel + 2, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 3),
        )
        self.folding2 = nn.Sequential(
            nn.Linear(self.encoder_channel + 3, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 3),
        )

        # Canonical 2D grid in [-grid_range, grid_range]^2 stored as a device-safe buffer
        lin = torch.linspace(-self.grid_range, self.grid_range, steps=self.grid_size, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(lin, lin, indexing='xy')
        folding_grid = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1).unsqueeze(0)  # (1, M, 2)
        self.register_buffer('folding_grid', folding_grid)

        self.build_loss_func()

    def build_loss_func(self):
        if self.loss_type == 'cd_l1_max':
            self.loss_func = ChamferDistanceL1Max(eps=self.loss_eps)
        elif self.loss_type == 'cd_l1':
            self.loss_func = ChamferDistanceL1()
        elif self.loss_type == 'cd_l2':
            self.loss_func = ChamferDistanceL2()
        else:
            raise ValueError(
                f"Unsupported loss_type='{self.loss_type}'. Expected one of: 'cd_l1_max', 'cd_l1', 'cd_l2'."
            )

    def get_loss(self, ret, gt, epoch=0):
        pred_fine = ret[-1].contiguous()
        gt = gt.contiguous()
        loss_fine = self.loss_func(pred_fine, gt)
        loss_coarse = torch.zeros_like(loss_fine)
        return loss_coarse, loss_fine

    def encode(self, xyz):
        """Encode ``(B, N, 3)`` point clouds into ``(B, encoder_channel)`` codewords."""
        idx, cov, valid_mask, edge_valid = _compute_knn_and_covariance(
            xyz, k=self.k, mask_zero_points=self.mask_zero_points
        )
        feat = torch.cat([xyz, cov], dim=-1)  # (B, N, 12)
        if valid_mask is not None:
            feat = feat * valid_mask.unsqueeze(-1).to(feat.dtype)

        feat = self.encoder_mlp1(feat)  # (B, N, 64)
        feat = _local_graph_max_pool(
            feat,
            idx,
            symmetric=self.symmetric_graph,
            include_self=self.include_self_in_pool,
            valid_mask=valid_mask,
            edge_valid=edge_valid,
        )

        feat = self.graph_mlp1(feat)  # (B, N, 128)
        feat = _local_graph_max_pool(
            feat,
            idx,
            symmetric=self.symmetric_graph,
            include_self=self.include_self_in_pool,
            valid_mask=valid_mask,
            edge_valid=edge_valid,
        )

        feat = self.graph_mlp2(feat)  # (B, N, 1024)

        if valid_mask is not None:
            neg_fill = feat.detach().amin() - 1.0
            masked_feat = torch.where(valid_mask.unsqueeze(-1), feat, neg_fill)
            global_feat = masked_feat.max(dim=1).values  # (B, 1024)
            has_any_valid = valid_mask.any(dim=1, keepdim=True)
            global_feat = torch.where(has_any_valid, global_feat, torch.zeros_like(global_feat))
        else:
            global_feat = feat.max(dim=1).values  # (B, 1024)

        codeword = self.codeword_mlp(global_feat)  # (B, encoder_channel)
        return codeword

    def decode(self, codeword):
        """Decode ``(B, encoder_channel)`` codewords via two sequential 2D folding stages."""
        bs = codeword.size(0)
        num_sample = self.grid_size * self.grid_size

        code_rep = codeword.unsqueeze(1).expand(bs, num_sample, self.encoder_channel)
        grid = self.folding_grid.to(device=codeword.device, dtype=codeword.dtype).expand(bs, num_sample, 2)

        y1 = torch.cat([grid, code_rep], dim=-1)  # (B, M, C + 2)
        fd1 = self.folding1(y1)  # (B, M, 3)

        z1 = torch.cat([fd1, code_rep], dim=-1)  # (B, M, C + 3)
        fd2 = self.folding2(z1)  # (B, M, 3)
        return fd1.contiguous(), fd2.contiguous()

    def forward(self, xyz):
        codeword = self.encode(xyz)
        fd1, fd2 = self.decode(codeword)
        return (fd1, fd2)
