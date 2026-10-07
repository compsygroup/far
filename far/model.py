"""Frozen DINOv3 backbone with a per-region attention head for face-region visibility."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

REGIONS = ["lbrow", "rbrow", "leye", "reye", "nose", "mouth"]
DINO_NAME = "vit_base_patch16_dinov3.lvd1689m"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DinoV3OcclusionNet(nn.Module):
    def __init__(self, freeze_backbone=True, dropout=0.3, n_regions=len(REGIONS),
                 model_name=DINO_NAME, tap=None, unfreeze_last_n=0):
        # tap: None uses the last block; "last4" or a list of indices mean-pools those blocks.
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 5)
        self.depth = len(self.backbone.blocks)
        if tap == "last4":
            self.tap = list(range(self.depth - 4, self.depth))
        elif tap is None:
            self.tap = None
        else:
            self.tap = list(tap)
        C = self.backbone.embed_dim
        self.frozen = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
        self.unfreeze_last_n = unfreeze_last_n
        if unfreeze_last_n > 0:
            for blk in self.backbone.blocks[-unfreeze_last_n:]:
                for p in blk.parameters():
                    p.requires_grad = True
            if getattr(self.backbone, "norm", None) is not None:
                for p in self.backbone.norm.parameters():
                    p.requires_grad = True
            self.frozen = False
            self.backbone.train()
        self.norm = nn.LayerNorm(C)
        self.attn = nn.Linear(C, n_regions)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(C, 1) for _ in range(n_regions)])
        self.n_regions = n_regions

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def _patch_tokens(self, x):
        if self.tap is None:
            tok = self.backbone.forward_features(x)
            return tok[:, self.n_prefix:]
        maps = self.backbone.forward_intermediates(
            x, indices=self.tap, norm=True, output_fmt="NCHW", intermediates_only=True)
        m = torch.stack(maps, 0).mean(0)
        B, C, H, W = m.shape
        return m.flatten(2).transpose(1, 2)

    def forward(self, x, return_attn=False):
        if self.frozen:
            with torch.no_grad():
                tok = self._patch_tokens(x)
        else:
            tok = self._patch_tokens(x)
        patches = self.norm(tok)
        a = F.softmax(self.attn(patches), dim=1)
        pooled = torch.einsum("bnr,bnc->brc", a, patches)
        pooled = self.drop(pooled)
        logits = torch.cat([self.heads[r](pooled[:, r]) for r in range(self.n_regions)], dim=1)
        return (logits, a) if return_attn else logits
