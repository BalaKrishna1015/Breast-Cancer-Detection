"""Vision Transformer (ViT-Base/16) classifier for breast thermography."""

import sys
from pathlib import Path

import timm
import torch
import torch.nn as nn

try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    load_safetensors = None

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import MODEL_NAME, PRETRAINED, NUM_CLASSES, DROP_RATE, FREEZE_BACKBONE, MODELS_DIR


class BreastCancerViT(nn.Module):
    """ViT-Base/16 backbone paired with a two-layer binary classification head."""

    def __init__(self, model_name=MODEL_NAME, pretrained=PRETRAINED, num_classes=NUM_CLASSES,
                 drop_rate=DROP_RATE, freeze_backbone=FREEZE_BACKBONE):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        # Prefer local safetensors weights when available (for offline environments)
        weights_path = MODELS_DIR / "vit_pretrained.safetensors"
        if not weights_path.exists():
            weights_path = Path("results/models/vit_pretrained.safetensors")

        use_local_weights = weights_path.exists() and load_safetensors is not None
        self.backbone = timm.create_model(
            model_name, pretrained=(pretrained and not use_local_weights),
            num_classes=0, drop_rate=drop_rate,
        )

        if use_local_weights:
            print(f"[INFO] Loading local pretrained weights from {weights_path}")
            missing, _ = self.backbone.load_state_dict(load_safetensors(weights_path), strict=False)
            if missing:
                print(f"[WARNING] Missing keys while loading local weights: {len(missing)}")

        self.feature_dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(p=drop_rate),
            nn.Linear(self.feature_dim, 256),
            nn.GELU(),
            nn.Dropout(p=drop_rate),
            nn.Linear(256, num_classes),
        )

        if freeze_backbone:
            self._freeze_backbone()

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\n[MODEL] {model_name} | Feature dim: {self.feature_dim} | "
              f"Total params: {total_params:,} | Trainable: {trainable_params:,}")

    def _freeze_backbone(self):
        """Freeze ViT backbone weights so only the classifier head trains."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all backbone layers for full end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        """Return class logits of shape (B, num_classes) for input (B, 3, 224, 224)."""
        return self.classifier(self.backbone(x))

    def get_attention_maps(self, x):
        """Extract self-attention weights from the final transformer block."""
        x = self.backbone.patch_embed(x)
        cls_token = self.backbone.cls_token.expand(x.shape[0], -1, -1)
        x = self.backbone.pos_drop(torch.cat((cls_token, x), dim=1) + self.backbone.pos_embed)

        attn_weights = None
        for block in self.backbone.blocks:
            x_norm = block.norm1(x)
            B, N, C = x_norm.shape
            n_heads = block.attn.num_heads
            qkv = block.attn.qkv(x_norm).reshape(B, N, 3, n_heads, C // n_heads).permute(2, 0, 3, 1, 4)
            q, k, _ = qkv.unbind(0)
            attn_weights = ((q @ k.transpose(-2, -1)) * (C // n_heads) ** -0.5).softmax(dim=-1)
            x = block(x)
        return attn_weights


def build_model(**kwargs):
    """Instantiate a BreastCancerViT model."""
    return BreastCancerViT(**kwargs)


if __name__ == "__main__":
    model = build_model(pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    print(f"Forward test output shape: {out.shape}")
