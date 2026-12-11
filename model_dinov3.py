"""DINOv3 ViT-B/16 slice-attention architecture (copied from the supplied training script)."""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class CovidDinoSliceAttention(nn.Module):
    """Encode each valid slice with DINOv3 and pool features within each scan."""

    def __init__(self, backbone, slice_chunk_size=8, use_checkpoint=True):
        super().__init__()
        if slice_chunk_size < 1:
            raise ValueError("slice_chunk_size must be positive")
        self.backbone = backbone
        self.slice_chunk_size = slice_chunk_size
        self.use_checkpoint = use_checkpoint
        width = backbone.config.hidden_size
        self.slice_score = nn.Sequential(
            nn.Linear(width, 128),
            nn.Tanh(),
            nn.Linear(128, 1, bias=False),
        )
        self.classifier = nn.Sequential(
            nn.Linear(width, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )

    def _encode_slices(self, images):
        tokens = self.backbone(pixel_values=images, return_dict=True).last_hidden_state
        return tokens[:, 0, :].contiguous()  # One CLS embedding per slice.

    def forward(self, images, lengths):
        # images [B, T_max, 3, H, W]; lengths holds the valid count per scan.
        scan_embeddings = []
        for scan, length in zip(images, lengths.tolist()):
            chunks = []
            for chunk in scan[:length].split(self.slice_chunk_size):
                if self.training and self.use_checkpoint and torch.is_grad_enabled():
                    features = checkpoint(self._encode_slices, chunk, use_reentrant=False)
                else:
                    features = self._encode_slices(chunk)
                chunks.append(features)

            features = torch.cat(chunks, dim=0)             # [T_i, 768]
            scores = self.slice_score(features)             # [T_i, 1]
            weights = torch.softmax(scores.float(), dim=0)  # Sum to one within this scan.
            scan_embeddings.append((weights * features).sum(dim=0))

        return self.classifier(torch.stack(scan_embeddings))  # [B, 2], COVID first.

def build_model(args):
    """Build the architecture from config only; fine-tuned weights load separately."""
    from transformers import AutoConfig, AutoModel

    backbone_config = AutoConfig.from_pretrained(args.dino_config)
    if (backbone_config.model_type, backbone_config.hidden_size,
            backbone_config.patch_size) != ("dinov3_vit", 768, 16):
        raise ValueError("--dino-config must describe a DINOv3 ViT-B/16 architecture")
    backbone = AutoModel.from_config(backbone_config)
    return CovidDinoSliceAttention(
        backbone, slice_chunk_size=args.slice_chunk_size,
        use_checkpoint=False,
    )
