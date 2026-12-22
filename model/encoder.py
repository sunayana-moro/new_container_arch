import torch
import torch.nn as nn
import torch.nn.functional as F
from blocks.pytorch_blocks.attention_blocks import MultiHeadAttention
from blocks.pytorch_blocks.core_blocks import ResidualBlock
from blocks.pytorch_blocks.gan_blocks import ModulatedConv2d

class Encoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 image encoder loaded via torch.hub."""

    def __init__(self,num_parts=422, dino_model="dinov2_vits14",dino_feature_dim=384):
        super().__init__()
        self.backbone = torch.hub.load(
            "facebookresearch/dinov2", dino_model)
        
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.queries = nn.Parameter(torch.randn(1, num_parts, dino_feature_dim))
        self.key_proj = nn.Linear(dino_feature_dim, dino_feature_dim)  # keys projected here
        self.attention = MultiHeadAttention(dino_feature_dim, num_heads=8, proj=False)
    def forward(self, x):
        out = self.backbone.forward_features(x)
        # Full image encoding: CLS token followed by all patch tokens.
        tokens = torch.cat(
            [out["x_norm_patchtokens"]],
            dim=1,
        )  # (B, 1 + N, 384)
        queries = self.queries.expand(tokens.shape[0], -1, -1)  # (B, num_parts, 384)
        keys = self.key_proj(tokens)  # (B, N, 384), projected in the encoder
        attn = self.attention(queries, keys, tokens)
        
        return attn               # (B, 3, 224, 224), in [0, 1]


class MotionVector(nn.Module):
    """LIA-style motion vector computed directly from the image.

    A conv encoder predicts one magnitude per learned motion direction; the
    directions are orthonormalised with QR on every forward pass:
        motion = sum_i a_i * d_i,   with <d_i, d_j> = 1 if i == j else 0
    """

    def __init__(self, motion_dim=512, num_directions=20, image_size=224,
                 channels=(32, 64, 128, 256, 512)):
        super().__init__()
        if num_directions > motion_dim:
            raise ValueError("num_directions must be <= motion_dim to be orthogonal")
        stride = 2 ** len(channels)
        if image_size % stride != 0:
            raise ValueError(f"image_size must be divisible by {stride}")

        blocks, in_ch = [], 3
        for out_ch in channels:  # each block halves the resolution: 224 -> 7
            blocks.append(ResidualBlock(in_ch, out_ch, stride=2))
            in_ch = out_ch
        self.image_encoder = nn.Sequential(*blocks)
        # Full-size conv instead of average pooling, which would discard position.
        self.to_latent = nn.Conv2d(in_ch, motion_dim, kernel_size=image_size // stride)
        self.to_magnitude = nn.Sequential(
            nn.Linear(motion_dim, motion_dim),
            nn.ReLU(),
            nn.Linear(motion_dim, num_directions),
        )
        self.weight = nn.Parameter(torch.randn(motion_dim, num_directions))

    def directions(self):
        q, _ = torch.linalg.qr(self.weight)  # (motion_dim, M), orthonormal columns
        return q.T                           # (M, motion_dim)

    def forward(self, image):
        # image: (B, 3, image_size, image_size)
        latent = self.to_latent(self.image_encoder(image)).flatten(1)  # (B, motion_dim)
        magnitudes = self.to_magnitude(latent)                         # (B, M)
        motion = magnitudes @ self.directions()                        # (B, motion_dim)
        return motion, magnitudes


class MotionMap(nn.Module):
    """Spatial map generated from the motion vector alone.

    A learned constant grid goes through modulated convs styled by the motion
    vector. No appearance enters here; the decoder adds it.
    """

    def __init__(self, height=16, width=16, feature_dim=384, motion_dim=512, channels=256):
        super().__init__()
        if height % 4 != 0 or width % 4 != 0:
            raise ValueError("height and width must be divisible by 4")
        self.const = nn.Parameter(torch.randn(1, channels, height // 4, width // 4))
        self.conv1 = ModulatedConv2d(channels, channels, 3, motion_dim)     # h/4, w/4
        self.conv2 = ModulatedConv2d(channels, channels, 3, motion_dim)     # h/2, w/2
        self.conv3 = ModulatedConv2d(channels, feature_dim, 3, motion_dim)  # h, w

    def forward(self, motion):
        # motion: (B, motion_dim), used as the style.
        x = self.const.expand(motion.shape[0], -1, -1, -1)
        x = F.leaky_relu(self.conv1(x, motion), 0.2)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = F.leaky_relu(self.conv2(x, motion), 0.2)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv3(x, motion)  # (B, feature_dim, h, w)


class Decoder(nn.Module):
    """Fills the motion map with appearance from the tokens, then decodes an image."""

    def __init__(self, feature_dim=384, out_channels=3, num_heads=8):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.attention = MultiHeadAttention(feature_dim, num_heads=num_heads)
        # GroupNorm + LeakyReLU matter: with plain ReLU the output ignored both inputs.
        # The map matches DINOv2's 16x16 patch grid; x1.75 then 3 x2 gives x14 = 224.
        layers = [nn.Upsample(scale_factor=1.75, mode="bilinear", align_corners=False)]  # 16 -> 28
        in_ch = feature_dim
        for out_ch in (256, 128, 64):  # 28 -> 56 -> 112 -> 224
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.LeakyReLU(0.2),
            ]
            in_ch = out_ch
        self.up = nn.Sequential(*layers, nn.Conv2d(in_ch, out_channels, 3, padding=1))

    def forward(self, motion_map, tokens):
        # motion_map: (B, C, h, w) gives the queries; tokens: (B, N, C) are key and value.
        B, C, H, W = motion_map.shape
        queries = self.norm(motion_map.flatten(2).transpose(1, 2))  # (B, h*w, C)
        x = self.attention(queries, tokens, tokens)                 # (B, h*w, C)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return torch.sigmoid(self.up(x))                            # (B, 3, 14h, 14w), in [0, 1]


class MotionTransfer(nn.Module):
    """Source-image appearance arranged by the driving image's motion."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.motion = MotionVector()
        self.motion_map = MotionMap()
        self.decoder = Decoder()

    def forward(self, source, driving):
        tokens = self.encoder(source)            # (B, num_parts, 384)
        motion, _ = self.motion(driving)         # (B, 512)
        motion_map = self.motion_map(motion)     # (B, 384, 16, 16)
        return self.decoder(motion_map, tokens)  # (B, 3, 224, 224)


if __name__ == "__main__":
    from pathlib import Path
    from blocks.visualized.visualize_torch import visualize

    model = MotionTransfer().eval()
    model.requires_grad_(False)  # trace only: the tracer's FLOP counter fails on expanded Parameters
    source, driving = torch.randn(1, 3, 224, 224), torch.randn(1, 3, 224, 224)
    print(model(source, driving).shape)

    out_dir = Path(__file__).resolve().parent.parent / "visualizations"
    out_dir.mkdir(exist_ok=True)
    print(visualize(model, source, driving, path=str(out_dir / "combined.html"),
                    title="MotionTransfer", torchvista=False))
    print(visualize(model.motion, driving, path=str(out_dir / "motion_vector.html"),
                    title="MotionVector", torchvista=False))
