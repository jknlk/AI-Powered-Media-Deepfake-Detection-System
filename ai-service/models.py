"""
Model definitions for deepfake detection.

Architecture:
  IMAGE  → EfficientNet-B4 (CNN spatial classifier)
  VIDEO  → EfficientNet-B4 (frame feature extractor) → LSTM (temporal classifier)

The CNN extracts a 1792-dim feature vector per frame.
The LSTM processes a sequence of N frame vectors to detect temporal inconsistencies.
"""

import torch
import torch.nn as nn
import timm


# ── CNN Spatial Classifier (Image + Video frames) ─────────────────────────────

class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-B4 fine-tuned for binary deepfake classification.
    Output: probability of being a deepfake (0.0 – 1.0)
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            num_classes=0,          # remove classifier head
            global_pool="avg"
        )
        feature_dim = self.backbone.num_features  # 1792 for B4

        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)   # (B, 1792)
        return self.classifier(features).squeeze(1)  # (B,)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw feature vector for LSTM input."""
        return self.backbone(x)       # (B, 1792)


# ── CNN → LSTM Temporal Classifier (Video) ────────────────────────────────────

class CnnLstmClassifier(nn.Module):
    """
    Two-stage video deepfake detector:

    Stage 1 — CNN (EfficientNet-B4):
        Extracts spatial feature vector from each video frame independently.
        Input:  (batch, seq_len, C, H, W)
        Output: (batch, seq_len, feature_dim)

    Stage 2 — Bidirectional LSTM:
        Processes the frame feature sequence to capture temporal patterns:
        - Unnatural blinking / eye movement
        - Head pose jitter
        - Lighting inconsistencies across frames
        - Mouth movement artifacts
        Input:  (batch, seq_len, feature_dim)
        Output: (batch,) — deepfake probability

    Why Bidirectional LSTM?
        Forward pass captures cause→effect patterns.
        Backward pass captures effect→cause patterns.
        Together they model the full temporal context of each frame.
    """
    def __init__(
        self,
        feature_dim: int = 1792,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.4,
        pretrained_cnn: bool = True
    ):
        super().__init__()

        # CNN feature extractor (shared weights across frames)
        self.cnn = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained_cnn,
            num_classes=0,
            global_pool="avg"
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,     # forward + backward
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Attention over time steps
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, C, H, W)
        returns: (batch,) deepfake probability
        """
        B, T, C, H, W = x.shape

        # Extract CNN features for each frame
        x_flat = x.view(B * T, C, H, W)          # (B*T, C, H, W)
        features = self.cnn(x_flat)               # (B*T, feature_dim)
        features = features.view(B, T, -1)        # (B, T, feature_dim)

        # LSTM temporal modeling
        lstm_out, _ = self.lstm(features)         # (B, T, hidden*2)

        # Attention pooling over time steps
        attn_weights = self.attention(lstm_out)   # (B, T, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        context = (attn_weights * lstm_out).sum(dim=1)  # (B, hidden*2)

        return self.classifier(context).squeeze(1)  # (B,)
