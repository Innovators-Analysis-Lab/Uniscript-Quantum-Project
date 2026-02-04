"""
Improved Proposed Model with better architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EfficientFeatureExtractor(nn.Module):
    """Efficient feature extractor"""

    def __init__(self):
        super(EfficientFeatureExtractor, self).__init__()

        self.conv_layers = nn.Sequential(
            # Stage 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Stage 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Stage 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )

    def forward(self, x):
        return self.conv_layers(x)


class LightweightTransformer(nn.Module):
    """Lightweight transformer encoder"""

    def __init__(self, d_model=128, nhead=4, num_layers=2):
        super(LightweightTransformer, self).__init__()

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=0.1,
                batch_first=True,
                activation='gelu'  # Better than ReLU
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ImprovedUniScriptQuantumModel(nn.Module):
    """Improved Proposed Model with better learning capability"""

    def __init__(self, config):
        super(ImprovedUniScriptQuantumModel, self).__init__()
        self.config = config

        # Feature extractor
        self.feature_extractor = EfficientFeatureExtractor()

        # Transformer
        self.transformer = LightweightTransformer(d_model=128, nhead=4, num_layers=2)

        # Quantum simulation layer
        self.quantum_layer = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.LayerNorm(128)
        )

        # Classification heads
        self.character_classifier = nn.Sequential(
            nn.Linear(256, 128),  # 128 (features) + 128 (quantum) = 256
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, config.NUM_CLASSES)
        )

        # Attention pooling
        self.attention_pool = nn.MultiheadAttention(
            embed_dim=128,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )

    def forward(self, x):
        batch_size = x.size(0)

        # Extract features
        features = self.feature_extractor(x)  # [batch, 128, 4, 4]

        # Prepare for transformer
        features_flat = features.view(batch_size, 128, -1).transpose(1, 2)  # [batch, 16, 128]

        # Apply transformer
        transformer_out = self.transformer(features_flat)  # [batch, 16, 128]

        # Attention pooling
        pooled, _ = self.attention_pool(
            transformer_out.mean(dim=1, keepdim=True),  # Query: global average
            transformer_out,  # Key
            transformer_out  # Value
        )
        pooled = pooled.squeeze(1)  # [batch, 128]

        # Quantum enhancement
        quantum_enhanced = self.quantum_layer(pooled)  # [batch, 128]

        # Combine features
        combined = torch.cat([pooled, quantum_enhanced], dim=1)  # [batch, 256]

        # Classification
        char_output = self.character_classifier(combined)

        return {
            'character': char_output,
            'features': combined
        }