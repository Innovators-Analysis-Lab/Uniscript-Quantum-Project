"""
Simple, working models that guarantee no memory issues
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleBaselineModel(nn.Module):
    """Simple but effective baseline model"""

    def __init__(self, config):
        super(SimpleBaselineModel, self).__init__()

        # Feature extractor
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Layer 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            # Layer 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # LSTM for sequence modeling
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),  # 128 * 2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, config.NUM_CLASSES)
        )

    def forward(self, x):
        # Extract features
        features = self.features(x)  # [batch, 256, 1, 1]

        # Prepare for LSTM
        features = features.view(features.size(0), 1, -1)  # [batch, 1, 256]

        # LSTM processing
        lstm_out, _ = self.lstm(features)  # [batch, 1, 256]
        lstm_out = lstm_out.squeeze(1)  # [batch, 256]

        # Classify
        output = self.classifier(lstm_out)  # [batch, num_classes]

        return output


class SimpleProposedModel(nn.Module):
    """Simple but effective proposed model"""

    def __init__(self, config):
        super(SimpleProposedModel, self).__init__()

        # Multi-scale feature extractor
        self.scale1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.scale2 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.scale3 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=128,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )

        # Quantum-inspired layer
        self.quantum_layer = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        # Multi-task outputs
        self.character_classifier = nn.Sequential(
            nn.Linear(256, 128),  # 128 + 128 from quantum
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, config.NUM_CLASSES)
        )

        self.script_classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 7)  # 7 script types
        )

    def forward(self, x):
        # Multi-scale feature extraction
        f1 = self.scale1(x)
        f2 = self.scale2(x)
        f3 = self.scale3(x)

        # Resize to same dimensions
        target_size = f1.shape[2:]
        f2 = F.interpolate(f2, size=target_size, mode='bilinear', align_corners=False)
        f3 = F.interpolate(f3, size=target_size, mode='bilinear', align_corners=False)

        # Concatenate features
        combined = torch.cat([f1, f2, f3], dim=1)

        # Feature fusion
        fused = self.fusion(combined)  # [batch, 128, 1, 1]
        fused = fused.view(fused.size(0), 1, -1)  # [batch, 1, 128]

        # Attention
        attended, _ = self.attention(fused, fused, fused)
        attended = attended.squeeze(1)  # [batch, 128]

        # Quantum enhancement
        quantum = self.quantum_layer(attended)  # [batch, 128]

        # Combine
        final_features = torch.cat([attended, quantum], dim=1)  # [batch, 256]

        # Outputs
        character_output = self.character_classifier(final_features)
        script_output = self.script_classifier(final_features)

        return {
            'character': character_output,
            'script': script_output
        }


# Create factory function
def create_model(model_name, config):
    """Factory function to create models"""
    if model_name == 'baseline':
        return SimpleBaselineModel(config)
    elif model_name == 'proposed':
        return SimpleProposedModel(config)
    else:
        raise ValueError(f"Unknown model name: {model_name}")