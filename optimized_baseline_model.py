"""
Optimized Baseline Model with memory-efficient CapsNet implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryEfficientPrimaryCapsule(nn.Module):
    """Memory-efficient Primary Capsule Layer"""

    def __init__(self, in_channels=256, out_channels=8, capsule_dim=8):  # Reduced channels
        super(MemoryEfficientPrimaryCapsule, self).__init__()
        self.capsule_dim = capsule_dim

        # Smaller convolution
        self.conv = nn.Conv2d(in_channels, out_channels * capsule_dim,
                              kernel_size=3, stride=2, padding=1)  # Smaller kernel

    def forward(self, x):
        # Input: [batch, 256, 56, 56]
        x = self.conv(x)  # [batch, 8*8=64, 28, 28]

        batch_size = x.size(0)
        # Reshape efficiently
        x = x.view(batch_size, -1, self.capsule_dim)

        # Squash activation
        return self.squash(x)

    def squash(self, x):
        norm = torch.norm(x, dim=-1, keepdim=True)
        scale = norm ** 2 / (1 + norm ** 2)
        return scale * x / (norm + 1e-8)


class MemoryEfficientDigitCapsule(nn.Module):
    """Memory-efficient Digit Capsule with iterative computation"""

    def __init__(self, num_capsules=35, in_dim=8, out_dim=8, num_iterations=2):  # Reduced dimensions
        super(MemoryEfficientDigitCapsule, self).__init__()
        self.num_capsules = num_capsules
        self.num_iterations = num_iterations
        self.out_dim = out_dim

        # Linear transformation instead of large weight matrix
        self.transform = nn.Linear(in_dim, num_capsules * out_dim, bias=False)

    def forward(self, x):
        # x: [batch, num_primary_caps, in_dim]
        batch_size, num_primary_caps, _ = x.shape

        # Transform all primary capsules at once
        # [batch, num_primary_caps, in_dim] -> [batch, num_primary_caps, num_capsules * out_dim]
        u_hat = self.transform(x)
        u_hat = u_hat.view(batch_size, num_primary_caps, self.num_capsules, self.out_dim)

        # Initialize routing logits
        b = torch.zeros(batch_size, num_primary_caps, self.num_capsules, device=x.device)

        # Memory-efficient routing
        for i in range(self.num_iterations):
            # Softmax over capsules dimension
            c = F.softmax(b, dim=2).unsqueeze(-1)  # [batch, num_primary_caps, num_capsules, 1]

            # Weighted sum - compute efficiently
            # Instead of large intermediate tensor, compute sum iteratively
            s = torch.zeros(batch_size, self.num_capsules, self.out_dim, device=x.device)

            # Compute weighted sum in chunks to save memory
            chunk_size = 128  # Process in chunks
            for j in range(0, num_primary_caps, chunk_size):
                end_idx = min(j + chunk_size, num_primary_caps)
                chunk_c = c[:, j:end_idx]  # [batch, chunk, num_capsules, 1]
                chunk_u = u_hat[:, j:end_idx]  # [batch, chunk, num_capsules, out_dim]
                s += (chunk_c * chunk_u).sum(dim=1)  # Sum over primary capsules in chunk

            v = self.squash(s)  # [batch, num_capsules, out_dim]

            # Update agreement if not last iteration
            if i < self.num_iterations - 1:
                # Compute agreement efficiently
                agreement = torch.zeros_like(b)
                for j in range(0, num_primary_caps, chunk_size):
                    end_idx = min(j + chunk_size, num_primary_caps)
                    chunk_u = u_hat[:, j:end_idx]  # [batch, chunk, num_capsules, out_dim]
                    # Agreement: dot product between u_hat and v
                    chunk_agreement = (chunk_u * v.unsqueeze(1)).sum(dim=-1)  # [batch, chunk, num_capsules]
                    agreement[:, j:end_idx] = chunk_agreement

                b = b + agreement

        return v

    def squash(self, x):
        norm = torch.norm(x, dim=-1, keepdim=True)
        scale = norm ** 2 / (1 + norm ** 2)
        return scale * x / (norm + 1e-8)


class OptimizedCapsNetLSTM(nn.Module):
    """Optimized Baseline Model with memory efficiency"""

    def __init__(self, config):
        super(OptimizedCapsNetLSTM, self).__init__()
        self.config = config

        # Smaller initial convolutional layer
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)  # Downsample early to save memory
        )

        # Memory-efficient capsule layers
        self.primary_caps = MemoryEfficientPrimaryCapsule(
            in_channels=64,
            out_channels=8,  # Reduced
            capsule_dim=8
        )

        self.digit_caps = MemoryEfficientDigitCapsule(
            num_capsules=config.NUM_CLASSES,
            in_dim=8,
            out_dim=8,  # Reduced
            num_iterations=2  # Fewer iterations
        )

        # Simplified LSTM
        self.lstm = nn.LSTM(
            input_size=config.NUM_CLASSES * 8,
            hidden_size=64,  # Reduced
            num_layers=1,  # Single layer
            batch_first=True,
            bidirectional=False  # No bidirectional to save memory
        )

        # Simplified classifier
        self.classifier = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, config.NUM_CLASSES)
        )

    def forward(self, x):
        batch_size = x.size(0)

        # Initial convolution with pooling
        x = self.conv1(x)  # [batch, 64, 32, 32]

        # Capsule layers
        x = self.primary_caps(x)  # [batch, *, 8]
        x = self.digit_caps(x)  # [batch, 35, 8]

        # Flatten for LSTM
        x = x.view(batch_size, -1)  # [batch, 280]
        x = x.unsqueeze(1)  # [batch, 1, 280]

        # LSTM processing
        lstm_out, _ = self.lstm(x)  # [batch, 1, 64]

        # Classifier
        x = lstm_out.squeeze(1)  # [batch, 64]
        x = self.classifier(x)  # [batch, 35]

        return x