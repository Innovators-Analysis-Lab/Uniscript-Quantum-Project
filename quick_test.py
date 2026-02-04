# quick_test.py
import torch
import numpy as np
import os
from config import Config
from models.baseline_model import EfficientCapsNetLSTM
from models.proposed_model import EfficientUniScriptQuantumModel


def quick_test():
    """Quick test to verify models work"""
    print("Quick Model Test - Verifying Architecture")
    print("=" * 60)

    # Use smaller config for testing
    config = Config()
    config.BATCH_SIZE = 4
    config.IMG_SIZE = 32

    # Create dummy input
    dummy_input = torch.randn(config.BATCH_SIZE, 1, config.IMG_SIZE, config.IMG_SIZE)
    print(f"Input shape: {dummy_input.shape}")

    # Test Baseline Model
    print("\n1. Testing Baseline Model:")
    try:
        baseline_model = EfficientCapsNetLSTM(config)
        print(f"  Parameters: {sum(p.numel() for p in baseline_model.parameters()):,}")

        # Test forward pass
        with torch.no_grad():
            output = baseline_model(dummy_input)
        print(f"  ✅ Output shape: {output.shape}")
        print(f"  ✅ Expected: [{config.BATCH_SIZE}, {config.NUM_CLASSES}]")
    except Exception as e:
        print(f"  ❌ Error: {e}")

    # Test Proposed Model
    print("\n2. Testing Proposed Model:")
    try:
        proposed_model = EfficientUniScriptQuantumModel(config)
        print(f"  Parameters: {sum(p.numel() for p in proposed_model.parameters()):,}")

        # Test forward pass
        with torch.no_grad():
            outputs = proposed_model(dummy_input)
        print(f"  ✅ Character output: {outputs['character'].shape}")
        print(f"  ✅ Script output: {outputs['script'].shape}")
        print(f"  ✅ Degradation output: {outputs['degradation'].shape}")
    except Exception as e:
        print(f"  ❌ Error: {e}")

    print("\n" + "=" * 60)
    print("Quick test completed!")


if __name__ == "__main__":
    quick_test()