# test_models.py
import torch
from config import Config
from models.baseline_model import CapsNetLSTM
from models.proposed_model import UniScriptQuantumModel


def test_model_shapes():
    config = Config()
    config.BATCH_SIZE = 4

    # Create dummy input
    dummy_input = torch.randn(config.BATCH_SIZE, 1, config.IMG_SIZE, config.IMG_SIZE)

    print("Testing model architectures...")
    print("=" * 60)

    # Test Baseline Model
    print("\n1. Testing Baseline Model (CapsNet + LSTM):")
    baseline_model = CapsNetLSTM(config)
    try:
        output = baseline_model(dummy_input)
        print(f"✅ Input shape: {dummy_input.shape}")
        print(f"✅ Output shape: {output.shape}")
        print(f"✅ Expected output shape: [{config.BATCH_SIZE}, {config.NUM_CLASSES}]")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test Proposed Model
    print("\n2. Testing Proposed Model (UniScript-Quantum):")
    proposed_model = UniScriptQuantumModel(config)
    try:
        outputs = proposed_model(dummy_input)
        print(f"✅ Input shape: {dummy_input.shape}")
        print(f"✅ Character output shape: {outputs['character'].shape}")
        print(f"✅ Script output shape: {outputs['script'].shape}")
        print(f"✅ Degradation output shape: {outputs['degradation'].shape}")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    test_model_shapes()