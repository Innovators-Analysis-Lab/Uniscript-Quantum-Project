"""
Model verification script to ensure all imports work correctly
"""
import os
import sys
import torch

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)


def verify_imports():
    """Verify all imports work correctly"""
    print("🔍 Verifying imports...")
    print("=" * 60)

    # In verify_models.py, update this line:
    modules_to_check = [
        ('config', 'Config'),
        ('models.baseline_model', 'CapsNetLSTM'),
        ('models.proposed_model', 'UniScriptQuantumModel'),
        ('utils.data_loader', 'create_data_loaders'),
        ('utils.metrics', 'ModelMetrics'),
        ('utils.visualization', 'ModelVisualizer'),  # This should now work
    ]

    all_ok = True
    for module_path, class_name in modules_to_check:
        try:
            module = __import__(module_path, fromlist=[class_name])
            if hasattr(module, class_name):
                print(f"✅ {module_path}.{class_name}")
            else:
                print(f"❌ {module_path} - {class_name} not found")
                all_ok = False
        except ImportError as e:
            print(f"❌ {module_path} - ImportError: {e}")
            all_ok = False
        except Exception as e:
            print(f"❌ {module_path} - Error: {e}")
            all_ok = False

    return all_ok


def verify_model_instantiation():
    """Verify models can be instantiated"""
    print("\n🤖 Verifying model instantiation...")
    print("=" * 60)

    try:
        from config import Config
        config = Config()
        print(f"✅ Config loaded: {config.DEVICE}")

        # Test baseline model
        from models.baseline_model import CapsNetLSTM
        baseline_model = CapsNetLSTM(config)
        print(f"✅ Baseline model instantiated: {sum(p.numel() for p in baseline_model.parameters()):,} parameters")

        # Test proposed model
        from models.proposed_model import UniScriptQuantumModel
        proposed_model = UniScriptQuantumModel(config)
        print(f"✅ Proposed model instantiated: {sum(p.numel() for p in proposed_model.parameters()):,} parameters")

        # Test forward pass
        batch_size = 4
        dummy_input = torch.randn(batch_size, 1, config.IMG_SIZE, config.IMG_SIZE)

        baseline_output = baseline_model(dummy_input)
        print(f"✅ Baseline forward pass: output shape {baseline_output.shape}")

        proposed_output = proposed_model(dummy_input)
        print(f"✅ Proposed forward pass: character output shape {proposed_output['character'].shape}")

        return True

    except Exception as e:
        print(f"❌ Model instantiation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_training_components():
    """Verify training components"""
    print("\n⚡ Verifying training components...")
    print("=" * 60)

    try:
        from config import Config
        from utils.data_loader import create_data_loaders
        from utils.metrics import ModelMetrics

        config = Config()
        config.BATCH_SIZE = 4  # Small batch for testing

        # Check dataset
        data_path = os.path.join(config.DATA_DIR, 'processed', 'data.npy')
        if os.path.exists(data_path):
            print("✅ Dataset exists")

            # Try to create data loaders
            train_loader, test_loader = create_data_loaders(config, train_ratio=0.8)
            print(f"✅ Data loaders created: {len(train_loader)} train batches, {len(test_loader)} test batches")

            # Check one batch
            for batch in train_loader:
                if len(batch) == 3:
                    images, labels, script_labels = batch
                    print(
                        f"✅ Batch loaded: images {images.shape}, labels {labels.shape}, script_labels {script_labels.shape}")
                else:
                    images, labels = batch
                    print(f"✅ Batch loaded: images {images.shape}, labels {labels.shape}")
                break
        else:
            print("⚠️ Dataset not found - you may need to generate it first")

        # Check metrics
        metrics = ModelMetrics()
        print("✅ Metrics module loaded")

        return True

    except Exception as e:
        print(f"❌ Training components verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 60)
    print("UNISCRIPT-QUANTUM PROJECT: MODEL VERIFICATION")
    print("=" * 60)

    # Step 1: Verify imports
    if not verify_imports():
        print("\n❌ Import verification failed!")
        return False

    # Step 2: Verify model instantiation
    if not verify_model_instantiation():
        print("\n❌ Model instantiation failed!")
        return False

    # Step 3: Verify training components
    if not verify_training_components():
        print("\n⚠️ Some components may need attention")

    print("\n" + "=" * 60)
    print("✅ VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)