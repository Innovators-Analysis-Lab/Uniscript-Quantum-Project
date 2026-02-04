"""
Professional Model Compatibility Fixer
Handles architecture mismatches between saved checkpoints and current models
"""

import torch
import os
import copy
from config import Config


def analyze_checkpoint_mismatch(checkpoint_path, model):
    """
    Analyze differences between checkpoint and current model
    """
    print(f"\n🔍 Analyzing checkpoint: {checkpoint_path}")
    print("-" * 60)

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if 'model_state_dict' in checkpoint:
            saved_state = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            saved_state = checkpoint['state_dict']
        else:
            saved_state = checkpoint

        current_state = model.state_dict()

        # Find missing keys
        missing_in_current = [k for k in saved_state.keys() if k not in current_state]
        missing_in_saved = [k for k in current_state.keys() if k not in saved_state]

        # Find size mismatches
        size_mismatches = []
        for key in set(saved_state.keys()) & set(current_state.keys()):
            if saved_state[key].shape != current_state[key].shape:
                size_mismatches.append((key, saved_state[key].shape, current_state[key].shape))

        print(f"✅ Checkpoint loaded successfully")
        print(f"📊 Total parameters in checkpoint: {sum(p.numel() for p in saved_state.values()):,}")
        print(f"📊 Total parameters in current model: {sum(p.numel() for p in current_state.values()):,}")

        if missing_in_current:
            print(f"\n⚠️  Keys in checkpoint but NOT in current model ({len(missing_in_current)}):")
            for key in missing_in_current[:10]:  # Show first 10
                print(f"   - {key}: shape {saved_state[key].shape}")
            if len(missing_in_current) > 10:
                print(f"   ... and {len(missing_in_current) - 10} more")

        if missing_in_saved:
            print(f"\n⚠️  Keys in current model but NOT in checkpoint ({len(missing_in_saved)}):")
            for key in missing_in_saved[:10]:
                print(f"   - {key}: shape {current_state[key].shape}")
            if len(missing_in_saved) > 10:
                print(f"   ... and {len(missing_in_saved) - 10} more")

        if size_mismatches:
            print(f"\n⚠️  Size mismatches ({len(size_mismatches)}):")
            for key, saved_shape, current_shape in size_mismatches[:10]:
                print(f"   - {key}: checkpoint {saved_shape} != current {current_shape}")
            if len(size_mismatches) > 10:
                print(f"   ... and {len(size_mismatches) - 10} more")

        return saved_state, missing_in_current, missing_in_saved, size_mismatches

    except Exception as e:
        print(f"❌ Error analyzing checkpoint: {e}")
        return None, [], [], []


def load_checkpoint_compatible(checkpoint_path, model, strict=False):
    """
    Load checkpoint with compatibility handling for architecture mismatches
    """
    print(f"\n🔄 Loading checkpoint with compatibility mode...")

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if 'model_state_dict' in checkpoint:
            saved_state = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            saved_state = checkpoint['state_dict']
        else:
            saved_state = checkpoint

        current_state = model.state_dict()

        # Create filtered state dict with only matching keys
        filtered_state = {}

        # Track statistics
        matched_keys = 0
        mismatched_keys = 0
        missing_keys = 0

        for key in current_state.keys():
            if key in saved_state:
                if saved_state[key].shape == current_state[key].shape:
                    filtered_state[key] = saved_state[key]
                    matched_keys += 1
                else:
                    # Handle size mismatches intelligently
                    print(f"   ⚠️  Size mismatch for {key}: {saved_state[key].shape} -> {current_state[key].shape}")

                    # Try to adapt the weights if possible
                    if len(saved_state[key].shape) == 2 and len(current_state[key].shape) == 2:
                        # FC layer weight matrix
                        min_rows = min(saved_state[key].shape[0], current_state[key].shape[0])
                        min_cols = min(saved_state[key].shape[1], current_state[key].shape[1])

                        # Copy overlapping part
                        adapted_weight = torch.zeros_like(current_state[key])
                        adapted_weight[:min_rows, :min_cols] = saved_state[key][:min_rows, :min_cols]

                        # Initialize rest with proper initialization
                        if saved_state[key].shape[0] < current_state[key].shape[0]:
                            # Initialize new rows
                            torch.nn.init.xavier_uniform_(adapted_weight[min_rows:, :])

                        filtered_state[key] = adapted_weight
                        mismatched_keys += 1
                    elif len(saved_state[key].shape) == 1 and len(current_state[key].shape) == 1:
                        # Bias vector or batch norm params
                        min_len = min(saved_state[key].shape[0], current_state[key].shape[0])

                        adapted_bias = torch.zeros_like(current_state[key])
                        adapted_bias[:min_len] = saved_state[key][:min_len]

                        filtered_state[key] = adapted_bias
                        mismatched_keys += 1
                    else:
                        # Can't adapt, use default initialization
                        print(f"   ❌ Cannot adapt {key}, using default initialization")
                        missing_keys += 1
            else:
                print(f"   ❌ Missing key: {key}")
                missing_keys += 1

        # Load filtered state dict
        model.load_state_dict(filtered_state, strict=False)

        print(f"\n📊 Load Statistics:")
        print(f"   ✅ Matched keys: {matched_keys}")
        print(f"   ⚠️  Adapted keys: {mismatched_keys}")
        print(f"   ❌ Missing keys: {missing_keys}")
        print(f"   📈 Loaded {matched_keys + mismatched_keys}/{len(current_state)} parameters")

        return True

    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return False


def retrain_if_needed(model_name, force_retrain=False):
    """
    Check if model needs retraining and retrain if necessary
    """
    config = Config()
    model_path = os.path.join(config.RESULTS_DIR, model_name, 'best_model.pth')

    if not os.path.exists(model_path) or force_retrain:
        print(f"\n🔄 Model '{model_name}' not found or force retrain requested")
        print("Training model...")

        try:
            from train import Trainer
            from utils.data_loader import create_data_loaders

            # Create data loaders
            train_loader, test_loader = create_data_loaders(config)

            # Train model
            trainer = Trainer(config, model_name=model_name)
            metrics = trainer.train(train_loader, test_loader)

            print(f"✅ Model '{model_name}' trained successfully")
            return True

        except Exception as e:
            print(f"❌ Error training model: {e}")
            return False

    return True


def main():
    """
    Main compatibility fixer
    """
    print("\n" + "=" * 70)
    print("MODEL COMPATIBILITY FIXER - UniScript-Quantum Project")
    print("=" * 70)

    config = Config()

    models_to_fix = ['baseline', 'proposed']

    for model_name in models_to_fix:
        print(f"\n🔧 Processing {model_name} model")
        print("-" * 60)

        # Define model paths
        best_model_path = os.path.join(config.RESULTS_DIR, model_name, 'best_model.pth')
        final_model_path = os.path.join(config.RESULTS_DIR, model_name, 'final_model.pth')

        # Check if any model exists
        if not os.path.exists(best_model_path) and not os.path.exists(final_model_path):
            print(f"❌ No trained model found for {model_name}")
            print("Proceeding to training...")
            retrain_if_needed(model_name)
            continue

        # Load appropriate model
        model_path = best_model_path if os.path.exists(best_model_path) else final_model_path

        # Initialize model
        if model_name == 'baseline':
            from models.baseline_model import CapsNetLSTM
            model = CapsNetLSTM(config).to(config.DEVICE)
        else:
            from models.proposed_model import UniScriptQuantumModel
            model = UniScriptQuantumModel(config).to(config.DEVICE)

        # Analyze mismatch
        saved_state, missing_current, missing_saved, size_mismatches = analyze_checkpoint_mismatch(
            model_path, model
        )

        if saved_state is None:
            print(f"❌ Could not analyze checkpoint for {model_name}")
            continue

        # Determine action based on analysis
        if len(missing_current) == 0 and len(size_mismatches) == 0:
            print(f"✅ Model {model_name} is compatible. Loading normally...")
            try:
                checkpoint = torch.load(model_path, map_location=config.DEVICE)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                print(f"✅ Model {model_name} loaded successfully")
            except Exception as e:
                print(f"❌ Error loading model: {e}")
                print("Trying compatibility mode...")
                load_checkpoint_compatible(model_path, model)
        else:
            print(f"⚠️  Model {model_name} has compatibility issues")

            # Ask user what to do
            print("\nOptions:")
            print("1. Load with compatibility mode (ignore mismatched layers)")
            print("2. Retrain model from scratch")
            print("3. Skip this model")

            try:
                choice = input("\nEnter choice (1-3): ").strip()

                if choice == '1':
                    success = load_checkpoint_compatible(model_path, model)
                    if not success:
                        print("Compatibility load failed. Retraining...")
                        retrain_if_needed(model_name, force_retrain=True)
                elif choice == '2':
                    retrain_if_needed(model_name, force_retrain=True)
                else:
                    print(f"Skipping {model_name} model")

            except KeyboardInterrupt:
                print("\n⚠️  Interrupted by user")
                return False

    print("\n" + "=" * 70)
    print("✅ MODEL COMPATIBILITY CHECK COMPLETED")
    print("=" * 70)

    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)