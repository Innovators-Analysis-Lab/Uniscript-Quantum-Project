"""
Clean retraining script for UniScript-Quantum models
Trains both models from scratch with current architecture
"""

import os
import sys
from datetime import datetime
import torch


def backup_existing_models():
    """Backup existing models before retraining"""
    from config import Config
    config = Config()

    backup_dir = os.path.join(config.RESULTS_DIR, 'backup')
    os.makedirs(backup_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    for model_name in ['baseline', 'proposed']:
        model_dir = os.path.join(config.RESULTS_DIR, model_name)
        if os.path.exists(model_dir):
            backup_path = os.path.join(backup_dir, f'{model_name}_{timestamp}')

            import shutil
            shutil.copytree(model_dir, backup_path)
            print(f"✅ Backed up {model_name} model to: {backup_path}")


def clean_retrain(model_name, config, epochs=20):
    """Clean retrain a specific model"""
    print(f"\n🔄 Training {model_name} model...")
    print("-" * 50)

    try:
        from train import Trainer
        from utils.data_loader import create_data_loaders

        # Create data loaders
        train_loader, test_loader = create_data_loaders(config)

        # Create trainer
        trainer = Trainer(config, model_name=model_name)

        # Train
        print(f"Training {model_name} for {epochs} epochs...")
        metrics = trainer.train(train_loader, test_loader)

        print(f"✅ {model_name} model trained successfully")

        # Verify the model can be loaded
        model_path = os.path.join(config.RESULTS_DIR, model_name, 'best_model.pth')
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cpu')
            print(f"✅ Model checkpoint saved: {model_path}")
            print(f"   Checkpoint keys: {list(checkpoint.keys())}")
            return True
        else:
            print(f"❌ Model checkpoint not created")
            return False

    except Exception as e:
        print(f"❌ Error training {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_model_loading(model_name, config):
    """Verify the trained model can be loaded correctly"""
    print(f"\n🔍 Verifying {model_name} model loading...")

    try:
        if model_name == 'baseline':
            from models.baseline_model import CapsNetLSTM
            model_class = CapsNetLSTM
        else:
            from models.proposed_model import UniScriptQuantumModel
            model_class = UniScriptQuantumModel

        # Initialize model
        model = model_class(config)

        # Load checkpoint
        model_path = os.path.join(config.RESULTS_DIR, model_name, 'best_model.pth')
        checkpoint = torch.load(model_path, map_location='cpu')

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        # Test forward pass
        dummy_input = torch.randn(2, 1, config.IMG_SIZE, config.IMG_SIZE)
        output = model(dummy_input)

        print(f"✅ {model_name} model loads successfully")
        print(f"   Forward pass output shape: {output.shape if hasattr(output, 'shape') else 'dict'}")

        return True

    except Exception as e:
        print(f"❌ Error verifying {model_name}: {e}")
        return False


def main():
    """Main retraining function"""
    print("\n" + "=" * 70)
    print("CLEAN MODEL RETRAINING - UniScript-Quantum Project")
    print("=" * 70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Import config
    from config import Config
    config = Config()

    # Backup existing models
    print("\n📁 Backing up existing models...")
    backup_existing_models()

    # Ask user which models to retrain
    print("\n📋 Select models to retrain:")
    print("1. Baseline model only")
    print("2. Proposed model only")
    print("3. Both models")
    print("4. Exit")

    try:
        choice = input("\nEnter choice (1-4): ").strip()

        if choice == '4':
            print("Exiting...")
            return

        # Set epochs
        epochs = int(input("Enter number of epochs (default 20): ") or "20")
        config.EPOCHS = epochs

        # Retrain selected models
        successes = []

        if choice in ['1', '3']:
            # Retrain baseline
            success = clean_retrain('baseline', config, epochs)
            successes.append(('baseline', success))

            if success:
                verify_model_loading('baseline', config)

        if choice in ['2', '3']:
            # Retrain proposed
            success = clean_retrain('proposed', config, epochs)
            successes.append(('proposed', success))

            if success:
                verify_model_loading('proposed', config)

        # Print summary
        print("\n" + "=" * 70)
        print("RETRAINING SUMMARY")
        print("=" * 70)

        all_success = True
        for model_name, success in successes:
            status = "✅ SUCCESS" if success else "❌ FAILED"
            print(f"{status}: {model_name} model")
            if not success:
                all_success = False

        if all_success:
            print("\n🎉 All models retrained successfully!")
            print("\nNext steps:")
            print("1. Run testing: python test.py")
            print("2. Generate visualizations: python professional_test.py")
        else:
            print("\n⚠️  Some models failed to train. Check the errors above.")

    except KeyboardInterrupt:
        print("\n\n⚠️  Retraining interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()