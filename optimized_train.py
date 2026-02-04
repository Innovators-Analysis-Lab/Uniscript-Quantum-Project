"""
Optimized training script with memory management
"""

import os
import sys
import gc
from datetime import datetime


def optimize_memory():
    """Optimize memory usage"""
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def train_with_optimization(model_name='both', epochs=15, batch_size=16):
    """
    Train models with memory optimization
    """
    print("\n" + "=" * 70)
    print("OPTIMIZED MODEL TRAINING - UniScript-Quantum Project")
    print("=" * 70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    from config import Config
    from utils.data_loader import create_data_loaders
    from improved_trainer import ImprovedTrainer

    # Configure for memory efficiency
    config = Config()
    config.EPOCHS = epochs
    config.BATCH_SIZE = batch_size  # Reduced batch size
    config.LEARNING_RATE = 0.001

    print(f"\n⚙️  Configuration:")
    print(f"  Epochs: {config.EPOCHS}")
    print(f"  Batch Size: {config.BATCH_SIZE}")
    print(f"  Learning Rate: {config.LEARNING_RATE}")
    print(f"  Device: {config.DEVICE}")

    # Create data loaders with smaller batch size
    print("\n📁 Loading dataset...")
    train_loader, val_loader = create_data_loaders(config)

    results = {}

    # Train baseline if requested
    if model_name in ['baseline', 'both']:
        print("\n" + "=" * 60)
        print("TRAINING OPTIMIZED BASELINE MODEL")
        print("=" * 60)

        optimize_memory()

        try:
            trainer = ImprovedTrainer(config, model_name='baseline')
            baseline_results = trainer.train(train_loader, val_loader)
            results['baseline'] = baseline_results
            print("✅ Baseline model trained successfully!")
        except Exception as e:
            print(f"❌ Baseline training failed: {e}")
            import traceback
            traceback.print_exc()

            # Try with even smaller batch size
            print("\n🔄 Retrying with smaller batch size...")
            config.BATCH_SIZE = 8
            train_loader, val_loader = create_data_loaders(config)

            try:
                trainer = ImprovedTrainer(config, model_name='baseline')
                baseline_results = trainer.train(train_loader, val_loader)
                results['baseline'] = baseline_results
                print("✅ Baseline model trained successfully!")
            except:
                print("❌ Baseline model failed completely")

    # Train proposed if requested
    if model_name in ['proposed', 'both']:
        print("\n" + "=" * 60)
        print("TRAINING IMPROVED PROPOSED MODEL")
        print("=" * 60)

        optimize_memory()

        try:
            trainer = ImprovedTrainer(config, model_name='proposed')
            proposed_results = trainer.train(train_loader, val_loader)
            results['proposed'] = proposed_results
            print("✅ Proposed model trained successfully!")
        except Exception as e:
            print(f"❌ Proposed training failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)

    # Print summary
    if 'baseline' in results:
        print(f"\n📊 Baseline Results:")
        print(f"  Best Val Acc: {results['baseline']['best_val_acc']:.2f}%")
        print(f"  Final Val Acc: {results['baseline']['val_accs'][-1]:.2f}%")

    if 'proposed' in results:
        print(f"\n📊 Proposed Results:")
        print(f"  Best Val Acc: {results['proposed']['best_val_acc']:.2f}%")
        print(f"  Final Val Acc: {results['proposed']['val_accs'][-1]:.2f}%")

    return results


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description='Optimized model training')
    parser.add_argument('--model', type=str, default='both',
                        choices=['baseline', 'proposed', 'both'],
                        help='Which model to train')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for training')

    args = parser.parse_args()

    # Run training
    results = train_with_optimization(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size
    )

    # Suggest next steps
    print("\n🎯 Next Steps:")
    print("1. Run testing: python test.py")
    print("2. Generate visualizations: python visualize_results.py")
    print("3. Compare models: python compare_models.py")

    return results


if __name__ == "__main__":
    results = main()