"""
Professional UniScript-Quantum Project Main Script
Orchestrates the complete research pipeline
"""

import os
import sys
import torch
from datetime import datetime

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def print_banner():
    """Print professional banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    UNISCRIPT-QUANTUM PROJECT                     ║
    ║               Multi-Script Character Recognition                 ║
    ║           Baseline vs Quantum-Enhanced Model Comparison          ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def main():
    """Main execution function"""
    print_banner()
    print(f"🚀 Execution Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    try:
        # Import configuration
        from professional_config import ProfessionalConfig
        config = ProfessionalConfig()

        print(f"📋 Configuration:")
        print(f"   Device: {config.DEVICE}")
        print(f"   Image Size: {config.IMG_SIZE}x{config.IMG_SIZE}")
        print(f"   Batch Size: {config.BATCH_SIZE}")
        print(f"   Epochs: {config.EPOCHS}")
        print(f"   Learning Rate: {config.LEARNING_RATE}")
        print(f"   Number of Classes: {config.NUM_CLASSES}")
        print("=" * 70)

        # Check for dataset
        data_path = os.path.join(config.DATA_DIR, 'processed')
        if not os.path.exists(os.path.join(data_path, 'data.npy')):
            print("📊 Dataset not found. Generating synthetic dataset...")
            from dataset_generator import SyntheticDatasetGenerator
            generator = SyntheticDatasetGenerator(config)
            generator.generate_dataset()
        else:
            print("📊 Dataset found. Loading existing data...")

        # Import trainer
        from professional_train import ProfessionalTrainer

        # Import models
        from models.enhanced_baseline import EnhancedCapsNetLSTM
        from models.enhanced_proposed import AdvancedUniScriptQuantum

        # Import data loader
        from utils.professional_loader import create_professional_dataloaders

        # Create data loaders
        print("\n📥 Creating data loaders...")
        train_loader, val_loader = create_professional_dataloaders(config)
        print(f"   Training batches: {len(train_loader)}")
        print(f"   Validation batches: {len(val_loader)}")

        # Train Baseline Model
        print("\n" + "=" * 70)
        print("🤖 TRAINING ENHANCED BASELINE MODEL (CapsNet++LSTM)")
        print("=" * 70)

        baseline_model = EnhancedCapsNetLSTM(config).to(config.DEVICE)
        baseline_trainer = ProfessionalTrainer(config, baseline_model, 'baseline')
        baseline_metrics = baseline_trainer.train(train_loader, val_loader)

        # Train Proposed Model
        print("\n" + "=" * 70)
        print("🚀 TRAINING ENHANCED PROPOSED MODEL (UniScript-Quantum)")
        print("=" * 70)

        proposed_model = AdvancedUniScriptQuantum(config).to(config.DEVICE)
        proposed_trainer = ProfessionalTrainer(config, proposed_model, 'proposed')
        proposed_metrics = proposed_trainer.train(train_loader, val_loader)

        # Testing and Evaluation
        print("\n" + "=" * 70)
        print("🧪 MODEL TESTING AND EVALUATION")
        print("=" * 70)

        from professional_test import ProfessionalTester
        tester = ProfessionalTester(config)

        # Test both models
        baseline_results = tester.test_model(baseline_model, val_loader, 'baseline')
        proposed_results = tester.test_model(proposed_model, val_loader, 'proposed')

        # Generate Visualizations
        print("\n" + "=" * 70)
        print("📊 GENERATING PROFESSIONAL VISUALIZATIONS")
        print("=" * 70)

        from advanced_visualization import AdvancedVisualizer
        visualizer = AdvancedVisualizer(config)

        # Generate all visualizations
        visualizer.generate_all_visualizations(
            baseline_history=baseline_trainer.metrics_history,
            proposed_history=proposed_trainer.metrics_history,
            baseline_results=baseline_results,
            proposed_results=proposed_results
        )

        # Save comprehensive report
        visualizer.save_comprehensive_report(
            baseline_metrics=baseline_metrics,
            proposed_metrics=proposed_metrics,
            baseline_results=baseline_results,
            proposed_results=proposed_results
        )

        print("\n" + "=" * 70)
        print("✅ PROJECT COMPLETED SUCCESSFULLY!")
        print(f"   End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)

        # Show results summary
        print("\n📈 FINAL RESULTS SUMMARY:")
        print(f"   Baseline Model Accuracy: {baseline_results['accuracy']:.2f}%")
        print(f"   Proposed Model Accuracy: {proposed_results['accuracy']:.2f}%")
        print(f"   Improvement: {proposed_results['accuracy'] - baseline_results['accuracy']:.2f}%")

        print(f"\n📁 Results saved to: {config.RESULTS_DIR}")
        print(f"📁 Visualizations saved to: {config.VISUALIZATION_DIR}")

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()