"""
Quick test and visualization script
"""

import os
import sys
from datetime import datetime


def quick_test():
    """Quick test of models"""
    print("\n" + "=" * 70)
    print("QUICK MODEL TESTING")
    print("=" * 70)

    from config import Config
    from test import ModelTester
    from utils.data_loader import create_data_loaders

    config = Config()
    config.BATCH_SIZE = 16  # Smaller for testing

    # Check if models exist
    baseline_path = os.path.join(config.RESULTS_DIR, 'baseline', 'best_model.pth')
    proposed_path = os.path.join(config.RESULTS_DIR, 'proposed', 'best_model.pth')

    if not os.path.exists(baseline_path) and not os.path.exists(proposed_path):
        print("❌ No trained models found!")
        print("\nPlease train models first:")
        print("  python optimized_train.py --model both --epochs 10 --batch_size 16")
        return None

    print("📁 Loading test dataset...")
    _, test_loader = create_data_loaders(config)

    tester = ModelTester(config)

    results = {}

    # Test baseline if exists
    if os.path.exists(baseline_path):
        print("\n🧪 Testing Baseline Model...")
        try:
            baseline_model, _ = tester.load_trained_model('baseline')
            baseline_results = tester.test_model_performance(baseline_model, 'baseline', test_loader)
            results['baseline'] = baseline_results
        except Exception as e:
            print(f"❌ Baseline test failed: {e}")

    # Test proposed if exists
    if os.path.exists(proposed_path):
        print("\n🧪 Testing Proposed Model...")
        try:
            proposed_model, _ = tester.load_trained_model('proposed')
            proposed_results = tester.test_model_performance(proposed_model, 'proposed', test_loader)
            results['proposed'] = proposed_results
        except Exception as e:
            print(f"❌ Proposed test failed: {e}")

    return results


def generate_visualizations(results):
    """Generate visualizations from test results"""
    if not results or len(results) < 2:
        print("\n⚠️  Need both models for comparison visualizations")
        return

    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    from config import Config
    from utils.visualization import ModelVisualizer

    config = Config()
    visualizer = ModelVisualizer(config)

    # Generate comparison report
    from test import ModelTester
    tester = ModelTester(config)
    comparison_report = tester.generate_comprehensive_report(
        results['baseline'],
        results['proposed']
    )

    # Generate visualizations
    visualizer.generate_all_visualizations(
        results['baseline'],
        results['proposed'],
        comparison_report
    )


def main():
    """Main function"""
    print("🚀 Quick Test & Visualization Pipeline")

    # Test models
    results = quick_test()

    if results and len(results) >= 2:
        # Generate visualizations
        generate_visualizations(results)

        print("\n" + "=" * 70)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)

        # Show where to find results
        from config import Config
        config = Config()

        print(f"\n📁 Results available in:")
        print(f"  Visualizations: {os.path.join(config.RESULTS_DIR, 'visualizations')}")
        print(f"  Test Reports: {os.path.join(config.RESULTS_DIR, 'test_reports')}")

        # Open HTML index if exists
        html_path = os.path.join(config.RESULTS_DIR, 'visualizations', 'index.html')
        if os.path.exists(html_path):
            print(f"\n🌐 Open visualization dashboard:")
            print(f"  file://{os.path.abspath(html_path)}")
    else:
        print("\n❌ Pipeline incomplete. Need to train both models first.")


if __name__ == "__main__":
    main()