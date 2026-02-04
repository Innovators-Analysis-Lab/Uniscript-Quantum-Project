"""
Main script to run the entire UniScript-Quantum Project
This script orchestrates dataset generation, model training, testing, and visualization
"""

import os
import sys
import argparse
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description='UniScript-Quantum Project')
    parser.add_argument('--mode', type=str, default='all',
                       choices=['generate', 'train', 'test', 'visualize', 'all'],
                       help='Mode to run: generate dataset, train models, test, visualize, or all')
    parser.add_argument('--model', type=str, default='both',
                       choices=['baseline', 'proposed', 'both'],
                       help='Which model to train/test')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--skip_test', action='store_true',
                       help='Skip testing when running in visualize mode')

    args = parser.parse_args()

    # Import after argument parsing
    from config import Config

    # Update config with command line arguments
    config = Config()
    config.EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size

    print("\n" + "="*70)
    print("UNISCRIPT-QUANTUM PROJECT: MULTI-SCRIPT CHARACTER RECOGNITION")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {config.DEVICE}")
    print(f"Mode: {args.mode}")
    print(f"Model: {args.model}")
    print("="*70 + "\n")

    try:
        if args.mode in ['generate', 'all']:
            print("\n📁 STEP 1: DATASET GENERATION")
            print("-" * 50)

            # Check if dataset already exists
            data_path = os.path.join(config.DATA_DIR, 'processed', 'data.npy')
            if os.path.exists(data_path):
                print("Dataset already exists. Skipping generation...")
                print(f"Dataset found at: {data_path}")
            else:
                from dataset_generator import SyntheticDatasetGenerator
                generator = SyntheticDatasetGenerator(config)
                generator.generate_dataset()

        if args.mode in ['train', 'all']:
            print("\n🤖 STEP 2: MODEL TRAINING")
            print("-" * 50)

            from train import Trainer
            from utils.data_loader import create_data_loaders

            # Create data loaders
            train_loader, test_loader = create_data_loaders(config)

            if args.model in ['baseline', 'both']:
                print("\nTraining Baseline Model (CapsNet + LSTM)...")
                baseline_trainer = Trainer(config, model_name='baseline')
                baseline_metrics = baseline_trainer.train(train_loader, test_loader)
                print("✅ Baseline model training completed!")

            if args.model in ['proposed', 'both']:
                print("\nTraining Proposed Model (UniScript-Quantum)...")
                proposed_trainer = Trainer(config, model_name='proposed')
                proposed_metrics = proposed_trainer.train(train_loader, test_loader)
                print("✅ Proposed model training completed!")

        if args.mode in ['test', 'all']:
            print("\n🧪 STEP 3: MODEL TESTING")
            print("-" * 50)

            from test import ModelTester
            from utils.data_loader import create_data_loaders

            # Create test loader
            _, test_loader = create_data_loaders(config)

            # Test models
            tester = ModelTester(config)

            test_results = {}
            if args.model in ['baseline', 'both']:
                baseline_model, _ = tester.load_trained_model('baseline')
                baseline_results = tester.test_model_performance(baseline_model, 'baseline', test_loader)
                test_results['baseline'] = baseline_results

            if args.model in ['proposed', 'both']:
                proposed_model, _ = tester.load_trained_model('proposed')
                proposed_results = tester.test_model_performance(proposed_model, 'proposed', test_loader)
                test_results['proposed'] = proposed_results

            # Generate comparison report if both models tested
            if 'baseline' in test_results and 'proposed' in test_results:
                comparison_report = tester.generate_comprehensive_report(
                    test_results['baseline'],
                    test_results['proposed']
                )

                # Generate visualizations
                if args.mode in ['test', 'all']:
                    print("\n🎨 STEP 4: VISUALIZATION GENERATION")
                    print("-" * 50)

                    from utils.visualization import ModelVisualizer
                    visualizer = ModelVisualizer(config)
                    visualizer.generate_all_visualizations(
                        test_results['baseline'],
                        test_results['proposed'],
                        comparison_report
                    )

        if args.mode == 'visualize':
            print("\n🎨 GENERATING VISUALIZATIONS FROM EXISTING RESULTS")
            print("-" * 50)

            # First check if we need to run tests
            if not args.skip_test:
                print("Running tests to get latest results...")
                from test import ModelTester
                from utils.data_loader import create_data_loaders

                # Create test loader
                _, test_loader = create_data_loaders(config)

                # Test models
                tester = ModelTester(config)
                test_results = {}

                if args.model in ['baseline', 'both']:
                    baseline_model, _ = tester.load_trained_model('baseline')
                    baseline_results = tester.test_model_performance(baseline_model, 'baseline', test_loader)
                    test_results['baseline'] = baseline_results

                if args.model in ['proposed', 'both']:
                    proposed_model, _ = tester.load_trained_model('proposed')
                    proposed_results = tester.test_model_performance(proposed_model, 'proposed', test_loader)
                    test_results['proposed'] = proposed_results

                # Generate comparison report
                if 'baseline' in test_results and 'proposed' in test_results:
                    comparison_report = tester.generate_comprehensive_report(
                        test_results['baseline'],
                        test_results['proposed']
                    )

                    # Generate visualizations
                    from utils.visualization import ModelVisualizer
                    visualizer = ModelVisualizer(config)
                    visualizer.generate_all_visualizations(
                        test_results['baseline'],
                        test_results['proposed'],
                        comparison_report
                    )
            else:
                # Load existing test results
                import json
                import glob
                from utils.visualization import ModelVisualizer

                test_reports_dir = os.path.join(config.RESULTS_DIR, 'test_reports')
                if os.path.exists(test_reports_dir):
                    # Find latest test report
                    json_files = glob.glob(os.path.join(test_reports_dir, 'test_report_*.json'))
                    if json_files:
                        latest_report = sorted(json_files)[-1]
                        report_path = latest_report

                        print(f"Loading existing test report: {os.path.basename(report_path)}")

                        with open(report_path, 'r') as f:
                            report_data = json.load(f)

                        visualizer = ModelVisualizer(config)
                        visualizer.generate_all_visualizations(
                            report_data['baseline_results'],
                            report_data['proposed_results'],
                            report_data
                        )
                    else:
                        print("❌ No test reports found. Running tests...")
                        # Run tests if no reports exist
                        from test import ModelTester
                        from utils.data_loader import create_data_loaders

                        _, test_loader = create_data_loaders(config)
                        tester = ModelTester(config)

                        baseline_model, _ = tester.load_trained_model('baseline')
                        baseline_results = tester.test_model_performance(baseline_model, 'baseline', test_loader)

                        proposed_model, _ = tester.load_trained_model('proposed')
                        proposed_results = tester.test_model_performance(proposed_model, 'proposed', test_loader)

                        comparison_report = tester.generate_comprehensive_report(baseline_results, proposed_results)

                        visualizer = ModelVisualizer(config)
                        visualizer.generate_all_visualizations(
                            baseline_results,
                            proposed_results,
                            comparison_report
                        )
                else:
                    print("❌ No test results directory found. Running tests...")
                    # Run tests
                    from test import ModelTester
                    from utils.data_loader import create_data_loaders

                    _, test_loader = create_data_loaders(config)
                    tester = ModelTester(config)

                    baseline_model, _ = tester.load_trained_model('baseline')
                    baseline_results = tester.test_model_performance(baseline_model, 'baseline', test_loader)

                    proposed_model, _ = tester.load_trained_model('proposed')
                    proposed_results = tester.test_model_performance(proposed_model, 'proposed', test_loader)

                    comparison_report = tester.generate_comprehensive_report(baseline_results, proposed_results)

                    visualizer = ModelVisualizer(config)
                    visualizer.generate_all_visualizations(
                        baseline_results,
                        proposed_results,
                        comparison_report
                    )

        print("\n" + "="*70)
        print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()