import torch
import numpy as np
import os
import json
from datetime import datetime

from utils.visualization import Visualization
from utils.metrics import ModelMetrics
from train import Trainer
from config import Config


class ModelComparator:
    def __init__(self, config):
        self.config = config
        self.visualizer = Visualization(config)

    def load_model_results(self, model_name):
        """Load trained model results"""
        model_dir = os.path.join(self.config.RESULTS_DIR, model_name)
        best_model_path = os.path.join(model_dir, 'best_model.pth')

        if not os.path.exists(best_model_path):
            raise FileNotFoundError(f"No trained model found for {model_name}")

        # Load checkpoint
        checkpoint = torch.load(best_model_path, map_location=self.config.DEVICE)

        # Create trainer and load model
        trainer = Trainer(self.config, model_name=model_name)
        trainer.load_model('best_model.pth')

        # Get metrics
        metrics = ModelMetrics()
        metrics.history = checkpoint['metrics']

        return {
            'trainer': trainer,
            'metrics': metrics,
            'checkpoint': checkpoint
        }

    def evaluate_on_test_set(self, trainer, test_loader):
        """Evaluate model on test set"""
        val_loss, val_acc, metrics = trainer.validate(test_loader)

        return {
            'test_loss': val_loss,
            'test_accuracy': val_acc,
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1_score': metrics['f1_score'],
            'confusion_matrix': metrics['confusion_matrix']
        }

    def compare_models(self, test_loader):
        """Compare both models comprehensively"""
        print("\n" + "=" * 60)
        print("MODEL COMPARISON ANALYSIS")
        print("=" * 60)

        # Load both models
        print("\nLoading trained models...")
        baseline_results = self.load_model_results('baseline')
        proposed_results = self.load_model_results('proposed')

        # Evaluate on test set
        print("\nEvaluating models on test set...")
        baseline_eval = self.evaluate_on_test_set(baseline_results['trainer'], test_loader)
        proposed_eval = self.evaluate_on_test_set(proposed_results['trainer'], test_loader)

        # Prepare comparison data
        comparison_data = {
            'timestamp': datetime.now().isoformat(),
            'baseline_model': {
                'name': 'CapsNet + LSTM',
                'parameters': sum(p.numel() for p in baseline_results['trainer'].model.parameters()),
                'training_history': baseline_results['metrics'].history,
                'test_results': baseline_eval,
                'final_metrics': baseline_results['metrics'].get_final_metrics()
            },
            'proposed_model': {
                'name': 'UniScript-Quantum',
                'parameters': sum(p.numel() for p in proposed_results['trainer'].model.parameters()),
                'training_history': proposed_results['metrics'].history,
                'test_results': proposed_eval,
                'final_metrics': proposed_results['metrics'].get_final_metrics()
            },
            'improvement': {
                'accuracy_improvement': proposed_eval['test_accuracy'] - baseline_eval['test_accuracy'],
                'f1_improvement': proposed_eval['f1_score'] - baseline_eval['f1_score'],
                'relative_improvement': ((proposed_eval['test_accuracy'] - baseline_eval['test_accuracy']) /
                                         baseline_eval['test_accuracy']) * 100
            }
        }

        # Print comparison results
        self.print_comparison_report(comparison_data)

        # Save comparison results
        self.save_comparison_results(comparison_data)

        # Generate visualizations
        self.visualizer.generate_all_visualizations(
            comparison_data['baseline_model'],
            comparison_data['proposed_model']
        )

        return comparison_data

    def print_comparison_report(self, comparison_data):
        """Print detailed comparison report"""
        baseline = comparison_data['baseline_model']
        proposed = comparison_data['proposed_model']
        improvement = comparison_data['improvement']

        print("\n" + "=" * 60)
        print("COMPREHENSIVE MODEL COMPARISON REPORT")
        print("=" * 60)

        print("\n1. MODEL ARCHITECTURE")
        print("-" * 40)
        print(f"{'Metric':<25} {'Baseline':<15} {'Proposed':<15} {'Improvement':<15}")
        print(f"{'-' * 25:<25} {'-' * 15:<15} {'-' * 15:<15} {'-' * 15:<15}")
        print(f"{'Model Name':<25} {baseline['name']:<15} {proposed['name']:<15} {'-':<15}")
        print(
            f"{'Parameters':<25} {baseline['parameters']:<15,} {proposed['parameters']:<15,} {proposed['parameters'] - baseline['parameters']:<15,}")

        print("\n2. TRAINING PERFORMANCE")
        print("-" * 40)
        print(f"{'Metric':<25} {'Baseline':<15} {'Proposed':<15} {'Improvement':<15}")
        print(f"{'-' * 25:<25} {'-' * 15:<15} {'-' * 15:<15} {'-' * 15:<15}")
        print(
            f"{'Best Train Acc (%)':<25} {baseline['final_metrics']['final_train_acc']:<15.2f} {proposed['final_metrics']['final_train_acc']:<15.2f} {proposed['final_metrics']['final_train_acc'] - baseline['final_metrics']['final_train_acc']:<+15.2f}")
        print(
            f"{'Best Val Acc (%)':<25} {baseline['final_metrics']['best_val_acc']:<15.2f} {proposed['final_metrics']['best_val_acc']:<15.2f} {proposed['final_metrics']['best_val_acc'] - baseline['final_metrics']['best_val_acc']:<+15.2f}")
        print(
            f"{'Best Epoch':<25} {baseline['final_metrics']['best_epoch']:<15} {proposed['final_metrics']['best_epoch']:<15} {proposed['final_metrics']['best_epoch'] - baseline['final_metrics']['best_epoch']:<+15}")

        print("\n3. TEST SET PERFORMANCE")
        print("-" * 40)
        print(f"{'Metric':<25} {'Baseline':<15} {'Proposed':<15} {'Improvement':<15}")
        print(f"{'-' * 25:<25} {'-' * 15:<15} {'-' * 15:<15} {'-' * 15:<15}")
        print(
            f"{'Accuracy (%)':<25} {baseline['test_results']['test_accuracy']:<15.2f} {proposed['test_results']['test_accuracy']:<15.2f} {improvement['accuracy_improvement']:<+15.2f}")
        print(
            f"{'Precision':<25} {baseline['test_results']['precision']:<15.4f} {proposed['test_results']['precision']:<15.4f} {proposed['test_results']['precision'] - baseline['test_results']['precision']:<+15.4f}")
        print(
            f"{'Recall':<25} {baseline['test_results']['recall']:<15.4f} {proposed['test_results']['recall']:<15.4f} {proposed['test_results']['recall'] - baseline['test_results']['recall']:<+15.4f}")
        print(
            f"{'F1-Score':<25} {baseline['test_results']['f1_score']:<15.4f} {proposed['test_results']['f1_score']:<15.4f} {improvement['f1_improvement']:<+15.4f}")
        print(
            f"{'Test Loss':<25} {baseline['test_results']['test_loss']:<15.4f} {proposed['test_results']['test_loss']:<15.4f} {proposed['test_results']['test_loss'] - baseline['test_results']['test_loss']:<+15.4f}")

        print("\n4. IMPROVEMENT SUMMARY")
        print("-" * 40)
        print(f"Accuracy Improvement: {improvement['accuracy_improvement']:.2f}%")
        print(f"Relative Improvement: {improvement['relative_improvement']:.2f}%")
        print(f"F1-Score Improvement: {improvement['f1_improvement']:.4f}")

        if improvement['accuracy_improvement'] > 0:
            print(f"\n✅ Proposed model outperforms baseline by {improvement['accuracy_improvement']:.2f}%")
        else:
            print(f"\n⚠️  Baseline model performs better by {-improvement['accuracy_improvement']:.2f}%")

    def save_comparison_results(self, comparison_data):
        """Save comparison results to file"""
        save_dir = os.path.join(self.config.RESULTS_DIR, 'comparison')
        os.makedirs(save_dir, exist_ok=True)

        # Save as JSON
        json_path = os.path.join(save_dir, 'comparison_results.json')
        with open(json_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_data = self.make_serializable(comparison_data)
            json.dump(serializable_data, f, indent=2)

        # Save as text report
        txt_path = os.path.join(save_dir, 'comparison_report.txt')
        with open(txt_path, 'w') as f:
            f.write("MODEL COMPARISON REPORT\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("SUMMARY:\n")
            f.write(f"Baseline Model: {comparison_data['baseline_model']['name']}\n")
            f.write(f"Proposed Model: {comparison_data['proposed_model']['name']}\n")
            f.write(f"Accuracy Improvement: {comparison_data['improvement']['accuracy_improvement']:.2f}%\n")
            f.write(f"Relative Improvement: {comparison_data['improvement']['relative_improvement']:.2f}%\n\n")

        print(f"\nComparison results saved to:")
        print(f"  JSON: {json_path}")
        print(f"  Report: {txt_path}")

    def make_serializable(self, obj):
        """Convert numpy objects to serializable format"""
        if isinstance(obj, dict):
            return {k: self.make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj


def main():
    # Initialize configuration
    config = Config()

    # Create data loaders
    from utils.data_loader import create_data_loaders
    _, test_loader = create_data_loaders(config)

    # Compare models
    comparator = ModelComparator(config)
    comparison_results = comparator.compare_models(test_loader)

    return comparison_results


if __name__ == "__main__":
    comparison_results = main()