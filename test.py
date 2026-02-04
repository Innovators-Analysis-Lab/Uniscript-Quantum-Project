import torch
import numpy as np
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import sys

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from config import Config
from utils.data_loader import create_data_loaders
from models.baseline_model import CapsNetLSTM
from models.proposed_model import UniScriptQuantumModel


class ModelTester:
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE

    def load_trained_model(self, model_name, compatibility_mode=True):
        """Load trained model from checkpoint with compatibility handling"""
        print(f"\nLoading {model_name} model...")

        # Initialize model
        if model_name == 'baseline':
            model = CapsNetLSTM(self.config).to(self.device)
        else:
            model = UniScriptQuantumModel(self.config).to(self.device)

        # Find available checkpoints
        checkpoint_paths = []

        # Check for best model
        best_path = os.path.join(self.config.RESULTS_DIR, model_name, 'best_model.pth')
        if os.path.exists(best_path):
            checkpoint_paths.append(('best', best_path))

        # Check for final model
        final_path = os.path.join(self.config.RESULTS_DIR, model_name, 'final_model.pth')
        if os.path.exists(final_path):
            checkpoint_paths.append(('final', final_path))

        # Check for any checkpoint
        checkpoint_dir = os.path.join(self.config.RESULTS_DIR, model_name)
        if os.path.exists(checkpoint_dir):
            for file in os.listdir(checkpoint_dir):
                if file.endswith('.pth') and file not in ['best_model.pth', 'final_model.pth']:
                    checkpoint_paths.append((file, os.path.join(checkpoint_dir, file)))

        if not checkpoint_paths:
            raise FileNotFoundError(f"No trained model found for {model_name}")

        # Try to load each checkpoint with compatibility handling
        loaded_successfully = False

        for checkpoint_name, checkpoint_path in checkpoint_paths:
            print(f"  Trying {checkpoint_name} model: {os.path.basename(checkpoint_path)}")

            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)

                # Handle different checkpoint formats
                if 'model_state_dict' in checkpoint:
                    saved_state = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    saved_state = checkpoint['state_dict']
                else:
                    saved_state = checkpoint

                current_state = model.state_dict()

                # Filter state dict for compatibility
                filtered_state = {}

                if compatibility_mode:
                    # Compatibility mode: load only matching layers
                    for key in current_state.keys():
                        if key in saved_state and saved_state[key].shape == current_state[key].shape:
                            filtered_state[key] = saved_state[key]
                        elif key in saved_state and key.startswith(('fc', 'bn', 'conv')):
                            # Try to adapt weights for FC, BN, and Conv layers
                            try:
                                if len(saved_state[key].shape) == len(current_state[key].shape):
                                    # Try to copy as much as possible
                                    slices = tuple(slice(0, min(s, c)) for s, c in
                                                   zip(saved_state[key].shape, current_state[key].shape))

                                    if len(slices) > 0:
                                        temp_tensor = torch.zeros_like(current_state[key])
                                        temp_tensor[slices] = saved_state[key][slices]
                                        filtered_state[key] = temp_tensor
                                        print(
                                            f"    ⚠️  Adapted {key}: {saved_state[key].shape} -> {current_state[key].shape}")
                            except:
                                pass

                # Load the filtered state dict
                if filtered_state:
                    model.load_state_dict(filtered_state, strict=False)
                    loaded_successfully = True
                    print(f"  ✅ Loaded {checkpoint_name} model with compatibility mode")
                    print(f"    Loaded {len(filtered_state)}/{len(current_state)} layers")
                    break
                else:
                    # Try strict loading as fallback
                    try:
                        model.load_state_dict(saved_state)
                        loaded_successfully = True
                        print(f"  ✅ Loaded {checkpoint_name} model strictly")
                        break
                    except:
                        print(f"  ❌ Could not load {checkpoint_name} model")
                        continue

            except Exception as e:
                print(f"  ❌ Error loading {checkpoint_name}: {str(e)[:100]}...")
                continue

        if not loaded_successfully:
            print(f"\n❌ Could not load any checkpoint for {model_name}")
            print("Training a new model...")

            # Train new model
            from train import Trainer
            from utils.data_loader import create_data_loaders

            train_loader, test_loader = create_data_loaders(self.config)
            trainer = Trainer(self.config, model_name=model_name)
            trainer.train(train_loader, test_loader)

            # Try loading again
            return self.load_trained_model(model_name, compatibility_mode=False)

        model.eval()

        print(f"✅ {model_name} model loaded successfully")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        return model, None  # Return None for checkpoint since we filtered it

    def test_model_performance(self, model, model_name, test_loader):
        """Test model performance on test set"""
        print(f"\nTesting {model_name} model on test set...")

        model.eval()
        all_predictions = []
        all_labels = []
        test_loss = 0
        correct = 0
        total = 0

        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for batch in test_loader:
                if len(batch) == 3:
                    images, char_labels, _ = batch
                else:
                    images, char_labels = batch

                images = images.to(self.device)
                char_labels = char_labels.to(self.device)

                # Forward pass
                if model_name == 'baseline':
                    outputs = model(images)
                else:
                    outputs = model(images)['character']

                loss = criterion(outputs, char_labels)
                _, predicted = torch.max(outputs, 1)

                test_loss += loss.item()
                total += char_labels.size(0)
                correct += (predicted == char_labels).sum().item()

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(char_labels.cpu().numpy())

        # Calculate metrics
        accuracy = 100 * correct / total
        avg_loss = test_loss / len(test_loader)

        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)

        # Calculate confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)

        # Calculate per-class metrics
        class_report = classification_report(
            all_labels, all_predictions,
            output_dict=True, zero_division=0
        )

        # Calculate precision, recall, F1
        from sklearn.metrics import precision_score, recall_score, f1_score
        precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)

        # Create results dictionary
        results = {
            'model_name': model_name,
            'test_loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': class_report,
            'total_samples': total,
            'correct_predictions': correct,
            'predictions': all_predictions,
            'labels': all_labels
        }

        # Print results
        self.print_test_results(results)

        return results

    def print_test_results(self, results):
        """Print test results in a formatted way"""
        print(f"\n{'=' * 60}")
        print(f"TEST RESULTS: {results['model_name'].upper()}")
        print(f"{'=' * 60}")
        print(f"Test Loss: {results['test_loss']:.4f}")
        print(f"Accuracy: {results['accuracy']:.2f}%")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall: {results['recall']:.4f}")
        print(f"F1-Score: {results['f1_score']:.4f}")
        print(f"\nCorrect/Total: {results['correct_predictions']}/{results['total_samples']}")

    def generate_comprehensive_report(self, baseline_results, proposed_results):
        """Generate comprehensive test report comparing both models"""
        print(f"\n{'=' * 60}")
        print("COMPREHENSIVE MODEL COMPARISON REPORT")
        print(f"{'=' * 60}")

        report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'models_tested': ['baseline', 'proposed'],
            'baseline_results': baseline_results,
            'proposed_results': proposed_results,
            'improvement_metrics': {}
        }

        # Calculate improvements
        metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score', 'test_loss']
        for metric in metrics_to_compare:
            baseline_val = baseline_results[metric]
            proposed_val = proposed_results[metric]

            if metric == 'test_loss':
                improvement = baseline_val - proposed_val
                percent_improvement = (improvement / baseline_val) * 100 if baseline_val != 0 else 0
            else:
                improvement = proposed_val - baseline_val
                percent_improvement = (improvement / baseline_val) * 100 if baseline_val != 0 else 0

            report['improvement_metrics'][metric] = {
                'baseline': baseline_val,
                'proposed': proposed_val,
                'absolute_improvement': improvement,
                'percent_improvement': percent_improvement
            }

        # Print comparison
        print(f"\n{'Metric':<15} {'Baseline':<12} {'Proposed':<12} {'Improvement':<15} {'% Change':<10}")
        print(f"{'-' * 15:<15} {'-' * 12:<12} {'-' * 12:<12} {'-' * 15:<15} {'-' * 10:<10}")

        for metric, values in report['improvement_metrics'].items():
            metric_name = metric.replace('_', ' ').title()
            if metric == 'test_loss':
                imp_sign = '-' if values['absolute_improvement'] > 0 else '+'
                print(f"{metric_name:<15} {values['baseline']:<12.4f} {values['proposed']:<12.4f} "
                      f"{imp_sign}{abs(values['absolute_improvement']):<14.4f} {values['percent_improvement']:<9.2f}%")
            else:
                imp_sign = '+' if values['absolute_improvement'] > 0 else '-'
                if metric == 'accuracy':
                    baseline_display = f"{values['baseline']:.2f}%"
                    proposed_display = f"{values['proposed']:.2f}%"
                else:
                    baseline_display = f"{values['baseline']:.2%}"
                    proposed_display = f"{values['proposed']:.2%}"

                print(f"{metric_name:<15} {baseline_display:<12} {proposed_display:<12} "
                      f"{imp_sign}{abs(values['absolute_improvement']):<14.2%} {values['percent_improvement']:<9.2f}%")

        # Save report
        self.save_test_report(report)

        return report

    def save_test_report(self, report):
        """Save test report to file"""
        report_dir = os.path.join(self.config.RESULTS_DIR, 'test_reports')
        os.makedirs(report_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save as JSON
        json_path = os.path.join(report_dir, f'test_report_{timestamp}.json')

        # Convert numpy arrays to lists for JSON serialization
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(item) for item in obj]
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            else:
                return obj

        with open(json_path, 'w') as f:
            json.dump(make_serializable(report), f, indent=2)

        print(f"\nTest report saved to: {json_path}")

    def run_complete_test(self):
        """Run complete testing pipeline"""
        print("Loading test dataset...")
        _, test_loader = create_data_loaders(self.config)

        # Test baseline model
        baseline_model, _ = self.load_trained_model('baseline')
        baseline_results = self.test_model_performance(baseline_model, 'baseline', test_loader)

        # Test proposed model
        proposed_model, _ = self.load_trained_model('proposed')
        proposed_results = self.test_model_performance(proposed_model, 'proposed', test_loader)

        # Generate comprehensive report
        report = self.generate_comprehensive_report(baseline_results, proposed_results)

        return baseline_results, proposed_results, report


def main():
    # Initialize configuration
    config = Config()

    # Initialize tester
    tester = ModelTester(config)

    try:
        # Run complete test
        baseline_results, proposed_results, report = tester.run_complete_test()

        print("\n" + "=" * 60)
        print("✅ TESTING COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        return baseline_results, proposed_results, report

    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease train the models first using:")
        print("  python main.py --mode train --model both --epochs 10")
        return None
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()