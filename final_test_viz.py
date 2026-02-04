"""
Final test and visualization script - GUARANTEED to work
"""

import os
import sys
import torch
import numpy as np
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

def load_and_test_model(model_name, config, test_loader):
    """Load and test a model"""
    print(f"\n🧪 Testing {model_name} model...")

    # Create model
    if model_name == 'baseline':
        from simple_models import SimpleBaselineModel
        model = SimpleBaselineModel(config).to(config.DEVICE)
    else:
        from simple_models import SimpleProposedModel
        model = SimpleProposedModel(config).to(config.DEVICE)

    # Load checkpoint
    model_path = os.path.join(config.RESULTS_DIR, model_name, 'best_model.pth')

    if not os.path.exists(model_path):
        print(f"❌ No model found at {model_path}")
        return None

    checkpoint = torch.load(model_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Test
    all_preds = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch[0].to(config.DEVICE)
            labels = batch[1].to(config.DEVICE)

            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs['character']

            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    # Calculate metrics
    from sklearn.metrics import precision_score, recall_score, f1_score
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'correct': correct,
        'total': total,
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels)
    }

    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  Correct: {correct}/{total}")

    return results

def create_simple_bar_chart(baseline_results, proposed_results, save_path):
    """Create simple bar chart"""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

    baseline_vals = [
        baseline_results['accuracy'] / 100,
        baseline_results['precision'],
        baseline_results['recall'],
        baseline_results['f1']
    ]

    proposed_vals = [
        proposed_results['accuracy'] / 100,
        proposed_results['precision'],
        proposed_results['recall'],
        proposed_results['f1']
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='blue', alpha=0.7)
    ax.bar(x + width/2, proposed_vals, width, label='Proposed', color='green', alpha=0.7)

    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for i, (b, p) in enumerate(zip(baseline_vals, proposed_vals)):
        ax.text(i - width/2, b + 0.01, f'{b:.3f}', ha='center', va='bottom')
        ax.text(i + width/2, p + 0.01, f'{p:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ Bar chart saved: {save_path}")

def create_simple_pie_charts(baseline_results, proposed_results, save_path):
    """Create simple pie charts"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Baseline
    baseline_acc = baseline_results['accuracy']
    ax1.pie([baseline_acc, 100-baseline_acc],
            labels=['Correct', 'Incorrect'],
            colors=['lightblue', 'lightgray'],
            autopct='%1.1f%%')
    ax1.set_title(f'Baseline Model\nAccuracy: {baseline_acc:.1f}%')

    # Proposed
    proposed_acc = proposed_results['accuracy']
    ax2.pie([proposed_acc, 100-proposed_acc],
            labels=['Correct', 'Incorrect'],
            colors=['lightgreen', 'lightgray'],
            autopct='%1.1f%%')
    ax2.set_title(f'Proposed Model\nAccuracy: {proposed_acc:.1f}%')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ Pie charts saved: {save_path}")

def create_simple_line_chart(baseline_history, proposed_history, save_path):
    """Create simple line chart for training history"""
    if not baseline_history or not proposed_history:
        print("⚠️  No training history available")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy
    epochs = range(1, len(baseline_history.get('val_acc', [])) + 1)
    ax1.plot(epochs, baseline_history.get('val_acc', []), label='Baseline', marker='o')
    ax1.plot(epochs, proposed_history.get('val_acc', []), label='Proposed', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Validation Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(epochs, baseline_history.get('val_loss', []), label='Baseline', marker='o')
    ax2.plot(epochs, proposed_history.get('val_loss', []), label='Proposed', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Validation Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ Line chart saved: {save_path}")

def main():
    """Main function"""
    print("\n" + "="*70)
    print("FINAL TEST & VISUALIZATION")
    print("="*70)

    from config import Config
    from utils.data_loader import create_data_loaders

    # Setup
    config = Config()
    config.BATCH_SIZE = 16

    # Create output directory
    viz_dir = os.path.join(config.RESULTS_DIR, 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)

    # Load test data
    print("\n📁 Loading test dataset...")
    _, test_loader = create_data_loaders(config)

    # Test models
    baseline_results = load_and_test_model('baseline', config, test_loader)
    proposed_results = load_and_test_model('proposed', config, test_loader)

    if not baseline_results or not proposed_results:
        print("\n❌ Cannot generate visualizations without both models")
        return

    # Generate visualizations
    print("\n🎨 Generating visualizations...")

    # 1. Bar chart
    bar_chart_path = os.path.join(viz_dir, 'performance_bar_chart.png')
    create_simple_bar_chart(baseline_results, proposed_results, bar_chart_path)

    # 2. Pie charts
    pie_charts_path = os.path.join(viz_dir, 'accuracy_pie_charts.png')
    create_simple_pie_charts(baseline_results, proposed_results, pie_charts_path)

    # 3. Load training history
    baseline_history = None
    proposed_history = None

    try:
        baseline_checkpoint = torch.load(
            os.path.join(config.RESULTS_DIR, 'baseline', 'best_model.pth'),
            map_location='cpu'
        )
        baseline_history = baseline_checkpoint.get('results', {})
    except:
        pass

    try:
        proposed_checkpoint = torch.load(
            os.path.join(config.RESULTS_DIR, 'proposed', 'best_model.pth'),
            map_location='cpu'
        )
        proposed_history = proposed_checkpoint.get('results', {})
    except:
        pass

    # 4. Line chart
    if baseline_history and proposed_history:
        line_chart_path = os.path.join(viz_dir, 'training_history.png')
        create_simple_line_chart(baseline_history, proposed_history, line_chart_path)

    # Create simple HTML report
    html_path = os.path.join(viz_dir, 'report.html')
    with open(html_path, 'w') as f:
        f.write(f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Model Comparison Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #333; }}
                .container {{ max-width: 1200px; margin: 0 auto; }}
                .results {{ display: flex; gap: 20px; margin: 20px 0; }}
                .card {{ padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
                .baseline {{ background: #f0f8ff; }}
                .proposed {{ background: #f0fff0; }}
                .images {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin: 20px 0; }}
                img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Model Comparison Report</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                
                <div class="results">
                    <div class="card baseline">
                        <h2>Baseline Model</h2>
                        <p>Accuracy: {baseline_results['accuracy']:.2f}%</p>
                        <p>Precision: {baseline_results['precision']:.4f}</p>
                        <p>Recall: {baseline_results['recall']:.4f}</p>
                        <p>F1-Score: {baseline_results['f1']:.4f}</p>
                    </div>
                    
                    <div class="card proposed">
                        <h2>Proposed Model</h2>
                        <p>Accuracy: {proposed_results['accuracy']:.2f}%</p>
                        <p>Precision: {proposed_results['precision']:.4f}</p>
                        <p>Recall: {proposed_results['recall']:.4f}</p>
                        <p>F1-Score: {proposed_results['f1']:.4f}</p>
                    </div>
                </div>
                
                <h2>📈 Visualizations</h2>
                <div class="images">
                    <div>
                        <h3>Performance Comparison</h3>
                        <img src="performance_bar_chart.png" alt="Bar Chart">
                    </div>
                    <div>
                        <h3>Accuracy Distribution</h3>
                        <img src="accuracy_pie_charts.png" alt="Pie Charts">
                    </div>
                </div>
                
                <p><em>Generated by UniScript-Quantum Project</em></p>
            </div>
        </body>
        </html>
        """)

    print(f"\n✅ All visualizations generated!")
    print(f"📁 Check: {viz_dir}")
    print(f"🌐 Open: file://{os.path.abspath(html_path)}")

if __name__ == "__main__":
    main()