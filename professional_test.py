"""
Professional Testing Module
"""

import torch
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class ProfessionalTester:
    """Professional model tester"""

    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE

    def test_model(self, model, test_loader, model_name):
        """Test a model"""
        print(f"\n🧪 Testing {model_name} model...")

        model.eval()
        all_preds = []
        all_labels = []
        test_loss = 0
        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for batch in test_loader:
                if len(batch) == 3:
                    images, labels, _ = batch
                else:
                    images, labels = batch

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                test_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds) * 100
        precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        avg_loss = test_loss / len(test_loader)

        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'test_loss': avg_loss,
            'confusion_matrix': cm,
            'predictions': all_preds,
            'labels': all_labels,
            'total_samples': len(all_labels),
            'correct_predictions': sum(np.array(all_preds) == np.array(all_labels))
        }

        print(f"📊 {model_name} Results:")
        print(f"   Accuracy: {accuracy:.2f}%")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall: {recall:.4f}")
        print(f"   F1-Score: {f1:.4f}")
        print(f"   Test Loss: {avg_loss:.4f}")

        return results