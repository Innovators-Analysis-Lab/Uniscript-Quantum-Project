import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import time

from models.baseline_model import CapsNetLSTM
from models.proposed_model import UniScriptQuantumModel
from utils.data_loader import create_data_loaders
from utils.metrics import ModelMetrics
from config import Config


class Trainer:
    def __init__(self, config, model_name='baseline'):
        self.config = config
        self.model_name = model_name

        # Initialize model
        if model_name == 'baseline':
            self.model = CapsNetLSTM(config).to(config.DEVICE)
        else:
            self.model = UniScriptQuantumModel(config).to(config.DEVICE)

        # Print model summary
        self.print_model_summary()

        # Loss functions
        self.criterion_char = nn.CrossEntropyLoss()
        self.criterion_script = nn.CrossEntropyLoss()
        self.criterion_degradation = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=1e-5
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=5, verbose=True
        )

        # Metrics tracker
        self.metrics = ModelMetrics()

        # Create results directory
        self.results_dir = os.path.join(config.RESULTS_DIR, model_name)
        os.makedirs(self.results_dir, exist_ok=True)

    def print_model_summary(self):
        """Print model architecture summary"""
        print(f"\nModel: {self.model_name}")
        print("-" * 50)
        print(f"Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")

        # Print layer details
        print("\nLayer details:")
        for name, module in self.model.named_children():
            num_params = sum(p.numel() for p in module.parameters())
            print(f"  {name}: {num_params:,} parameters")

    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{self.config.EPOCHS}')

        for batch_idx, batch in enumerate(pbar):
            # Handle different batch formats
            if len(batch) == 3:
                images, char_labels, script_labels = batch
                images = images.to(self.config.DEVICE)
                char_labels = char_labels.to(self.config.DEVICE)
                script_labels = script_labels.to(self.config.DEVICE)
            else:
                images, char_labels = batch
                images = images.to(self.config.DEVICE)
                char_labels = char_labels.to(self.config.DEVICE)
                script_labels = None

            # Forward pass
            self.optimizer.zero_grad()

            if self.model_name == 'baseline':
                outputs = self.model(images)
                loss = self.criterion_char(outputs, char_labels)
                _, predicted = torch.max(outputs.data, 1)
            else:
                outputs = self.model(images)
                loss_char = self.criterion_char(outputs['character'], char_labels)

                if script_labels is not None:
                    loss_script = self.criterion_script(outputs['script'], script_labels)
                    loss = loss_char + 0.3 * loss_script  # Weighted loss
                else:
                    loss = loss_char

                _, predicted = torch.max(outputs['character'].data, 1)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Statistics
            total_loss += loss.item()
            total += char_labels.size(0)
            correct += (predicted == char_labels).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100 * correct / total:.2f}%'
            })

        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    images, char_labels, script_labels = batch
                    images = images.to(self.config.DEVICE)
                    char_labels = char_labels.to(self.config.DEVICE)
                    script_labels = script_labels.to(self.config.DEVICE)
                else:
                    images, char_labels = batch
                    images = images.to(self.config.DEVICE)
                    char_labels = char_labels.to(self.config.DEVICE)
                    script_labels = None

                # Forward pass
                if self.model_name == 'baseline':
                    outputs = self.model(images)
                    loss = self.criterion_char(outputs, char_labels)
                    _, predicted = torch.max(outputs.data, 1)
                else:
                    outputs = self.model(images)
                    loss_char = self.criterion_char(outputs['character'], char_labels)

                    if script_labels is not None:
                        loss_script = self.criterion_script(outputs['script'], script_labels)
                        loss = loss_char + 0.3 * loss_script
                    else:
                        loss = loss_char

                    _, predicted = torch.max(outputs['character'].data, 1)

                total_loss += loss.item()
                total += char_labels.size(0)
                correct += (predicted == char_labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(char_labels.cpu().numpy())

        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total

        # Compute metrics
        metrics = self.metrics.compute_metrics(np.array(all_labels), np.array(all_preds))

        return avg_loss, accuracy, metrics

    def train(self, train_loader, val_loader):
        """Full training procedure"""
        print(f"\nTraining {self.model_name} model...")
        print(f"Device: {self.config.DEVICE}")

        best_val_acc = 0

        for epoch in range(self.config.EPOCHS):
            print(f"\n{'=' * 50}")
            print(f"Epoch {epoch + 1}/{self.config.EPOCHS}")
            start_time = time.time()

            # Train
            train_loss, train_acc = self.train_epoch(train_loader, epoch)

            # Validate
            val_loss, val_acc, metrics = self.validate(val_loader)

            # Update learning rate
            self.scheduler.step(val_acc)

            # Update metrics
            self.metrics.update_history(train_loss, train_acc, val_loss, val_acc, metrics)

            epoch_time = time.time() - start_time

            # Print results
            print(f"\nResults:")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(
                f"Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1_score']:.4f}")
            print(f"Epoch Time: {epoch_time:.2f} seconds")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model('best_model.pth')
                print(f"✅ New best model saved! (Accuracy: {val_acc:.2f}%)")

            # Save checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_model(f'checkpoint_epoch_{epoch + 1}.pth')

        # Save final model
        self.save_model('final_model.pth')

        # Print final results
        final_metrics = self.metrics.get_final_metrics()
        print(f"\n{'=' * 50}")
        print(f"Training completed!")
        print(f"Best Validation Accuracy: {final_metrics['best_val_acc']:.2f}% at epoch {final_metrics['best_epoch']}")
        print(f"Final Validation Accuracy: {final_metrics['final_val_acc']:.2f}%")

        return self.metrics

    def save_model(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': self.metrics.history,
            'config': self.config.__dict__
        }

        save_path = os.path.join(self.results_dir, filename)
        torch.save(checkpoint, save_path)
        print(f"Model saved to {save_path}")

    def load_model(self, filename):
        """Load model checkpoint"""
        load_path = os.path.join(self.results_dir, filename)
        checkpoint = torch.load(load_path, map_location=self.config.DEVICE)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.metrics.history = checkpoint['metrics']

        print(f"Model loaded from {load_path}")


def main():
    # Initialize configuration
    config = Config()

    # Generate or load dataset
    data_path = os.path.join(config.DATA_DIR, 'processed')
    if not os.path.exists(os.path.join(data_path, 'data.npy')):
        print("Dataset not found. Generating synthetic dataset...")
        from dataset_generator import SyntheticDatasetGenerator
        generator = SyntheticDatasetGenerator(config)
        generator.generate_dataset()

    # Create data loaders
    train_loader, test_loader = create_data_loaders(config)

    # Train baseline model
    print("\n" + "=" * 60)
    print("TRAINING BASELINE MODEL (CapsNet + LSTM)")
    print("=" * 60)

    baseline_trainer = Trainer(config, model_name='baseline')
    baseline_metrics = baseline_trainer.train(train_loader, test_loader)

    # Train proposed model
    print("\n" + "=" * 60)
    print("TRAINING PROPOSED MODEL (UniScript-Quantum)")
    print("=" * 60)

    proposed_trainer = Trainer(config, model_name='proposed')
    proposed_metrics = proposed_trainer.train(train_loader, test_loader)

    return baseline_metrics, proposed_metrics


if __name__ == "__main__":
    baseline_metrics, proposed_metrics = main()