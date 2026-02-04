"""
Improved trainer with FIXED scheduler issue
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import time

class ImprovedTrainer:
    def __init__(self, config, model_name='baseline'):
        self.config = config
        self.model_name = model_name

        # Initialize optimized model
        if model_name == 'baseline':
            try:
                from optimized_baseline_model import OptimizedCapsNetLSTM
                self.model = OptimizedCapsNetLSTM(config).to(config.DEVICE)
            except ImportError:
                # Fallback to simplified model
                self.model = self._create_simple_baseline(config).to(config.DEVICE)
        else:
            try:
                from improved_proposed_model import ImprovedUniScriptQuantumModel
                self.model = ImprovedUniScriptQuantumModel(config).to(config.DEVICE)
            except ImportError:
                # Fallback to simplified model
                self.model = self._create_simple_proposed(config).to(config.DEVICE)

        # Print model info
        self._print_model_info()

        # Better optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )

        # FIXED: Initialize scheduler later when we know steps_per_epoch
        self.scheduler = None
        self.steps_per_epoch = None

        # Gradient clipping
        self.grad_clip = 1.0

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Results tracking
        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []

    def _create_simple_baseline(self, config):
        """Create extremely simple baseline model if import fails"""
        class SimpleBaseline(nn.Module):
            def __init__(self, config):
                super(SimpleBaseline, self).__init__()
                self.conv = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1))
                )
                self.classifier = nn.Sequential(
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, config.NUM_CLASSES)
                )

            def forward(self, x):
                x = self.conv(x)
                x = x.view(x.size(0), -1)
                x = self.classifier(x)
                return x

        return SimpleBaseline(config)

    def _create_simple_proposed(self, config):
        """Create simple proposed model if import fails"""
        class SimpleProposed(nn.Module):
            def __init__(self, config):
                super(SimpleProposed, self).__init__()
                # Feature extractor
                self.features = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1))
                )

                # Quantum-inspired layer
                self.quantum = nn.Sequential(
                    nn.Linear(128, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 128),
                    nn.ReLU()
                )

                # Classifier
                self.classifier = nn.Sequential(
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, config.NUM_CLASSES)
                )

            def forward(self, x):
                features = self.features(x)
                features = features.view(features.size(0), -1)

                quantum = self.quantum(features)

                combined = torch.cat([features, quantum], dim=1)
                output = self.classifier(combined)

                return {'character': output}

        return SimpleProposed(config)

    def _print_model_info(self):
        """Print detailed model information"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        print(f"\n🤖 {self.model_name.upper()} MODEL INFO")
        print("-" * 50)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Model size: {total_params * 4 / (1024**2):.2f} MB")

        # Memory estimate
        batch_size = self.config.BATCH_SIZE
        if batch_size > 0:
            input_tensor = torch.randn(batch_size, 1, self.config.IMG_SIZE, self.config.IMG_SIZE)
            try:
                with torch.no_grad():
                    output = self.model(input_tensor.to(self.config.DEVICE) if hasattr(self.model, 'forward') else input_tensor)
                print(f"✅ Model forward pass works")
            except Exception as e:
                print(f"⚠️  Model test failed: {e}")

    def _init_scheduler(self, steps_per_epoch):
        """Initialize scheduler with correct steps"""
        self.steps_per_epoch = steps_per_epoch
        total_steps = self.config.EPOCHS * steps_per_epoch

        # Use CosineAnnealingLR instead of OneCycleLR for simplicity
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=1e-6
        )

        print(f"  📈 Scheduler initialized: {total_steps} total steps")

    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        # Initialize scheduler on first epoch if not done
        if self.scheduler is None:
            self._init_scheduler(len(train_loader))

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS}')

        for batch_idx, (images, labels, *_) in enumerate(pbar):
            # Get data (handles both (img, label) and (img, label, script_label) formats)
            if isinstance(labels, tuple):
                labels = labels[0]  # Take first element if it's a tuple

            images = images.to(self.config.DEVICE)
            labels = labels.to(self.config.DEVICE)

            # Clear gradients
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(images)
            if isinstance(outputs, dict):
                outputs = outputs['character']

            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            # Optimizer step
            self.optimizer.step()

            # Update scheduler PER BATCH
            self.scheduler.step()

            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Update progress bar
            current_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100 * correct / total:.2f}%',
                'LR': f'{current_lr:.2e}'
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
            for images, labels, *_ in val_loader:
                if isinstance(labels, tuple):
                    labels = labels[0]

                images = images.to(self.config.DEVICE)
                labels = labels.to(self.config.DEVICE)

                # Forward pass
                outputs = self.model(images)
                if isinstance(outputs, dict):
                    outputs = outputs['character']

                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total

        # Calculate metrics
        from sklearn.metrics import precision_score, recall_score, f1_score
        try:
            precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
            recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
            f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        except:
            precision = recall = f1 = 0.0

        return avg_loss, accuracy, precision, recall, f1

    def train(self, train_loader, val_loader):
        """Complete training procedure"""
        print(f"\n🚀 Training {self.model_name} model...")
        print(f"Device: {self.config.DEVICE}")

        best_val_acc = 0
        best_epoch = 0

        for epoch in range(self.config.EPOCHS):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch+1}/{self.config.EPOCHS}")
            start_time = time.time()

            # Train
            train_loss, train_acc = self.train_epoch(train_loader, epoch)

            # Validate
            val_loss, val_acc, precision, recall, f1 = self.validate(val_loader)

            # Store metrics
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            epoch_time = time.time() - start_time

            # Print results
            print(f"\n📊 Results:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
            print(f"  Time: {epoch_time:.2f}s, LR: {self.optimizer.param_groups[0]['lr']:.2e}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                self._save_model('best_model.pth')
                print(f"  🎯 New best model! (Accuracy: {val_acc:.2f}%)")

            # Save checkpoint
            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.config.EPOCHS:
                self._save_model(f'checkpoint_epoch_{epoch+1}.pth')

        # Save final model
        self._save_model('final_model.pth')

        # Print final summary
        print(f"\n{'='*50}")
        print(f"✅ Training completed!")
        print(f"Best Validation Accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
        print(f"Final Validation Accuracy: {self.val_accs[-1]:.2f}%")

        return {
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'best_val_acc': best_val_acc,
            'best_epoch': best_epoch
        }

    def _save_model(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'config': self.config.__dict__
        }

        save_dir = os.path.join(self.config.RESULTS_DIR, self.model_name)
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, filename)
        torch.save(checkpoint, save_path)
        print(f"  💾 Model saved to {save_path}")