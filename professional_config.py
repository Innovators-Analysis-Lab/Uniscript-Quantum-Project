"""
Professional Configuration
"""

import torch
import os

class ProfessionalConfig:
    """Professional configuration"""

    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Image size
    IMG_SIZE = 128

    # Model parameters
    NUM_CLASSES = 35
    BATCH_SIZE = 32
    EPOCHS = 30
    LEARNING_RATE = 0.001

    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    RESULTS_DIR = os.path.join(BASE_DIR, 'professional_results')
    VISUALIZATION_DIR = os.path.join(RESULTS_DIR, 'visualizations')
    CHECKPOINT_DIR = os.path.join(RESULTS_DIR, 'checkpoints')

    # Create directories
    for dir_path in [DATA_DIR, RESULTS_DIR, VISUALIZATION_DIR, CHECKPOINT_DIR]:
        os.makedirs(dir_path, exist_ok=True)

    def __init__(self):
        print(f"🔧 Configuration initialized on {self.DEVICE}")