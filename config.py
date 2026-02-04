import torch
import os


class ProfessionalConfig:
    """Professional configuration for UniScript-Quantum project"""

    # Device configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataset configuration
    TOTAL_CHARS = 35000
    SCRIPT_SIZE = {
        'Devanagari': 5000,
        'Latin': 5000,
        'Arabic': 5000,
        'Chinese_Japanese': 5000,
        'Other_Asian': 5000,
        'Ancient': 5000,
        'Synthetic_Degraded': 5000
    }

    # Image configuration
    IMG_SIZE = 128  # Increased from 64 for better feature extraction
    CHANNELS = 1  # Grayscale

    # Model parameters
    NUM_CLASSES = 35
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0005
    EPOCHS = 50

    # Enhanced baseline model parameters
    BASELINE_CAPSULE_DIM = 8
    BASELINE_NUM_CAPSULES = 32
    BASELINE_LSTM_HIDDEN = 512

    # Enhanced proposed model parameters
    PROPOSED_QUANTUM_BITS = 4
    PROPOSED_TRANSFORMER_HEADS = 8
    PROPOSED_TRANSFORMER_LAYERS = 4

    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    RESULTS_DIR = os.path.join(BASE_DIR, 'professional_results')
    CHECKPOINT_DIR = os.path.join(RESULTS_DIR, 'checkpoints')
    VISUALIZATION_DIR = os.path.join(RESULTS_DIR, 'visualizations')

    # Create directories
    for dir_path in [DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR, VISUALIZATION_DIR]:
        os.makedirs(dir_path, exist_ok=True)