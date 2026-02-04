"""
Dataset Generator for UniScript-Quantum Project
"""

import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
import random
from tqdm import tqdm


class SyntheticDatasetGenerator:
    """Generate synthetic dataset"""

    def __init__(self, config):
        self.config = config
        self.img_size = config.IMG_SIZE

    def generate_dataset(self):
        """Generate complete dataset"""
        print("Generating synthetic dataset...")

        total_samples = self.config.TOTAL_CHARS
        data = []
        labels = []

        for i in tqdm(range(total_samples)):
            # Create random image
            img_array = self.generate_random_image()
            data.append(img_array)
            labels.append(i % self.config.NUM_CLASSES)

        # Convert to numpy arrays
        data = np.array(data, dtype=np.float32).reshape(-1, 1, self.img_size, self.img_size)
        labels = np.array(labels, dtype=np.int64)

        # Save dataset
        save_dir = os.path.join(self.config.DATA_DIR, 'processed')
        os.makedirs(save_dir, exist_ok=True)

        np.save(os.path.join(save_dir, 'data.npy'), data)
        np.save(os.path.join(save_dir, 'labels.npy'), labels)

        print(f"✅ Dataset generated: {len(data)} samples")
        print(f"   Data shape: {data.shape}")
        print(f"   Labels shape: {labels.shape}")

        return data, labels

    def generate_random_image(self):
        """Generate a random character image"""
        img = Image.new('L', (self.img_size, self.img_size), color=255)
        draw = ImageDraw.Draw(img)

        # Draw random shape (rectangle or circle)
        if random.random() > 0.5:
            # Draw rectangle
            x1 = random.randint(10, self.img_size // 2)
            y1 = random.randint(10, self.img_size // 2)
            x2 = random.randint(self.img_size // 2, self.img_size - 10)
            y2 = random.randint(self.img_size // 2, self.img_size - 10)
            draw.rectangle([x1, y1, x2, y2], outline=0, width=2)
        else:
            # Draw circle
            center_x = random.randint(20, self.img_size - 20)
            center_y = random.randint(20, self.img_size - 20)
            radius = random.randint(10, 30)
            draw.ellipse([center_x - radius, center_y - radius,
                          center_x + radius, center_y + radius], outline=0, width=2)

        # Convert to numpy array and normalize
        img_array = np.array(img) / 255.0

        return img_array