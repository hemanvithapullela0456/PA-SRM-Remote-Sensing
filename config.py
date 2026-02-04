"""
Configuration file for PA-SRM training and testing
FIXED VERSION - Corrected dataset splits and TOP_K value
"""

import os

class Config:
    # ==================== Paths ====================
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')
    CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
    LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')
    
    # Dataset paths
    NWPU_PATH = os.path.join(DATA_ROOT, 'NWPU-RESISC45')
    WHU_PATH = os.path.join(DATA_ROOT, 'WHU-RS19')
    UCM_PATH = os.path.join(DATA_ROOT, 'UCM')
    AID_PATH = os.path.join(DATA_ROOT, 'AID')
    
    # ==================== Model Parameters ====================
    # Backbone
    BACKBONE = 'ResNet12'
    INPUT_CHANNELS = 3
    FEATURE_DIM = 640
    
    # PRA Module
    M = 3  # Grid division (3x3 = 9 regions)
    
    # LDC Module
    # FIXED: Changed from 6 to 9 based on Figure 9 in paper
    TOP_K = 9  # Number of discriminative regions to select
               # Paper shows optimal at 9 for 3x3 grid on NWPU-RESISC45
    
    # ==================== Training Parameters ====================
    # Optimizer
    OPTIMIZER = 'SGD'
    LEARNING_RATE = 0.1
    MOMENTUM = 0.95
    WEIGHT_DECAY = 1e-4
    
    # Learning rate schedule
    LR_SCHEDULE = 'step'  # 'step' or 'cosine'
    # IMPROVED: Better decay schedule for 30 epochs
    LR_DECAY_EPOCHS = [15, 25]  # Decay at epoch 15 and 25
    LR_DECAY_RATE = 0.1
    
    # Training
    NUM_EPOCHS = 30
    # IMPROVED: Increased episodes per epoch for more stable training
    EPISODES_PER_EPOCH = 600  # 600 episodes * 30 epochs = 18,000 total episodes
    
    # ==================== Few-Shot Learning Setup ====================
    # Task configuration
    N_WAY = 5  # Number of classes per episode
    K_SHOT_TRAIN = 1  # Number of support examples per class during training
    K_SHOT_TEST = 1  # Number of support examples per class during testing
    N_QUERY_TRAIN = 15  # Number of query examples per class during training
    N_QUERY_TEST = 15  # Number of query examples per class during testing
    
    # Test settings
    TEST_EPISODES = 2000  # Number of episodes for testing
    
    # ==================== Data Parameters ====================
    IMAGE_SIZE = 84  # Resize images to 84x84 as per paper
    
    # Data augmentation (during training)
    USE_AUGMENTATION = True
    RANDOM_CROP = True
    RANDOM_FLIP = True
    COLOR_JITTER = True
    
    # Normalization (ImageNet stats)
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    
    # ==================== Hardware ====================
    # GPU settings
    USE_CUDA = True
    GPU_IDS = [0]  # List of GPU IDs to use
    NUM_WORKERS = 4  # Number of data loading workers
    PIN_MEMORY = True
    
    # Mixed precision training (can reduce memory usage)
    USE_AMP = False  # Set to True if you have limited GPU memory
    
    # ==================== Logging ====================
    PRINT_FREQ = 10  # Print training stats every N episodes
    SAVE_FREQ = 5  # Save checkpoint every N epochs
    
    # Tensorboard
    USE_TENSORBOARD = True
    
    # ==================== Checkpointing ====================
    RESUME = False  # Resume from checkpoint
    RESUME_PATH = None  # Path to checkpoint file
    
    SAVE_BEST = True  # Save best model based on validation accuracy
    
    # ==================== Dataset Splits ====================
    # FIXED: Corrected splits based on Figure 4 in the paper
    # NOTE: Make sure your dataset folder names match these EXACTLY (including underscores)
    
    NWPU_SPLIT = {
        'train': [
            # 20 training classes from Figure 4
            'river', 'parking_lot', 'ground_track_field', 'medium_residential',
            'dense_residential', 'basketball_court', 'circular_farmland',
            'intersection', 'airport', 'forest', 'thermal_power_station',
            'storage_tank', 'terrace', 'railway_station', 'tennis_court',
            'snowberg', 'industrial_area', 'runway', 'overpass', 'commercial_area'
        ],
        'val': [
            # 10 validation classes from Figure 4  
            'church', 'mobile_home_park', 'stadium', 'roundabout', 'chaparral',
            'airplane', 'cloud', 'ship', 'golf_course', 'meadow'
        ],
        'test': [
            # 15 test classes from Figure 4
            'harbor', 'freeway', 'lake', 'wetland', 'baseball_diamond',
            'island', 'railway', 'mountain', 'sparse_residential', 'palace',
            'bridge', 'desert', 'sea_ice', 'beach', 'rectangular_farmland'
        ]
    }
    
    WHU_SPLIT = {
        'train': [
            # 9 training classes from Figure 4
            'parking', 'port', 'residential', 'bridge', 'industrial',
            'mountain', 'airport', 'footballfield', 'desert'
        ],
        'val': [
            # 5 validation classes from Figure 4
            'railway_station', 'beach', 'forest', 'farmland', 'park'
        ],
        'test': [
            # 5 test classes from Figure 4
            'intersection', 'storagetanks', 'airplane', 'runway', 'viaduct'
        ]
    }
    
    UCM_SPLIT = {
        'train': [
            # 9 training classes from Figure 4
            'agricultural', 'airplane', 'baseballdiamond', 'beach', 'buildings',
            'chaparral', 'denseresidential', 'forest', 'freeway', 'harbor',
            'overpass', 'parkinglot', 'mediumresidential'
        ],
        'val': [
            # 4 validation classes from Figure 4
            'intersection', 'storagetanks', 'airplane', 'runway'
        ],
        'test': [
            # 8 test classes from Figure 4
            'mediumresidential', 'mountain', 'park', 'parking', 'playground',
            'golfcourse', 'river', 'sparseresidential', 'tenniscourt', 
            'beach', 'mobilehomepark'
        ]
    }
    
    AID_SPLIT = {
        'train': [
            # Training classes from Figure 4 (approximate - paper doesn't show all)
            'Airport', 'BareLand', 'BaseballField', 'Beach', 'Bridge',
            'Center', 'Church', 'Commercial', 'DenseResidential', 'Desert',
            'Farmland', 'Forest', 'Industrial', 'Meadow', 'MediumResidential'
        ],
        'val': [
            # Validation classes
            'Mountain', 'Park', 'Parking', 'Playground', 'Pond'
        ],
        'test': [
            # Test classes
            'Port', 'RailwayStation', 'Resort', 'River', 'School',
            'SparseResidential', 'Square', 'Stadium', 'StorageTanks', 'Viaduct'
        ]
    }
    
    # ==================== Memory Optimization ====================
    # If you have GPU memory issues:
    GRADIENT_ACCUMULATION = 1  # Accumulate gradients over N batches
    CHECKPOINT_GRADIENT = False  # Use gradient checkpointing to save memory
    
    @classmethod
    def display(cls):
        """Display all configuration settings"""
        print("\n" + "="*60)
        print("PA-SRM Configuration (FIXED VERSION)")
        print("="*60)
        for attr in dir(cls):
            if not attr.startswith('_') and attr.isupper():
                value = getattr(cls, attr)
                if isinstance(value, dict) and 'SPLIT' in attr:
                    print(f"\n{attr}:")
                    for split, classes in value.items():
                        print(f"  {split}: {len(classes)} classes")
                else:
                    print(f"{attr}: {value}")
        print("="*60 + "\n")


if __name__ == "__main__":
    Config.display()