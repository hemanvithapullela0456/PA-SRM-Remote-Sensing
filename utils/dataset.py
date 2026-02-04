"""
Dataset utilities for few-shot learning
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import random
import numpy as np


class FewShotDataset(Dataset):
    """
    Few-shot learning dataset for remote sensing images
    """
    def __init__(self, root_dir, classes, image_size=84, augment=False):
        """
        Args:
            root_dir: Root directory of the dataset
            classes: List of class names to use
            image_size: Size to resize images
            augment: Whether to apply data augmentation
        """
        self.root_dir = root_dir
        self.classes = classes
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.image_size = image_size
        
        # Setup transforms
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        
        # Load all image paths
        self.data = []
        for class_name in classes:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    self.data.append({
                        'path': img_path,
                        'class': class_name,
                        'label': self.class_to_idx[class_name]
                    })
        
        # Group by class for sampling
        self.class_to_images = {cls: [] for cls in classes}
        for item in self.data:
            self.class_to_images[item['class']].append(item)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item['path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, item['label']


class FewShotSampler:
    """
    Sampler for few-shot learning episodes
    """
    def __init__(self, dataset, n_way, k_shot, n_query, episodes):
        """
        Args:
            dataset: FewShotDataset instance
            n_way: Number of classes per episode
            k_shot: Number of support examples per class
            n_query: Number of query examples per class
            episodes: Number of episodes to generate
        """
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.episodes = episodes
        
        # Available classes
        self.classes = list(dataset.class_to_images.keys())
    
    def __iter__(self):
        for _ in range(self.episodes):
            # Sample n_way classes
            sampled_classes = random.sample(self.classes, self.n_way)
            
            support_images = []
            support_labels = []
            query_images = []
            query_labels = []
            
            for idx, class_name in enumerate(sampled_classes):
                # Get all images for this class
                class_images = self.dataset.class_to_images[class_name]
                
                # Sample k_shot + n_query images
                sampled_items = random.sample(class_images, self.k_shot + self.n_query)
                
                # Split into support and query
                support_items = sampled_items[:self.k_shot]
                query_items = sampled_items[self.k_shot:]
                
                # Load support images
                for item in support_items:
                    image = Image.open(item['path']).convert('RGB')
                    image = self.dataset.transform(image)
                    support_images.append(image)
                    support_labels.append(idx)  # Use episode label (0 to n_way-1)
                
                # Load query images
                for item in query_items:
                    image = Image.open(item['path']).convert('RGB')
                    image = self.dataset.transform(image)
                    query_images.append(image)
                    query_labels.append(idx)
            
            # Stack into tensors
            support_images = torch.stack(support_images)
            support_labels = torch.tensor(support_labels)
            query_images = torch.stack(query_images)
            query_labels = torch.tensor(query_labels)
            
            yield (support_images, support_labels, query_images, query_labels, sampled_classes)
    
    def __len__(self):
        return self.episodes


def get_dataloader(dataset_name, split, n_way, k_shot, n_query, episodes, 
                   image_size=84, augment=False):
    """
    Create a dataloader for few-shot learning
    
    Args:
        dataset_name: Name of dataset ('NWPU-RESISC45', 'WHU-RS19', 'UCM', 'AID')
        split: 'train', 'val', or 'test'
        n_way: Number of classes per episode
        k_shot: Number of support examples per class
        n_query: Number of query examples per class
        episodes: Number of episodes
        image_size: Image size
        augment: Whether to use data augmentation
        
    Returns:
        DataLoader for few-shot learning
    """
    # Dataset paths
    dataset_paths = {
        'NWPU-RESISC45': 'data/NWPU-RESISC45',
        'WHU-RS19': 'data/WHU-RS19',
        'UCM': 'data/UCM',
        'AID': 'data/AID'
    }
    
    # Dataset splits (simplified - you should customize based on your needs)
    dataset_splits = {
        'NWPU-RESISC45': {
            'train': ['airplane', 'airport', 'baseball_diamond', 'basketball_court', 'beach',
                     'bridge', 'chaparral', 'church', 'circular_farmland', 'cloud'],
            'val': ['commercial_area', 'dense_residential', 'desert', 'forest', 'freeway'],
            'test': ['golf_course', 'ground_track_field', 'harbor', 'industrial_area', 'intersection',
                    'island', 'lake', 'meadow', 'medium_residential', 'mobile_home_park']
        },
        'WHU-RS19': {
            'train': ['airport', 'beach', 'bridge', 'commercial', 'desert', 
                     'farmland', 'footballfield', 'forest', 'industrial'],
            'val': ['meadow', 'mountain', 'park', 'parking', 'pond'],
            'test': ['port', 'railwaystation', 'residential', 'river', 'viaduct']
        },
        'UCM': {
            'train': ['agricultural', 'airplane', 'baseballdiamond', 'beach', 'buildings',
                     'chaparral', 'denseresidential', 'forest', 'freeway'],
            'val': ['golfcourse', 'harbor', 'intersection', 'mediumresidential'],
            'test': ['mobilehomepark', 'overpass', 'parkinglot', 'river', 
                    'runway', 'sparseresidential', 'storagetanks', 'tenniscourt']
        },
        'AID': {
            'train': ['Airport', 'BareLand', 'BaseballField', 'Beach', 'Bridge',
                     'Center', 'Church', 'Commercial', 'DenseResidential', 'Desert'],
            'val': ['Farmland', 'Forest', 'Industrial', 'Meadow', 'MediumResidential'],
            'test': ['Mountain', 'Park', 'Parking', 'Playground', 'Pond',
                    'Port', 'RailwayStation', 'Resort', 'River', 'School',
                    'SparseResidential', 'Square', 'Stadium', 'StorageTanks', 'Viaduct']
        }
    }
    
    # Get dataset path and classes
    if dataset_name not in dataset_paths:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    root_dir = dataset_paths[dataset_name]
    classes = dataset_splits.get(dataset_name, {}).get(split, [])
    
    if not classes:
        raise ValueError(f"No classes defined for {dataset_name} - {split}")
    
    # Create dataset
    dataset = FewShotDataset(root_dir, classes, image_size, augment)
    
    # Create sampler
    sampler = FewShotSampler(dataset, n_way, k_shot, n_query, episodes)
    
    return sampler


# Simple test
if __name__ == "__main__":
    print("Testing dataset loader...")
    
    # Test with a simple configuration
    try:
        loader = get_dataloader(
            dataset_name='NWPU-RESISC45',
            split='train',
            n_way=5,
            k_shot=1,
            n_query=5,
            episodes=2,
            image_size=84,
            augment=False
        )
        
        print("✓ Dataset loader created successfully")
        print(f"  Episodes: {len(loader)}")
        
        # Try to get one episode
        for episode_data in loader:
            support_images, support_labels, query_images, query_labels, classes = episode_data
            print(f"  Support: {support_images.shape}, Labels: {support_labels.shape}")
            print(f"  Query: {query_images.shape}, Labels: {query_labels.shape}")
            print(f"  Classes: {classes}")
            break
            
    except Exception as e:
        print(f"✗ Error: {e}")
        print("  Make sure dataset is downloaded and extracted properly")