#!/usr/bin/env python3
"""
Test script for trained PA-SRM model
"""

import os
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np

from models.pa_srm import PASRM
from config import Config
from utils.dataset import get_dataloader
from utils.metrics import accuracy, AverageMeter


def test(model, test_loader, device):
    """Test the model"""
    model.eval()
    
    accs = AverageMeter()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        
        for support_images, support_labels, query_images, query_labels, classes in pbar:
            # Move to device
            support_images = support_images.to(device)
            support_labels = support_labels.to(device)
            query_images = query_images.to(device)
            query_labels = query_labels.to(device)
            
            # Forward pass
            logits = model(
                support_images,
                support_labels,
                query_images,
                Config.N_WAY,
                Config.K_SHOT_TEST
            )
            
            # Compute accuracy
            acc = accuracy(logits, query_labels)
            accs.update(acc, query_images.size(0))
            
            # Store predictions
            _, preds = logits.max(1)
            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(query_labels.cpu().numpy())
            
            pbar.set_postfix({'acc': f'{accs.avg:.2f}%'})
    
    # Compute statistics
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    return accs.avg, all_predictions, all_labels


def main():
    print("\n" + "="*70)
    print("PA-SRM Model Testing")
    print("="*70 + "\n")
    
    # Setup device
    if Config.USE_CUDA and torch.cuda.is_available():
        device = torch.device(f'cuda:{Config.GPU_IDS[0]}')
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Create model
    print("\nCreating PA-SRM model...")
    model = PASRM(M=Config.M, top_k=Config.TOP_K)
    model = model.to(device)
    
    # Load checkpoint
    checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, 'best_model.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"\n❌ Checkpoint not found: {checkpoint_path}")
        print("Looking for other checkpoints...")
        
        # Find latest checkpoint
        checkpoints = [f for f in os.listdir(Config.CHECKPOINT_DIR) 
                      if f.endswith('.pth')]
        
        if checkpoints:
            # Get the latest one
            latest = sorted(checkpoints)[-1]
            checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, latest)
            print(f"Found: {latest}")
        else:
            print("No checkpoints found! Please train the model first.")
            return
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded! (Best accuracy during training: {checkpoint['best_acc']:.2f}%)")
    
    # Create test dataloader
    print("\nLoading test dataset...")
    test_loader = get_dataloader(
        dataset_name='NWPU-RESISC45',  # Change if you used different dataset
        split='test',
        n_way=Config.N_WAY,
        k_shot=Config.K_SHOT_TEST,
        n_query=Config.N_QUERY_TEST,
        episodes=Config.TEST_EPISODES,  # 2000 episodes as per paper
        image_size=Config.IMAGE_SIZE,
        augment=False
    )
    print("✓ Dataset loaded!")
    
    # Test
    print(f"\nTesting on {Config.TEST_EPISODES} episodes...")
    print(f"Configuration: {Config.N_WAY}-way {Config.K_SHOT_TEST}-shot")
    print("-" * 70)
    
    test_acc, predictions, labels = test(model, test_loader, device)
    
    # Print results
    print("\n" + "="*70)
    print("TEST RESULTS")
    print("="*70)
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"Number of test episodes: {Config.TEST_EPISODES}")
    print(f"Configuration: {Config.N_WAY}-way {Config.K_SHOT_TEST}-shot")
    
    # Compare with paper
    print("\n" + "="*70)
    print("COMPARISON WITH PAPER")
    print("="*70)
    print("Paper results (NWPU-RESISC45, 5-way 1-shot): 72.65% ± 0.43%")
    print(f"Your result: {test_acc:.2f}%")
    
    if test_acc >= 70:
        print("✅ Excellent! Very close to paper results!")
    elif test_acc >= 65:
        print("✅ Good! Slightly below paper but reasonable")
    elif test_acc >= 60:
        print("⚠️  Below expected. May need more training or tuning")
    else:
        print("❌ Significantly below expected. Check dataset splits")
    
    print("="*70 + "\n")
    
    # Save results
    results_path = os.path.join(Config.OUTPUT_DIR, 'test_results.txt')
    with open(results_path, 'w') as f:
        f.write(f"Test Accuracy: {test_acc:.2f}%\n")
        f.write(f"Episodes: {Config.TEST_EPISODES}\n")
        f.write(f"Configuration: {Config.N_WAY}-way {Config.K_SHOT_TEST}-shot\n")
    
    print(f"Results saved to: {results_path}")


if __name__ == '__main__':
    main()