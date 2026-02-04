"""
Training script for PA-SRM model
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import random

from models.pa_srm import PASRM
from config import Config
from utils.dataset import get_dataloader
from utils.metrics import accuracy, AverageMeter


def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_epoch(model, train_loader, optimizer, criterion, epoch, device, writer=None):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    accs = AverageMeter()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for i, (support_images, support_labels, query_images, query_labels, _) in enumerate(pbar):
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
            Config.K_SHOT_TRAIN
        )
        
        # Compute loss
        loss = criterion(logits, query_labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Compute accuracy
        acc = accuracy(logits, query_labels)
        
        # Update meters
        losses.update(loss.item(), query_images.size(0))
        accs.update(acc, query_images.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'acc': f'{accs.avg:.2f}%'
        })
        
        # Log to tensorboard
        if writer is not None and i % Config.PRINT_FREQ == 0:
            global_step = epoch * len(train_loader) + i
            writer.add_scalar('Train/Loss', losses.avg, global_step)
            writer.add_scalar('Train/Accuracy', accs.avg, global_step)
    
    return losses.avg, accs.avg


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    
    losses = AverageMeter()
    accs = AverageMeter()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        
        for support_images, support_labels, query_images, query_labels, _ in pbar:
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
                Config.K_SHOT_TRAIN
            )
            
            # Compute loss and accuracy
            loss = criterion(logits, query_labels)
            acc = accuracy(logits, query_labels)
            
            # Update meters
            losses.update(loss.item(), query_images.size(0))
            accs.update(acc, query_images.size(0))
            
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'acc': f'{accs.avg:.2f}%'
            })
    
    return losses.avg, accs.avg


def main():
    # Set random seed
    set_seed(42)
    
    # Create directories
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(Config.LOG_DIR, exist_ok=True)
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    
    # Display configuration
    Config.display()
    
    # Setup device
    if Config.USE_CUDA and torch.cuda.is_available():
        device = torch.device(f'cuda:{Config.GPU_IDS[0]}')
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Create model
    print("\n" + "="*60)
    print("Creating PA-SRM model...")
    model = PASRM(M=Config.M, top_k=Config.TOP_K)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    print("="*60 + "\n")
    
    # Create optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        momentum=Config.MOMENTUM,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    if Config.LR_SCHEDULE == 'step':
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=Config.LR_DECAY_EPOCHS,
            gamma=Config.LR_DECAY_RATE
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=Config.NUM_EPOCHS
        )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Create data loaders
    print("Loading datasets...")
    train_loader = get_dataloader(
        dataset_name='NWPU-RESISC45',  # Change this for different datasets
        split='train',
        n_way=Config.N_WAY,
        k_shot=Config.K_SHOT_TRAIN,
        n_query=Config.N_QUERY_TRAIN,
        episodes=Config.EPISODES_PER_EPOCH,
        image_size=Config.IMAGE_SIZE,
        augment=True
    )
    
    val_loader = get_dataloader(
        dataset_name='NWPU-RESISC45',
        split='val',
        n_way=Config.N_WAY,
        k_shot=Config.K_SHOT_TRAIN,
        n_query=Config.N_QUERY_TRAIN,
        episodes=100,  # Fewer episodes for validation
        image_size=Config.IMAGE_SIZE,
        augment=False
    )
    print("Datasets loaded!\n")
    
    # Tensorboard writer
    writer = None
    if Config.USE_TENSORBOARD:
        writer = SummaryWriter(log_dir=Config.LOG_DIR)
    
    # Training loop
    best_acc = 0.0
    start_epoch = 0
    
    # Resume from checkpoint if needed
    if Config.RESUME and Config.RESUME_PATH:
        if os.path.isfile(Config.RESUME_PATH):
            print(f"Loading checkpoint from {Config.RESUME_PATH}")
            checkpoint = torch.load(Config.RESUME_PATH)
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint['best_acc']
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"Resumed from epoch {start_epoch}, best acc: {best_acc:.2f}%\n")
    
    print("="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    for epoch in range(start_epoch, Config.NUM_EPOCHS):
        print(f"\nEpoch [{epoch+1}/{Config.NUM_EPOCHS}]")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, epoch, device, writer
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log to tensorboard
        if writer is not None:
            writer.add_scalar('Val/Loss', val_loss, epoch)
            writer.add_scalar('Val/Accuracy', val_acc, epoch)
            writer.add_scalar('LearningRate', current_lr, epoch)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # Save checkpoint
        is_best = val_acc > best_acc
        best_acc = max(val_acc, best_acc)
        
        if (epoch + 1) % Config.SAVE_FREQ == 0 or is_best:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': Config
            }
            
            checkpoint_path = os.path.join(
                Config.CHECKPOINT_DIR,
                f'checkpoint_epoch_{epoch+1}.pth'
            )
            torch.save(checkpoint, checkpoint_path)
            print(f"  Checkpoint saved to {checkpoint_path}")
            
            if is_best:
                best_path = os.path.join(Config.CHECKPOINT_DIR, 'best_model.pth')
                torch.save(checkpoint, best_path)
                print(f"  Best model saved! Acc: {best_acc:.2f}%")
    
    print("\n" + "="*60)
    print("Training completed!")
    print(f"Best validation accuracy: {best_acc:.2f}%")
    print("="*60)
    
    if writer is not None:
        writer.close()


if __name__ == '__main__':
    main()