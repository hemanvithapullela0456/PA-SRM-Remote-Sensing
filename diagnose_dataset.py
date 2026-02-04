#!/usr/bin/env python3
"""
Diagnose dataset issues and check splits
"""

import os
from pathlib import Path

def check_dataset(dataset_name, data_root='data'):
    """Check if dataset is properly set up"""
    
    print(f"\n{'='*70}")
    print(f"Checking {dataset_name} Dataset")
    print(f"{'='*70}\n")
    
    dataset_path = os.path.join(data_root, dataset_name)
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path not found: {dataset_path}")
        return None
    
    print(f"✓ Dataset path exists: {dataset_path}\n")
    
    # Get all folders (classes)
    try:
        all_folders = sorted([d for d in os.listdir(dataset_path) 
                            if os.path.isdir(os.path.join(dataset_path, d))])
    except Exception as e:
        print(f"❌ Error reading directory: {e}")
        return None
    
    print(f"Found {len(all_folders)} class folders:\n")
    
    # Count images in each class
    class_counts = {}
    total_images = 0
    
    for folder in all_folders:
        folder_path = os.path.join(dataset_path, folder)
        images = [f for f in os.listdir(folder_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        class_counts[folder] = len(images)
        total_images += len(images)
        print(f"  {folder}: {len(images)} images")
    
    print(f"\n📊 Summary:")
    print(f"  Total classes: {len(all_folders)}")
    print(f"  Total images: {total_images}")
    print(f"  Avg images per class: {total_images / len(all_folders):.1f}")
    
    return all_folders


def check_splits(dataset_name, actual_folders):
    """Check if config splits match actual folders"""
    
    from config import Config
    
    print(f"\n{'='*70}")
    print(f"Checking Dataset Splits Configuration")
    print(f"{'='*70}\n")
    
    # Get splits from config
    if dataset_name == 'NWPU-RESISC45':
        splits = Config.NWPU_SPLIT
    elif dataset_name == 'WHU-RS19':
        splits = Config.WHU_SPLIT
    else:
        print(f"⚠️  No split configuration for {dataset_name}")
        return
    
    print(f"Configured splits for {dataset_name}:")
    print(f"  Train: {len(splits.get('train', []))} classes")
    print(f"  Val: {len(splits.get('val', []))} classes")
    print(f"  Test: {len(splits.get('test', []))} classes")
    print()
    
    # Check each split
    for split_name, split_classes in splits.items():
        print(f"\n{split_name.upper()} Split:")
        print("-" * 70)
        
        missing = []
        found = []
        
        for class_name in split_classes:
            # Try exact match
            if class_name in actual_folders:
                found.append(class_name)
                print(f"  ✓ {class_name}")
            else:
                # Try case-insensitive match
                matches = [f for f in actual_folders 
                          if f.lower() == class_name.lower()]
                if matches:
                    found.append(matches[0])
                    print(f"  ⚠️  {class_name} → found as: {matches[0]}")
                else:
                    missing.append(class_name)
                    print(f"  ❌ {class_name} NOT FOUND")
        
        print(f"\nSummary: {len(found)}/{len(split_classes)} classes found")
        
        if missing:
            print(f"\n❌ Missing classes ({len(missing)}):")
            for cls in missing:
                print(f"  - {cls}")
                # Try to find similar names
                similar = [f for f in actual_folders 
                          if cls.lower() in f.lower() or f.lower() in cls.lower()]
                if similar:
                    print(f"    Possible matches: {', '.join(similar[:3])}")


def generate_auto_splits(actual_folders, train_ratio=0.4, val_ratio=0.2):
    """Generate automatic splits based on actual folders"""
    
    print(f"\n{'='*70}")
    print(f"Auto-Generated Splits")
    print(f"{'='*70}\n")
    
    import random
    random.seed(42)
    
    folders = sorted(actual_folders)
    n_classes = len(folders)
    
    # Calculate split sizes
    n_train = int(n_classes * train_ratio)
    n_val = int(n_classes * val_ratio)
    n_test = n_classes - n_train - n_val
    
    # Shuffle and split
    random.shuffle(folders)
    
    train_classes = sorted(folders[:n_train])
    val_classes = sorted(folders[n_train:n_train+n_val])
    test_classes = sorted(folders[n_train+n_val:])
    
    print(f"Proposed split (train={train_ratio*100}%, val={val_ratio*100}%, test={(1-train_ratio-val_ratio)*100}%):")
    print(f"  Train: {len(train_classes)} classes")
    print(f"  Val: {len(val_classes)} classes")
    print(f"  Test: {len(test_classes)} classes")
    print()
    
    print("Train classes:")
    print(f"  {train_classes}")
    print()
    
    print("Val classes:")
    print(f"  {val_classes}")
    print()
    
    print("Test classes:")
    print(f"  {test_classes}")
    print()
    
    # Generate code to paste into config.py
    print("\n" + "="*70)
    print("CODE TO ADD TO config.py:")
    print("="*70)
    print(f"""
# Auto-generated splits (paste this into config.py)
DATASET_SPLIT = {{
    'train': {train_classes},
    'val': {val_classes},
    'test': {test_classes}
}}
""")


def main():
    print("\n" + "="*70)
    print("PA-SRM Dataset Diagnostic Tool")
    print("="*70)
    
    # Check which datasets exist
    datasets_to_check = [
        'NWPU-RESISC45',
        'WHU-RS19',
        'UCM',
        'AID'
    ]
    
    for dataset in datasets_to_check:
        actual_folders = check_dataset(dataset)
        
        if actual_folders:
            check_splits(dataset, actual_folders)
            
            print("\n" + "="*70)
            response = input(f"\nGenerate auto-splits for {dataset}? (y/n): ")
            if response.lower() == 'y':
                generate_auto_splits(actual_folders)
    
    print("\n" + "="*70)
    print("Diagnostic Complete!")
    print("="*70)
    print("\n💡 Next Steps:")
    print("1. Fix any missing classes in config.py")
    print("2. Or use the auto-generated splits")
    print("3. Re-run training with correct splits")
    print()


if __name__ == '__main__':
    main()