#!/usr/bin/env python3
"""
Dataset Verification Script
Run this to verify your NWPU-RESISC45 dataset is correctly organized
"""

import os
from pathlib import Path

# Expected splits from Figure 4 in the paper
EXPECTED_SPLITS = {
    'train': [
        'river', 'parking_lot', 'ground_track_field', 'medium_residential',
        'dense_residential', 'basketball_court', 'circular_farmland',
        'intersection', 'airport', 'forest', 'thermal_power_station',
        'storage_tank', 'terrace', 'railway_station', 'tennis_court',
        'snowberg', 'industrial_area', 'runway', 'overpass', 'commercial_area'
    ],
    'val': [
        'church', 'mobile_home_park', 'stadium', 'roundabout', 'chaparral',
        'airplane', 'cloud', 'ship', 'golf_course', 'meadow'
    ],
    'test': [
        'harbor', 'freeway', 'lake', 'wetland', 'baseball_diamond',
        'island', 'railway', 'mountain', 'sparse_residential', 'palace',
        'bridge', 'desert', 'sea_ice', 'beach', 'rectangular_farmland'
    ]
}

def check_dataset(dataset_path):
    """Check if dataset exists and has correct structure"""
    
    print("="*70)
    print("NWPU-RESISC45 Dataset Verification")
    print("="*70)
    
    # Check if path exists
    if not os.path.exists(dataset_path):
        print(f"\n❌ ERROR: Dataset path does not exist: {dataset_path}")
        print("\nPlease set the correct path to your NWPU-RESISC45 dataset.")
        return False
    
    print(f"\n✅ Dataset path exists: {dataset_path}")
    
    # Get all subdirectories
    subdirs = [d for d in os.listdir(dataset_path) 
               if os.path.isdir(os.path.join(dataset_path, d))]
    
    print(f"\n📁 Found {len(subdirs)} class folders in dataset")
    
    # Check each split
    all_correct = True
    
    for split_name, expected_classes in EXPECTED_SPLITS.items():
        print(f"\n{'='*70}")
        print(f"{split_name.upper()} SET ({len(expected_classes)} classes expected)")
        print(f"{'='*70}")
        
        found_classes = []
        missing_classes = []
        
        for class_name in expected_classes:
            # Try different naming conventions
            possible_names = [
                class_name,
                class_name.replace('_', ''),  # without underscores
                class_name.replace('_', ' '),  # with spaces
                class_name.title(),  # Title Case
                class_name.upper(),  # UPPERCASE
                class_name.lower(),  # lowercase
            ]
            
            found = False
            actual_name = None
            for name in possible_names:
                class_path = os.path.join(dataset_path, name)
                if os.path.exists(class_path):
                    found = True
                    actual_name = name
                    
                    # Count images
                    images = [f for f in os.listdir(class_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    found_classes.append((class_name, actual_name, len(images)))
                    break
            
            if not found:
                missing_classes.append(class_name)
        
        # Print results
        if found_classes:
            print(f"\n✅ Found {len(found_classes)}/{len(expected_classes)} classes:")
            for expected, actual, count in found_classes:
                if expected != actual:
                    print(f"  • {expected:30s} → {actual:30s} ({count} images)")
                else:
                    print(f"  • {expected:30s} ({count} images)")
        
        if missing_classes:
            print(f"\n❌ Missing {len(missing_classes)} classes:")
            for class_name in missing_classes:
                print(f"  • {class_name}")
            all_correct = False
        
        if len(found_classes) == len(expected_classes):
            print(f"\n✅ {split_name.upper()} split is complete!")
        else:
            print(f"\n⚠️  {split_name.upper()} split is incomplete!")
            all_correct = False
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    total_expected = sum(len(classes) for classes in EXPECTED_SPLITS.values())
    total_found = len(subdirs)
    
    print(f"\nExpected classes: {total_expected} (20 train + 10 val + 15 test)")
    print(f"Found class folders: {total_found}")
    
    if all_correct:
        print("\n✅ Dataset is correctly organized!")
        print("You can proceed with training.")
    else:
        print("\n⚠️  Dataset has some issues!")
        print("Please fix the missing/misnamed classes before training.")
        print("\nTips:")
        print("1. Check if folder names match exactly (including underscores)")
        print("2. NWPU-RESISC45 uses lowercase with underscores (e.g., 'parking_lot')")
        print("3. You may need to rename some folders to match the expected names")
    
    return all_correct


def suggest_rename_commands(dataset_path):
    """Suggest rename commands for common naming issues"""
    print(f"\n{'='*70}")
    print("SUGGESTED FIXES")
    print(f"{'='*70}")
    
    subdirs = [d for d in os.listdir(dataset_path) 
               if os.path.isdir(os.path.join(dataset_path, d))]
    
    all_expected = []
    for classes in EXPECTED_SPLITS.values():
        all_expected.extend(classes)
    
    rename_suggestions = []
    
    for subdir in subdirs:
        # Check if it matches any expected name
        if subdir in all_expected:
            continue
        
        # Try to find the expected equivalent
        subdir_normalized = subdir.lower().replace(' ', '_').replace('-', '_')
        
        for expected in all_expected:
            expected_normalized = expected.lower().replace(' ', '_').replace('-', '_')
            
            if subdir_normalized == expected_normalized and subdir != expected:
                rename_suggestions.append((subdir, expected))
                break
    
    if rename_suggestions:
        print("\nThese folders should be renamed:")
        print("\nLinux/Mac commands:")
        for old, new in rename_suggestions:
            print(f'  mv "{dataset_path}/{old}" "{dataset_path}/{new}"')
        
        print("\nWindows commands:")
        for old, new in rename_suggestions:
            print(f'  ren "{dataset_path}\\{old}" "{new}"')
        
        print("\nOr use Python:")
        print("```python")
        print("import os")
        for old, new in rename_suggestions:
            old_path = os.path.join(dataset_path, old)
            new_path = os.path.join(dataset_path, new)
            print(f'os.rename(r"{old_path}", r"{new_path}")')
        print("```")
    else:
        print("\nNo obvious rename suggestions found.")


if __name__ == "__main__":
    # Modify this path to your dataset location
    dataset_path = "data/NWPU-RESISC45"
    
    # Alternative: read from command line
    import sys
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    
    print(f"\nChecking dataset at: {dataset_path}")
    print("(If this is wrong, pass the correct path as argument)")
    print()
    
    is_correct = check_dataset(dataset_path)
    
    if not is_correct:
        suggest_rename_commands(dataset_path)
    
    print("\n" + "="*70)