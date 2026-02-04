#!/usr/bin/env python3
"""
Quick test script to verify PA-SRM setup before training
Run this to check if everything is working correctly
"""

import torch
import sys
import os

print("\n" + "="*70)
print("PA-SRM Setup Verification")
print("="*70 + "\n")

# Test 1: Python and PyTorch
print("1. Checking PyTorch installation...")
try:
    print(f"   ✓ PyTorch version: {torch.__version__}")
    print(f"   ✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   ✓ CUDA version: {torch.version.cuda}")
        print(f"   ✓ Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   ✓ GPU {i}: {torch.cuda.get_device_name(i)}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test 2: Import model modules
print("\n2. Checking model imports...")
try:
    from models.backbone import ResNet12
    print("   ✓ backbone.py imported")
    
    from models.pra_module import ParameterFreeRegionAttention
    print("   ✓ pra_module.py imported")
    
    from models.ldc_module import LocalDescriptionClassifier
    print("   ✓ ldc_module.py imported")
    
    from models.pa_srm import PASRM
    print("   ✓ pa_srm.py imported")
except Exception as e:
    print(f"   ✗ Error: {e}")
    print("   Make sure you're running from the project root directory!")
    sys.exit(1)

# Test 3: Test model components
print("\n3. Testing model components...")
try:
    # Test backbone
    backbone = ResNet12()
    x = torch.randn(2, 3, 84, 84)
    features = backbone(x)
    assert features.shape == (2, 640, 5, 5), f"Backbone output shape mismatch: {features.shape}"
    print(f"   ✓ ResNet12 backbone works - output shape: {features.shape}")
    
    # Test PRA
    pra = ParameterFreeRegionAttention(M=3)
    v_hat = pra(features)
    assert v_hat.shape == (2, 9, 640), f"PRA output shape mismatch: {v_hat.shape}"
    print(f"   ✓ PRA module works - output shape: {v_hat.shape}")
    
    # Test LDC
    ldc = LocalDescriptionClassifier(top_k=6)
    prototypes = torch.randn(1, 5, 640)
    logits = ldc(v_hat, prototypes)
    assert logits.shape == (2, 5), f"LDC output shape mismatch: {logits.shape}"
    print(f"   ✓ LDC module works - output shape: {logits.shape}")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test complete PA-SRM model
print("\n4. Testing complete PA-SRM model...")
try:
    model = PASRM(M=3, top_k=6)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   ✓ Model created - {total_params:,} parameters")
    
    # Test forward pass
    n_way = 5
    k_shot = 1
    n_query = 10
    
    support_images = torch.randn(n_way * k_shot, 3, 84, 84)
    support_labels = torch.arange(n_way).repeat_interleave(k_shot)
    query_images = torch.randn(n_query, 3, 84, 84)
    
    logits = model(support_images, support_labels, query_images, n_way, k_shot)
    assert logits.shape == (n_query, n_way), f"Model output shape mismatch: {logits.shape}"
    print(f"   ✓ Forward pass works - output shape: {logits.shape}")
    
    # Test on GPU if available
    if torch.cuda.is_available():
        model = model.cuda()
        support_images = support_images.cuda()
        support_labels = support_labels.cuda()
        query_images = query_images.cuda()
        
        logits = model(support_images, support_labels, query_images, n_way, k_shot)
        print(f"   ✓ GPU forward pass works!")
        
        # Check memory usage
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"   ✓ GPU memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Check config
print("\n5. Checking configuration...")
try:
    from config import Config
    print(f"   ✓ Config loaded")
    print(f"   ✓ Image size: {Config.IMAGE_SIZE}")
    print(f"   ✓ N-way: {Config.N_WAY}, K-shot: {Config.K_SHOT_TRAIN}")
    print(f"   ✓ Learning rate: {Config.LEARNING_RATE}")
    print(f"   ✓ Epochs: {Config.NUM_EPOCHS}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test 6: Check utilities
print("\n6. Checking utilities...")
try:
    from utils.metrics import accuracy, AverageMeter
    print("   ✓ metrics.py imported")
    
    # Test accuracy function
    output = torch.randn(10, 5)
    target = torch.randint(0, 5, (10,))
    acc = accuracy(output, target)
    print(f"   ✓ Accuracy function works - test accuracy: {acc:.2f}%")
    
    # Test AverageMeter
    meter = AverageMeter()
    meter.update(0.5, 10)
    meter.update(0.7, 5)
    print(f"   ✓ AverageMeter works - avg: {meter.avg:.3f}")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Check dataset utilities
print("\n7. Checking dataset utilities...")
try:
    from utils.dataset import FewShotDataset
    print("   ✓ dataset.py imported")
    print("   Note: Dataset loading will be tested when you run training")
except Exception as e:
    print(f"   ✗ Warning: {e}")
    print("   Dataset utilities may need to be adjusted based on your data")

# Test 8: Directory structure
print("\n8. Checking directory structure...")
required_dirs = ['data', 'models', 'utils', 'checkpoints', 'logs', 'outputs']
for dir_name in required_dirs:
    if os.path.exists(dir_name):
        print(f"   ✓ {dir_name}/ exists")
    else:
        os.makedirs(dir_name, exist_ok=True)
        print(f"   ✓ {dir_name}/ created")

# Final summary
print("\n" + "="*70)
print("✓ All checks passed! Your setup is ready!")
print("="*70)

print("\n📋 Next Steps:")
print("   1. Download dataset to data/ folder (e.g., data/WHU-RS19/)")
print("   2. Run a quick model test: python models/pa_srm.py")
print("   3. Check GPU status: python gpu_check.py")
print("   4. Start training: python train.py")
print()
print("💡 Tips:")
print("   - Start with WHU-RS19 (smallest dataset) for testing")
print("   - Monitor GPU usage: python gpu_check.py --monitor")
print("   - View training progress: tensorboard --logdir=logs")
print("\n" + "="*70 + "\n")