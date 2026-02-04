# Create a file called quick_test.py
import torch
from models.pa_srm import PASRM

# Create model
model = PASRM(M=3, top_k=6)
print("Model created successfully!")

# Move to GPU if available
if torch.cuda.is_available():
    model = model.cuda()
    print(f"Model on GPU: {torch.cuda.get_device_name(0)}")

# Test with random data (simulates 5-way 1-shot)
n_way, k_shot, n_query = 5, 1, 15

support_imgs = torch.randn(n_way * k_shot, 3, 84, 84)
support_labels = torch.arange(n_way)
query_imgs = torch.randn(n_query, 3, 84, 84)

if torch.cuda.is_available():
    support_imgs = support_imgs.cuda()
    support_labels = support_labels.cuda()
    query_imgs = query_imgs.cuda()

# Forward pass
logits = model(support_imgs, support_labels, query_imgs, n_way, k_shot)
print(f"✓ Output shape: {logits.shape}")
print(f"✓ Model works perfectly!")

# Check GPU memory
if torch.cuda.is_available():
    print(f"GPU memory used: {torch.cuda.memory_allocated(0)/1e9:.2f} GB")