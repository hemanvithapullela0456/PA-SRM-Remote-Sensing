import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ResNet12
from .pra_module import ParameterFreeRegionAttention
from .ldc_module import LocalDescriptionClassifier


class PASRM(nn.Module):
    """
    Parameter-free Attention with Selective Region Matching (PA-SRM)
    
    A few-shot learning framework for remote sensing scene classification
    that combines parameter-free region attention and local description
    classification.
    """
    def __init__(self, M=3, top_k=6):
        """
        Args:
            M: Grid division for PRA module (default: 3 for 3x3 grid)
            top_k: Number of discriminative regions to select in LDC (default: 6)
        """
        super(PASRM, self).__init__()
        
        # Backbone network
        self.backbone = ResNet12()
        
        # Parameter-free Region Attention module
        self.pra = ParameterFreeRegionAttention(M=M)
        
        # Local Description Classifier module
        self.ldc = LocalDescriptionClassifier(top_k=top_k)
        
        self.M = M
        self.top_k = top_k
        
    def extract_features(self, x):
        """
        Extract features using backbone and PRA
        
        Args:
            x: Input images [B, 3, 84, 84]
            
        Returns:
            v_hat: Region features [B, M*M, D]
        """
        # Pass through backbone
        F = self.backbone(x)  # [B, 640, 5, 5]
        
        # Apply parameter-free region attention
        v_hat = self.pra(F)  # [B, M*M, 640]
        
        return v_hat
    
    def forward(self, support_images, support_labels, query_images, n_way, k_shot):
        """
        Forward pass for few-shot learning
        
        Args:
            support_images: Support set images [n_way*k_shot, 3, 84, 84]
            support_labels: Support set labels [n_way*k_shot]
            query_images: Query set images [n_query, 3, 84, 84]
            n_way: Number of classes in the episode
            k_shot: Number of examples per class
            
        Returns:
            logits: Classification logits [n_query, n_way]
        """
        # Extract features from support and query sets
        v_hat_support = self.extract_features(support_images)  # [n_way*k_shot, M*M, D]
        v_hat_query = self.extract_features(query_images)      # [n_query, M*M, D]
        
        # Compute class prototypes from support set
        prototypes = self.ldc.compute_prototypes(
            v_hat_support, support_labels, n_way
        )  # [1, n_way, D]
        
        # Classify query samples using LDC
        logits = self.ldc(v_hat_query, prototypes)  # [n_query, n_way]
        
        return logits
    
    def predict(self, support_images, support_labels, query_images, n_way, k_shot):
        """
        Make predictions for query images
        
        Args:
            support_images: Support set images [n_way*k_shot, 3, 84, 84]
            support_labels: Support set labels [n_way*k_shot]
            query_images: Query set images [n_query, 3, 84, 84]
            n_way: Number of classes
            k_shot: Number of support examples per class
            
        Returns:
            predictions: Predicted class indices [n_query]
            probabilities: Class probabilities [n_query, n_way]
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(support_images, support_labels, query_images, n_way, k_shot)
            probabilities = F.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            
        return predictions, probabilities


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the complete PA-SRM model
    model = PASRM(M=3, top_k=6)
    
    # Simulate a 5-way 1-shot task
    n_way = 5
    k_shot = 1
    n_query = 15
    
    support_images = torch.randn(n_way * k_shot, 3, 84, 84)
    support_labels = torch.arange(n_way).repeat_interleave(k_shot)
    query_images = torch.randn(n_query, 3, 84, 84)
    
    print("=== PA-SRM Model Test ===")
    print(f"Support images shape: {support_images.shape}")
    print(f"Support labels: {support_labels}")
    print(f"Query images shape: {query_images.shape}")
    
    # Forward pass
    logits = model(support_images, support_labels, query_images, n_way, k_shot)
    print(f"\nOutput logits shape: {logits.shape}")
    print(f"Expected: [{n_query}, {n_way}]")
    
    # Test prediction
    predictions, probabilities = model.predict(
        support_images, support_labels, query_images, n_way, k_shot
    )
    print(f"\nPredictions shape: {predictions.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Sample predictions: {predictions[:5]}")
    
    # Count parameters
    total_params = count_parameters(model)
    print(f"\nTotal trainable parameters: {total_params:,}")
    print(f"Paper reports: 14.53M parameters")
    print(f"Difference: {abs(total_params - 14_530_000):,}")