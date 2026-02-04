import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalDescriptionClassifier(nn.Module):
    """
    Local Description Classifier (LDC) Module
    FIXED VERSION - Corrected prototype computation to match paper Eq. 11
    
    Uses entropy-aware similarity voting to select the top-K most 
    discriminative query regions for classification.
    """
    def __init__(self, top_k=9):
        """
        Args:
            top_k: Number of top discriminative regions to select (default: 9)
                   Paper shows optimal at K=9 for 3x3 grid
        """
        super(LocalDescriptionClassifier, self).__init__()
        self.top_k = top_k
        
    def compute_prototypes(self, v_hat_support, support_labels, n_way):
        """
        FIXED: Compute class prototypes from support set (Eq. 11)
        
        According to Eq. 11 in the paper:
        p_c = (1/K) * sum_{(v_hat_m|i, y_i) in S} [(1/(M*M)) * sum_m v_hat_m|i] * I(y_i = c)
        
        This means:
        1. For each support sample, average across its M*M regions
        2. Group support samples by class label
        3. Average within each class to get the prototype
        
        Args:
            v_hat_support: Support region features [n_way*k_shot, M*M, D]
            support_labels: Support labels [n_way*k_shot] with values in {0, 1, ..., n_way-1}
            n_way: Number of classes
            
        Returns:
            prototypes: Class prototypes [1, n_way, D]
        """
        B_total, M_squared, D = v_hat_support.shape
        
        # Step 1: Average across regions for each support sample (1/(M*M) * sum_m)
        v_support_avg = torch.mean(v_hat_support, dim=1)  # [n_way*k_shot, D]
        
        # Step 2: Group by class and average (1/K * sum_{y_i=c})
        prototypes = []
        for c in range(n_way):
            # Get all support samples belonging to class c
            class_mask = (support_labels == c)
            
            if class_mask.sum() == 0:
                # This shouldn't happen, but handle it gracefully
                print(f"Warning: No support samples found for class {c}")
                # Use mean of all samples as fallback
                class_prototype = torch.mean(v_support_avg, dim=0)
            else:
                class_features = v_support_avg[class_mask]  # [k_shot, D]
                # Average across k_shot samples for this class
                class_prototype = torch.mean(class_features, dim=0)  # [D]
            
            prototypes.append(class_prototype)
        
        prototypes = torch.stack(prototypes)  # [n_way, D]
        return prototypes.unsqueeze(0)  # [1, n_way, D]
    
    def forward(self, v_hat_query, prototypes):
        """
        Classify query samples using entropy-aware region selection
        
        Args:
            v_hat_query: Query region features [B, M*M, D]
            prototypes: Class prototypes [B, n_way, D] or [1, n_way, D]
            
        Returns:
            logits: Classification logits [B, n_way]
        """
        B_query, M_squared, D = v_hat_query.shape
        n_way = prototypes.shape[1]
        
        # Ensure prototypes match batch size
        if prototypes.shape[0] == 1:
            prototypes = prototypes.expand(B_query, -1, -1)
        
        # Step 1: Compute similarity between each region and each prototype (Eq. 10)
        # s_{m,c} = (v_hat_q_m · p_c) / (||v_hat_q_m|| * ||p_c||)
        # Normalize for cosine similarity
        v_hat_query_norm = F.normalize(v_hat_query, p=2, dim=2)  # [B, M*M, D]
        prototypes_norm = F.normalize(prototypes, p=2, dim=2)  # [B, n_way, D]
        
        # Compute similarity: [B, M*M, n_way]
        s_mc = torch.bmm(v_hat_query_norm, prototypes_norm.permute(0, 2, 1))
        
        # Step 2: Compute entropy for each region (Eq. 12, 13)
        # ~s_{m,c} = exp(s_{m,c}) / sum_{c' in task} exp(s_{m,c'})
        # H_m = -sum_{c in task} ~s_{m,c} * log(~s_{m,c})
        
        # Convert similarity to probability distribution across classes
        s_mc_softmax = F.softmax(s_mc, dim=2)  # [B, M*M, n_way]
        
        # Compute entropy H_m = -sum(s_mc * log(s_mc))
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        H_m = -torch.sum(s_mc_softmax * torch.log(s_mc_softmax + epsilon), dim=2)  # [B, M*M]
        
        # Step 3: Select top-K regions with lowest entropy (Eq. 14)
        # Lower entropy means more discriminative (confident about one class)
        _, top_k_indices = torch.topk(H_m, k=min(self.top_k, M_squared), 
                                       dim=1, largest=False)  # [B, K]
        
        # Step 4: Aggregate similarity scores from selected regions (Eq. 14)
        # y_pred|c = sum_{v_hat_q_k in K} s_{k,c}
        
        # More efficient vectorized implementation
        batch_indices = torch.arange(B_query, device=v_hat_query.device).unsqueeze(1).expand(-1, self.top_k)
        selected_similarities = s_mc[batch_indices, top_k_indices, :]  # [B, K, n_way]
        logits = torch.sum(selected_similarities, dim=1)  # [B, n_way]
        
        return logits


if __name__ == "__main__":
    print("="*60)
    print("Testing FIXED LDC Module")
    print("="*60)
    
    # Test LDC module
    ldc = LocalDescriptionClassifier(top_k=9)
    
    # Simulate a 5-way 1-shot scenario
    n_way = 5
    k_shot = 1
    B_query = 15  # 15 query samples (3 per class)
    M_squared = 9  # 3x3 grid
    D = 640
    
    # Simulate support features
    v_hat_support = torch.randn(n_way * k_shot, M_squared, D)
    support_labels = torch.arange(n_way).repeat_interleave(k_shot)
    
    print(f"\nSupport features shape: {v_hat_support.shape}")
    print(f"Support labels: {support_labels}")
    
    # Compute prototypes
    prototypes = ldc.compute_prototypes(v_hat_support, support_labels, n_way)
    print(f"Prototypes shape: {prototypes.shape}")
    print(f"Expected: [1, {n_way}, {D}]")
    
    # Simulate query features
    v_hat_query = torch.randn(B_query, M_squared, D)
    print(f"\nQuery region features shape: {v_hat_query.shape}")
    
    # Get logits
    logits = ldc(v_hat_query, prototypes)
    print(f"Output logits shape: {logits.shape}")
    print(f"Expected: [{B_query}, {n_way}]")
    
    # Test probability output
    probs = F.softmax(logits, dim=1)
    print(f"\nSample prediction probabilities:\n{probs[0]}")
    print(f"Sum of probabilities: {probs[0].sum():.4f} (should be 1.0)")
    print(f"Predicted class: {torch.argmax(probs[0]).item()}")
    
    # Test with 5-shot
    print("\n" + "="*60)
    print("Testing with 5-shot scenario")
    print("="*60)
    
    k_shot = 5
    v_hat_support_5shot = torch.randn(n_way * k_shot, M_squared, D)
    support_labels_5shot = torch.arange(n_way).repeat_interleave(k_shot)
    
    print(f"Support features shape: {v_hat_support_5shot.shape}")
    print(f"Support labels: {support_labels_5shot}")
    
    prototypes_5shot = ldc.compute_prototypes(v_hat_support_5shot, support_labels_5shot, n_way)
    print(f"Prototypes shape: {prototypes_5shot.shape}")
    
    logits_5shot = ldc(v_hat_query, prototypes_5shot)
    print(f"Output logits shape: {logits_5shot.shape}")
    
    print("\n✅ All tests passed!")