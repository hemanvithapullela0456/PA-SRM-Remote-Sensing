import torch
import torch.nn as nn
import torch.nn.functional as F


class ParameterFreeRegionAttention(nn.Module):
    """
    Parameter-free Region Attention (PRA) Module
    
    This module partitions feature maps into M×M grid sub-regions and computes
    attention weights based on semantic similarity and spatial consistency.
    """
    def __init__(self, M=3):
        """
        Args:
            M: Number of grid divisions (default: 3 for 3x3 grid)
        """
        super(ParameterFreeRegionAttention, self).__init__()
        self.M = M
        
    def forward(self, x):
        """
        Args:
            F: Feature map [B, D, H, W] where
               B = batch size
               D = 640 (channels)
               H, W = 5, 5 (spatial dimensions)
        
        Returns:
            v_hat: Aggregated region features [B, M*M, D]
        """
        B, D, H, W = x.shape
        
        # Step 1: Region Representative Points Localization (Eq. 4)
        # Aggregate all channels to get activation map A
        A = torch.sum(x, dim=1)  # [B, H, W]
        
        # Step 2: Divide into M×M grid sub-regions and find peak points
        grid_h = H // self.M
        grid_w = W // self.M
        
        representative_points = []  # List of (batch_idx, x, y) tuples
        semantic_vectors = []  # List of semantic vectors v_m
        
        for i in range(self.M):
            for j in range(self.M):
                # Extract sub-region
                h_start = i * grid_h
                h_end = (i + 1) * grid_h if i < self.M - 1 else H
                w_start = j * grid_w
                w_end = (j + 1) * grid_w if j < self.M - 1 else W
                
                sub_region = A[:, h_start:h_end, w_start:w_end]  # [B, h', w']
                
                # Find peak point in each batch
                for b in range(B):
                    sub_b = sub_region[b]
                    flat_idx = torch.argmax(sub_b)
                    local_y = flat_idx // sub_b.shape[1]
                    local_x = flat_idx % sub_b.shape[1]
                    
                    # Convert to global coordinates
                    global_y = h_start + local_y
                    global_x = w_start + local_x
                    
                    representative_points.append((b, global_y, global_x))
                    
                    # Extract semantic vector v_m (Eq. 5)
                    v_m = x[b, :, global_y, global_x]  # [D]
                    semantic_vectors.append(v_m)
        
        # Step 3: Compute Attention Coefficients
        # Reshape for batch processing
        v_m_tensor = torch.stack(semantic_vectors).view(B, self.M * self.M, D)  # [B, M*M, D]
        
        # Reshape F for similarity computation
        F_reshaped = x.view(B, D, H * W).permute(0, 2, 1)  # [B, H*W, D]
        
        # Compute semantic similarity (Eq. 6)
        # T_ml = (v_m · u_l) / (||v_m|| * ||u_l||)
        v_m_norm = F.normalize(v_m_tensor, p=2, dim=2)  # [B, M*M, D]
        F_norm = F.normalize(F_reshaped, p=2, dim=2)  # [B, H*W, D]
        
        T_ml = torch.bmm(v_m_norm, F_norm.permute(0, 2, 1))  # [B, M*M, H*W]
        
        # Compute spatial consistency weights (Eq. 7)
        # Create coordinate grids
        y_coords = torch.arange(H, device=x.device).view(1, H, 1).expand(B, H, W)
        x_coords = torch.arange(W, device=x.device).view(1, 1, W).expand(B, H, W)
        coords = torch.stack([y_coords, x_coords], dim=1).float()  # [B, 2, H, W]
        coords_flat = coords.view(B, 2, H * W).permute(0, 2, 1)  # [B, H*W, 2]
        
        # Get representative point coordinates
        rep_coords_list = []
        for i in range(self.M * self.M):
            idx = i * B
            batch_coords = []
            for b in range(B):
                _, gy, gx = representative_points[idx + b]
                batch_coords.append([float(gy), float(gx)])
            rep_coords_list.append(torch.tensor(batch_coords, device=x.device))
        
        rep_coords = torch.stack(rep_coords_list, dim=1)  # [B, M*M, 2]
        
        # Compute Euclidean distance and spatial weights
        # Expand dimensions for broadcasting
        rep_coords_exp = rep_coords.unsqueeze(2)  # [B, M*M, 1, 2]
        coords_flat_exp = coords_flat.unsqueeze(1)  # [B, 1, H*W, 2]
        
        euclidean_dist = torch.norm(rep_coords_exp - coords_flat_exp, p=2, dim=3)  # [B, M*M, H*W]
        W_ml = 1.0 / (1.0 + euclidean_dist ** 2)  # [B, M*M, H*W]
        
        # Combine semantic similarity and spatial consistency (Eq. 8)
        R_ml = T_ml * W_ml  # [B, M*M, H*W]
        
        # Step 4: Attention-Guided Feature Aggregation (Eq. 9)
        # Compute softmax attention weights
        attention_weights = F.softmax(R_ml, dim=2)  # [B, M*M, H*W]
        
        # Aggregate features
        v_hat = torch.bmm(attention_weights, F_reshaped)  # [B, M*M, D]
        
        return v_hat


if __name__ == "__main__":
    # Test PRA module
    pra = ParameterFreeRegionAttention(M=3)
    
    # Simulate feature map from ResNet12 backbone
    B, D, H, W = 4, 640, 5, 5
    x = torch.randn(B, D, H, W)
    
    v_hat = pra(x)
    print(f"Input feature map shape: {x.shape}")
    print(f"Output region features shape: {v_hat.shape}")
    print(f"Expected: [{B}, {3*3}, {D}]")