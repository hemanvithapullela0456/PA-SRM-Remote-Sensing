"""
Metrics and utility classes for training
"""

import torch


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target):
    """
    Computes the accuracy for multi-class classification
    
    Args:
        output: Model predictions (logits) [batch_size, num_classes]
        target: Ground truth labels [batch_size]
        
    Returns:
        accuracy: Accuracy percentage
    """
    with torch.no_grad():
        batch_size = target.size(0)
        _, pred = output.max(1)
        correct = pred.eq(target).sum().item()
        
        return 100.0 * correct / batch_size


def top_k_accuracy(output, target, k=5):
    """
    Computes the top-k accuracy
    
    Args:
        output: Model predictions (logits) [batch_size, num_classes]
        target: Ground truth labels [batch_size]
        k: Top-k value
        
    Returns:
        accuracy: Top-k accuracy percentage
    """
    with torch.no_grad():
        batch_size = target.size(0)
        _, pred = output.topk(k, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
        
        return 100.0 * correct_k.item() / batch_size