import torch
import torch.nn as nn


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed Forward Network as described in 'Attention Is All You Need'.
    
    This is a simple feed-forward network applied to each position separately and identically.
    It consists of two linear transformations with a ReLU activation in between:
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    
    This network allows the model to consider interactions between different dimensions of the embeddings.
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        Initialize Position-wise Feed Forward Network.
        
        Args:
            d_model: Model dimension (input and output dimension)
            d_ff: Hidden dimension of the feed-forward network
            dropout: Dropout probability
        """
        super(PositionwiseFeedForward, self).__init__()
        
        # First linear transformation followed by ReLU activation
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        
        # Second linear transformation
        self.linear2 = nn.Linear(d_ff, d_model)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Forward pass for Position-wise Feed Forward Network.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        # Apply first linear transformation and ReLU activation
        x = self.relu(self.linear1(x))
        
        # Apply dropout
        x = self.dropout(x)
        
        # Apply second linear transformation
        x = self.linear2(x)
        
        return x