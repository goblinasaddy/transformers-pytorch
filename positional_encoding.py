import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Positional Encoding as described in 'Attention Is All You Need'.
    
    This module adds positional information to the input embeddings.
    The positional encoding uses sine and cosine functions of different frequencies:
    PE(pos, 2i) = sin(pos/10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos/10000^(2i/d_model))
    
    This allows the model to learn the relative positions of tokens in the sequence.
    """
    
    def __init__(self, d_model, max_seq_length=5000, dropout=0.1):
        """
        Initialize Positional Encoding module.
        
        Args:
            d_model: Model dimension (embedding dimension)
            max_seq_length: Maximum sequence length
            dropout: Dropout probability
        """
        super(PositionalEncoding, self).__init__()
        
        self.dropout = nn.Dropout(p=dropout)
        
        # Create a matrix of shape (max_seq_length, d_model) to store positional encodings
        pe = torch.zeros(max_seq_length, d_model)
        
        # Create a vector of shape (max_seq_length, 1) containing positions
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        
        # Create a vector for division term: 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Apply sine to even indices and cosine to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)  # Even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd indices
        
        # Add batch dimension and transpose to match input shape (1, max_seq_length, d_model)
        pe = pe.unsqueeze(0)
        
        # Register pe as a buffer (not a parameter but should be saved and loaded with the model)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Forward pass for Positional Encoding.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output tensor with positional encoding added
        """
        # Add positional encoding to input embeddings
        # pe[:, :x.size(1), :] ensures we only use positional encodings up to the sequence length
        x = x + self.pe[:, :x.size(1), :]
        
        return self.dropout(x)