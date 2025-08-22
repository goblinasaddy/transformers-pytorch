import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism as described in 'Attention Is All You Need'.
    
    This is the core attention mechanism that computes attention weights as softmax(QK^T/sqrt(d_k))V.
    The scaling factor (sqrt(d_k)) prevents the softmax function from having extremely small gradients
    when the input is large.
    """
    
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()
    
    def forward(self, query, key, value, mask=None):
        """
        Forward pass for the Scaled Dot-Product Attention.
        
        Args:
            query: Query tensor of shape (batch_size, num_heads, seq_len_q, d_k)
            key: Key tensor of shape (batch_size, num_heads, seq_len_k, d_k)
            value: Value tensor of shape (batch_size, num_heads, seq_len_v, d_v) where seq_len_k = seq_len_v
            mask: Optional mask tensor of shape (batch_size, 1, 1, seq_len_k) or (batch_size, 1, seq_len_q, seq_len_k)
                  Used for padding tokens in the input sequence or for causal attention in the decoder
        
        Returns:
            output: Weighted sum of values based on attention scores
            attention_weights: The attention weights applied to values
        """
        # Get dimensions
        d_k = query.size(-1)
        
        # Compute attention scores: (batch_size, num_heads, seq_len_q, seq_len_k)
        # Transpose key for matrix multiplication
        attention_scores = torch.matmul(query, key.transpose(-2, -1))
        
        # Scale attention scores by sqrt(d_k) to prevent softmax from being too peaked
        attention_scores = attention_scores / math.sqrt(d_k)
        
        # Apply mask if provided (useful for padding tokens or causal attention)
        if mask is not None:
            # Fill masked positions with a very small value before softmax
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax to get attention weights (batch_size, num_heads, seq_len_q, seq_len_k)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Compute weighted sum of values using attention weights
        output = torch.matmul(attention_weights, value)
        
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention as described in 'Attention Is All You Need'.
    
    This module splits the input into multiple heads, applies scaled dot-product attention
    to each head independently, and then concatenates the results and projects them.
    This allows the model to jointly attend to information from different representation subspaces.
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        Initialize Multi-Head Attention module.
        
        Args:
            d_model: Model dimension (embedding dimension)
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super(MultiHeadAttention, self).__init__()
        
        # Ensure d_model is divisible by num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension of each head
        
        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Final output projection
        self.W_o = nn.Linear(d_model, d_model)
        
        # Attention mechanism
        self.attention = ScaledDotProductAttention()
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
    def split_heads(self, x, batch_size):
        """
        Split the last dimension into (num_heads, d_k)
        and transpose the result to (batch_size, num_heads, seq_len, d_k)
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            batch_size: Batch size
            
        Returns:
            Reshaped tensor of shape (batch_size, num_heads, seq_len, d_k)
        """
        # Reshape to (batch_size, seq_len, num_heads, d_k)
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        
        # Transpose to (batch_size, num_heads, seq_len, d_k)
        return x.transpose(1, 2)
    
    def forward(self, query, key, value, mask=None):
        """
        Forward pass for Multi-Head Attention.
        
        Args:
            query: Query tensor of shape (batch_size, seq_len_q, d_model)
            key: Key tensor of shape (batch_size, seq_len_k, d_model)
            value: Value tensor of shape (batch_size, seq_len_v, d_model) where seq_len_k = seq_len_v
            mask: Optional mask tensor
            
        Returns:
            output: Output tensor after multi-head attention and final projection
            attention_weights: Attention weights from all heads
        """
        batch_size = query.size(0)
        
        # Linear projections and split into multiple heads
        q = self.split_heads(self.W_q(query), batch_size)  # (batch_size, num_heads, seq_len_q, d_k)
        k = self.split_heads(self.W_k(key), batch_size)    # (batch_size, num_heads, seq_len_k, d_k)
        v = self.split_heads(self.W_v(value), batch_size)  # (batch_size, num_heads, seq_len_v, d_k)
        
        # Apply scaled dot-product attention to each head
        output, attention_weights = self.attention(q, k, v, mask)
        
        # Concatenate heads and apply final linear projection
        # First, transpose back to (batch_size, seq_len_q, num_heads, d_k)
        output = output.transpose(1, 2).contiguous()
        
        # Reshape to (batch_size, seq_len_q, d_model)
        output = output.view(batch_size, -1, self.d_model)
        
        # Apply final linear projection and dropout
        output = self.dropout(self.W_o(output))
        
        return output, attention_weights