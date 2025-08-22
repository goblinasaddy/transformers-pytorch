import torch
import torch.nn as nn
from attention import MultiHeadAttention
from feed_forward import PositionwiseFeedForward


class EncoderLayer(nn.Module):
    """
    Encoder Layer as described in 'Attention Is All You Need'.
    
    Each encoder layer consists of:
    1. Multi-Head Self-Attention mechanism
    2. Position-wise Feed Forward Network
    
    Each sub-layer has a residual connection followed by layer normalization.
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Encoder Layer.
        
        Args:
            d_model: Model dimension (embedding dimension)
            num_heads: Number of attention heads
            d_ff: Hidden dimension of the feed-forward network
            dropout: Dropout probability
        """
        super(EncoderLayer, self).__init__()
        
        # Multi-Head Self-Attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Position-wise Feed Forward Network
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        Forward pass for Encoder Layer.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional mask tensor for self-attention
            
        Returns:
            Output tensor after self-attention and feed-forward network
            attention_weights: Self-attention weights for visualization
        """
        # Self-Attention with residual connection and layer normalization
        attn_output, attention_weights = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed Forward Network with residual connection and layer normalization
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x, attention_weights


class Encoder(nn.Module):
    """
    Encoder as described in 'Attention Is All You Need'.
    
    The encoder consists of N identical encoder layers stacked on top of each other.
    """
    
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Encoder.
        
        Args:
            num_layers: Number of encoder layers
            d_model: Model dimension (embedding dimension)
            num_heads: Number of attention heads
            d_ff: Hidden dimension of the feed-forward network
            dropout: Dropout probability
        """
        super(Encoder, self).__init__()
        
        # Stack of encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
    def forward(self, x, mask=None):
        """
        Forward pass for Encoder.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional mask tensor for self-attention
            
        Returns:
            Output tensor after all encoder layers
            attention_weights: Self-attention weights from all layers for visualization
        """
        # Store attention weights from each layer for visualization
        attention_weights = []
        
        # Pass input through each encoder layer
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
            attention_weights.append(attn_weights)
            
        return x, attention_weights