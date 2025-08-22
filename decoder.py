import torch
import torch.nn as nn
from attention import MultiHeadAttention
from feed_forward import PositionwiseFeedForward


class DecoderLayer(nn.Module):
    """
    Decoder Layer as described in 'Attention Is All You Need'.
    
    Each decoder layer consists of:
    1. Masked Multi-Head Self-Attention mechanism
    2. Multi-Head Cross-Attention mechanism (attending to encoder outputs)
    3. Position-wise Feed Forward Network
    
    Each sub-layer has a residual connection followed by layer normalization.
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Decoder Layer.
        
        Args:
            d_model: Model dimension (embedding dimension)
            num_heads: Number of attention heads
            d_ff: Hidden dimension of the feed-forward network
            dropout: Dropout probability
        """
        super(DecoderLayer, self).__init__()
        
        # Masked Multi-Head Self-Attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Multi-Head Cross-Attention (attending to encoder outputs)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Position-wise Feed Forward Network
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, enc_output, self_mask=None, cross_mask=None):
        """
        Forward pass for Decoder Layer.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            enc_output: Output from the encoder of shape (batch_size, src_seq_len, d_model)
            self_mask: Optional mask tensor for self-attention (typically used for causal attention)
            cross_mask: Optional mask tensor for cross-attention (typically used for padding)
            
        Returns:
            Output tensor after self-attention, cross-attention, and feed-forward network
            self_attention_weights: Self-attention weights for visualization
            cross_attention_weights: Cross-attention weights for visualization
        """
        # Self-Attention with residual connection and layer normalization
        # This is typically masked to prevent attending to future positions
        self_attn_output, self_attention_weights = self.self_attention(x, x, x, self_mask)
        x = self.norm1(x + self.dropout(self_attn_output))
        
        # Cross-Attention with residual connection and layer normalization
        # This attends to the encoder output
        cross_attn_output, cross_attention_weights = self.cross_attention(
            x, enc_output, enc_output, cross_mask
        )
        x = self.norm2(x + self.dropout(cross_attn_output))
        
        # Feed Forward Network with residual connection and layer normalization
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x, self_attention_weights, cross_attention_weights


class Decoder(nn.Module):
    """
    Decoder as described in 'Attention Is All You Need'.
    
    The decoder consists of N identical decoder layers stacked on top of each other.
    """
    
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Decoder.
        
        Args:
            num_layers: Number of decoder layers
            d_model: Model dimension (embedding dimension)
            num_heads: Number of attention heads
            d_ff: Hidden dimension of the feed-forward network
            dropout: Dropout probability
        """
        super(Decoder, self).__init__()
        
        # Stack of decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
    def forward(self, x, enc_output, self_mask=None, cross_mask=None):
        """
        Forward pass for Decoder.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            enc_output: Output from the encoder of shape (batch_size, src_seq_len, d_model)
            self_mask: Optional mask tensor for self-attention (typically used for causal attention)
            cross_mask: Optional mask tensor for cross-attention (typically used for padding)
            
        Returns:
            Output tensor after all decoder layers
            self_attention_weights: Self-attention weights from all layers for visualization
            cross_attention_weights: Cross-attention weights from all layers for visualization
        """
        # Store attention weights from each layer for visualization
        self_attention_weights = []
        cross_attention_weights = []
        
        # Pass input through each decoder layer
        for layer in self.layers:
            x, self_attn_weights, cross_attn_weights = layer(
                x, enc_output, self_mask, cross_mask
            )
            self_attention_weights.append(self_attn_weights)
            cross_attention_weights.append(cross_attn_weights)
            
        return x, self_attention_weights, cross_attention_weights