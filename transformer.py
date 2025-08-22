import torch
import torch.nn as nn
import math
from encoder import Encoder
from decoder import Decoder
from positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    """
    Transformer model as described in 'Attention Is All You Need'.
    
    The Transformer model consists of an encoder and a decoder, each composed of
    multiple identical layers. It uses self-attention mechanisms instead of RNNs
    or CNNs to process sequential data.
    """
    
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        num_heads=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        d_ff=2048,
        max_seq_length=5000,
        dropout=0.1
    ):
        """
        Initialize Transformer model.
        
        Args:
            src_vocab_size: Size of source vocabulary
            tgt_vocab_size: Size of target vocabulary
            d_model: Model dimension (embedding dimension)
            num_heads: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            d_ff: Hidden dimension of the feed-forward network
            max_seq_length: Maximum sequence length for positional encoding
            dropout: Dropout probability
        """
        super(Transformer, self).__init__()
        
        # Embedding layers
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # Scale embeddings by sqrt(d_model)
        self.d_model = d_model
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        
        # Encoder and Decoder
        self.encoder = Encoder(num_encoder_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_decoder_layers, d_model, num_heads, d_ff, dropout)
        
        # Final linear layer and softmax for output probabilities
        self.linear = nn.Linear(d_model, tgt_vocab_size)
        
    def generate_padding_mask(self, seq):
        """
        Generate padding mask for attention.
        
        Args:
            seq: Input sequence tensor of shape (batch_size, seq_len)
            
        Returns:
            Mask tensor of shape (batch_size, 1, 1, seq_len)
        """
        # Create mask for padding tokens (value 0)
        # Shape: (batch_size, 1, 1, seq_len)
        return (seq == 0).unsqueeze(1).unsqueeze(2)
    
    def generate_causal_mask(self, size):
        """
        Generate causal mask for decoder self-attention.
        
        Args:
            size: Size of the square mask
            
        Returns:
            Causal mask tensor of shape (1, 1, size, size)
        """
        # Create mask to prevent attending to future positions
        # Shape: (1, 1, size, size)
        mask = torch.triu(torch.ones(1, 1, size, size), diagonal=1).bool()
        return mask
    
    def forward(self, src, tgt):
        """
        Forward pass for Transformer.
        
        Args:
            src: Source sequence tensor of shape (batch_size, src_seq_len)
            tgt: Target sequence tensor of shape (batch_size, tgt_seq_len)
            
        Returns:
            Output tensor of shape (batch_size, tgt_seq_len, tgt_vocab_size)
            encoder_attention: Attention weights from encoder for visualization
            decoder_self_attention: Self-attention weights from decoder for visualization
            decoder_cross_attention: Cross-attention weights from decoder for visualization
        """
        # Get sequence lengths
        src_seq_len = src.size(1)
        tgt_seq_len = tgt.size(1)
        
        # Create masks
        src_padding_mask = self.generate_padding_mask(src)
        tgt_padding_mask = self.generate_padding_mask(tgt)
        tgt_causal_mask = self.generate_causal_mask(tgt_seq_len).to(tgt.device)
        
        # Combine padding and causal masks for decoder self-attention
        tgt_mask = tgt_padding_mask | tgt_causal_mask
        
        # Embed source and target sequences and scale by sqrt(d_model)
        src_embedded = self.src_embedding(src) * math.sqrt(self.d_model)
        tgt_embedded = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        
        # Add positional encoding
        src_embedded = self.positional_encoding(src_embedded)
        tgt_embedded = self.positional_encoding(tgt_embedded)
        
        # Pass through encoder
        enc_output, encoder_attention = self.encoder(src_embedded, src_padding_mask)
        
        # Pass through decoder
        dec_output, decoder_self_attention, decoder_cross_attention = self.decoder(
            tgt_embedded, enc_output, tgt_mask, src_padding_mask
        )
        
        # Pass through final linear layer
        output = self.linear(dec_output)
        
        return output, encoder_attention, decoder_self_attention, decoder_cross_attention
    
    def encode(self, src):
        """
        Encode source sequence.
        
        Args:
            src: Source sequence tensor of shape (batch_size, src_seq_len)
            
        Returns:
            Encoded source sequence
            encoder_attention: Attention weights from encoder for visualization
        """
        # Create padding mask
        src_padding_mask = self.generate_padding_mask(src)
        
        # Embed source sequence and scale by sqrt(d_model)
        src_embedded = self.src_embedding(src) * math.sqrt(self.d_model)
        
        # Add positional encoding
        src_embedded = self.positional_encoding(src_embedded)
        
        # Pass through encoder
        enc_output, encoder_attention = self.encoder(src_embedded, src_padding_mask)
        
        return enc_output, encoder_attention, src_padding_mask
    
    def decode(self, tgt, enc_output, src_padding_mask):
        """
        Decode target sequence given encoded source.
        
        Args:
            tgt: Target sequence tensor of shape (batch_size, tgt_seq_len)
            enc_output: Encoded source sequence
            src_padding_mask: Padding mask for source sequence
            
        Returns:
            Output probabilities
            decoder_self_attention: Self-attention weights from decoder for visualization
            decoder_cross_attention: Cross-attention weights from decoder for visualization
        """
        # Get target sequence length
        tgt_seq_len = tgt.size(1)
        
        # Create masks
        tgt_padding_mask = self.generate_padding_mask(tgt)
        tgt_causal_mask = self.generate_causal_mask(tgt_seq_len).to(tgt.device)
        
        # Combine padding and causal masks for decoder self-attention
        tgt_mask = tgt_padding_mask | tgt_causal_mask
        
        # Embed target sequence and scale by sqrt(d_model)
        tgt_embedded = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        
        # Add positional encoding
        tgt_embedded = self.positional_encoding(tgt_embedded)
        
        # Pass through decoder
        dec_output, decoder_self_attention, decoder_cross_attention = self.decoder(
            tgt_embedded, enc_output, tgt_mask, src_padding_mask
        )
        
        # Pass through final linear layer
        output = self.linear(dec_output)
        
        return output, decoder_self_attention, decoder_cross_attention