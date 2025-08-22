import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
from transformer import Transformer
from tqdm import tqdm
import matplotlib.pyplot as plt


def create_toy_dataset(num_samples=1000, max_length=10, vocab_size=100):
    """
    Create a toy dataset for machine translation.
    
    Args:
        num_samples: Number of samples in the dataset
        max_length: Maximum sequence length
        vocab_size: Size of vocabulary
        
    Returns:
        src_data: Source sequences
        tgt_data: Target sequences
    """
    # Create random source sequences
    src_data = torch.randint(1, vocab_size, (num_samples, max_length))
    
    # Create target sequences (simple transformation of source sequences)
    # For this toy example, we'll just shift the source sequence by 1
    # and add a small random offset
    tgt_data = torch.zeros_like(src_data)
    tgt_data[:, :-1] = src_data[:, 1:]
    tgt_data[:, -1] = src_data[:, 0]
    
    # Add some random noise to make it more interesting
    random_offset = torch.randint(-5, 5, (num_samples, max_length))
    tgt_data = torch.clamp(tgt_data + random_offset, 1, vocab_size - 1)
    
    return src_data, tgt_data


def create_masks(src, tgt, pad_idx=0):
    """
    Create masks for transformer.
    
    Args:
        src: Source sequence tensor
        tgt: Target sequence tensor
        pad_idx: Padding token index
        
    Returns:
        src_mask: Source padding mask
        tgt_mask: Target padding and causal mask
    """
    # Source padding mask
    src_mask = (src == pad_idx).unsqueeze(1).unsqueeze(2)
    
    # Target padding mask
    tgt_padding_mask = (tgt == pad_idx).unsqueeze(1).unsqueeze(2)
    
    # Target causal mask
    seq_len = tgt.size(1)
    tgt_causal_mask = torch.triu(torch.ones(1, seq_len, seq_len), diagonal=1).bool()
    tgt_causal_mask = tgt_causal_mask.to(tgt.device)
    
    # Combine padding and causal masks
    tgt_mask = tgt_padding_mask | tgt_causal_mask.unsqueeze(0)
    
    return src_mask, tgt_mask


def train_epoch(model, dataloader, optimizer, criterion, device):
    """
    Train the model for one epoch.
    
    Args:
        model: Transformer model
        dataloader: DataLoader for training data
        optimizer: Optimizer
        criterion: Loss function
        device: Device to use for training
        
    Returns:
        epoch_loss: Average loss for the epoch
    """
    model.train()
    epoch_loss = 0
    
    for batch in tqdm(dataloader):
        src, tgt = batch
        src, tgt = src.to(device), tgt.to(device)
        
        # Create target input and output
        # Target input is used for the decoder (shifted right)
        # Target output is used for computing the loss
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        
        # Forward pass
        optimizer.zero_grad()
        output, _, _, _ = model(src, tgt_input)
        
        # Reshape output and target for loss computation
        output = output.contiguous().view(-1, output.size(-1))
        tgt_output = tgt_output.contiguous().view(-1)
        
        # Compute loss
        loss = criterion(output, tgt_output)
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    return epoch_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """
    Evaluate the model.
    
    Args:
        model: Transformer model
        dataloader: DataLoader for evaluation data
        criterion: Loss function
        device: Device to use for evaluation
        
    Returns:
        epoch_loss: Average loss for the evaluation
    """
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for batch in dataloader:
            src, tgt = batch
            src, tgt = src.to(device), tgt.to(device)
            
            # Create target input and output
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Forward pass
            output, _, _, _ = model(src, tgt_input)
            
            # Reshape output and target for loss computation
            output = output.contiguous().view(-1, output.size(-1))
            tgt_output = tgt_output.contiguous().view(-1)
            
            # Compute loss
            loss = criterion(output, tgt_output)
            
            epoch_loss += loss.item()
    
    return epoch_loss / len(dataloader)


def visualize_attention(model, src, tgt, device):
    """
    Visualize attention weights.
    
    Args:
        model: Transformer model
        src: Source sequence
        tgt: Target sequence
        device: Device to use
    """
    model.eval()
    
    with torch.no_grad():
        # Forward pass
        _, encoder_attention, decoder_self_attention, decoder_cross_attention = model(src, tgt)
        
        # Get attention weights from the last layer
        enc_attn = encoder_attention[-1][0, 0].cpu().numpy()
        dec_self_attn = decoder_self_attention[-1][0, 0].cpu().numpy()
        dec_cross_attn = decoder_cross_attention[-1][0, 0].cpu().numpy()
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Plot encoder self-attention
        axes[0].matshow(enc_attn, cmap='viridis')
        axes[0].set_title('Encoder Self-Attention')
        axes[0].set_xlabel('Source Position')
        axes[0].set_ylabel('Source Position')
        
        # Plot decoder self-attention
        axes[1].matshow(dec_self_attn, cmap='viridis')
        axes[1].set_title('Decoder Self-Attention')
        axes[1].set_xlabel('Target Position')
        axes[1].set_ylabel('Target Position')
        
        # Plot decoder cross-attention
        axes[2].matshow(dec_cross_attn, cmap='viridis')
        axes[2].set_title('Decoder Cross-Attention')
        axes[2].set_xlabel('Source Position')
        axes[2].set_ylabel('Target Position')
        
        plt.tight_layout()
        plt.savefig('attention_visualization.png')
        plt.close()


def main():
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Hyperparameters
    vocab_size = 100
    d_model = 128
    num_heads = 4
    num_encoder_layers = 3
    num_decoder_layers = 3
    d_ff = 512
    dropout = 0.1
    batch_size = 32
    num_epochs = 10
    learning_rate = 0.0001
    
    # Create toy dataset
    print("Creating toy dataset...")
    src_data, tgt_data = create_toy_dataset(num_samples=1000, max_length=10, vocab_size=vocab_size)
    
    # Split into train and validation sets
    train_size = int(0.8 * len(src_data))
    train_src, train_tgt = src_data[:train_size], tgt_data[:train_size]
    val_src, val_tgt = src_data[train_size:], tgt_data[train_size:]
    
    # Create dataloaders
    train_dataset = torch.utils.data.TensorDataset(train_src, train_tgt)
    val_dataset = torch.utils.data.TensorDataset(val_src, val_tgt)
    
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size
    )
    
    # Initialize model
    print("Initializing model...")
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        d_ff=d_ff,
        dropout=dropout
    ).to(device)
    
    # Initialize optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # Training loop
    print("Starting training...")
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_dataloader, optimizer, criterion, device)
        train_losses.append(train_loss)
        
        # Evaluate
        val_loss = evaluate(model, val_dataloader, criterion, device)
        val_losses.append(val_loss)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # Plot training and validation loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig('loss_plot.png')
    plt.close()
    
    # Visualize attention weights
    print("Visualizing attention weights...")
    sample_src = src_data[:1].to(device)
    sample_tgt = tgt_data[:1].to(device)
    visualize_attention(model, sample_src, sample_tgt, device)
    
    print("Training complete!")


if __name__ == "__main__":
    main()