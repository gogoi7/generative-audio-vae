import torch
from torch import nn, optim
from model import SpeechVAE
from dataset import get_dataloader, FIXED_LENGTH, N_MELS, SAMPLE_RATE

# Define KL Divergence loss
def kl_divergence(mu, logvar):
    """
    Compute Kullback-Leibler divergence loss between learned latent distribution and standard normal distribution. (source: Kingma and Welling, 2013)
    Args:
        mu: Mean of the latent distribution
        logvar: Log variance of the latent distribution
    Returns:
        KL divergence loss (Analytically computed with closed form solution: 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2))
    """
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

if __name__ == "__main__":
    print("Starting training...")
    
    #use GPU if available (CUDA if NVIDIA GPU is present, MPS for Apple Silicon, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Training parameters
    DATA_DIR = "/Users/antareepgogoi/Codes/SpeechVAE/LJSpeech-1.1/wavs" # Path to the wav files
    BATCH_SIZE = 32
    EPOCHS = 10 # Number of training epochs, increase later for better results
    LEARNING_RATE = 1e-3 # Learning rate for optimizer, can be tuned
    LATENT_DIM = 128 # Dimension of latent space

    # Create DataLoader
    dataloader = get_dataloader(DATA_DIR, batch_size=BATCH_SIZE)
    print("DataLoader created.")
    print(f"Dataset size: {len(dataloader.dataset)} samples")

    # Initialize model, optimizer and loss function
    model = SpeechVAE(in_channels=1, latent_dim=LATENT_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) #Using Adam optimizer
    recon_loss_fn = nn.BCELoss(reduction='sum') #Binary Cross Entropy loss for reconstruction since output is between 0 and 1

    # Training loop

    for epoch in range(EPOCHS):
        model.train()
        total_recon_loss = 0
        total_kl_loss = 0
        total_loss = 0
        
        for batch_idx, data in enumerate(dataloader):
            data = data.to(device) # Move data to device (GPU/MPS/CPU)
            
            optimizer.zero_grad() # Zero gradients
            
            # Forward pass
            recon_batch, mu, logvar = model(data)
            
            # Compute losses
            recon_loss = recon_loss_fn(recon_batch, data) # Reconstruction loss: How well the output matches input
            kl_loss = kl_divergence(mu, logvar) # KL divergence loss: How close the latent distribution is to standard normal
            loss = recon_loss + kl_loss # Total loss: sum of reconstruction and KL losses (can weight KL loss if needed)
            
            # Backward pass and optimization step
            loss.backward()
            optimizer.step()
            
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Batch [{batch_idx}/{len(dataloader)}] "
                    f"Reconstruction Loss: {recon_loss.item()/len(data):.4f} "
                    f"KL Loss: {kl_loss.item()/len(data):.4f} "
                    f"Total Loss: {loss.item()/len(data):.4f}")
        
        avg_recon_loss = total_recon_loss / len(dataloader.dataset)
        avg_kl_loss = total_kl_loss / len(dataloader.dataset)
        avg_total_loss = total_loss / len(dataloader.dataset)
        
        print(f"====> Epoch: {epoch+1}/{EPOCHS} Average Reconstruction Loss: {avg_recon_loss:.4f} "
                f"Average KL Loss: {avg_kl_loss:.4f} Average Total Loss: {avg_total_loss:.4f}")
        
        # Save model checkpoint every few epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = f"speech_vae_epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Model checkpoint saved at {checkpoint_path}")
    print("Training complete.")