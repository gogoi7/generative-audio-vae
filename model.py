import torch
from torch import nn

# Simple VAE model for speech spectrograms

class SpeechVAE(nn.Module):
    """
    A simple Variational Autoencoder (VAE) for speech spectrograms.
    Assumes input spectrograms of shape [B, 1, N_MELS, FIXED_LENGTH]
    in_channels: Number of input channels (1 for mel spectrograms)
    latent_dim: Dimension of the latent space which is the size of the encoded representation
    """
    def __init__(self, in_channels=1, latent_dim=128): 
        # Initialize the VAE model
        super(SpeechVAE, self).__init__()
        
        # Encoder: Convolutional layers to encode the input spectrogram
        # Output size after conv layers will depend on input size
        # Assuming input size is [B, 1, N_MELS, FIXED_LENGTH]
        # We will use 4 conv layers with stride 2 to downsample (stride is the factor by which we reduce the size)
        # Each conv layer halves the height and width
        # After 4 layers, size will be reduced by 2^4 = 16 times
        # So final feature map size will be [B, 256, N_MELS/16, FIXED_LENGTH/16] (N_MELS=80, FIXED_LENGTH=256 in dataset.py)
        #the kernel_size is the size of the sliding window over the input to convolve

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1), # [B, 32, 40, 128]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # [B, 64, 20, 64]
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # [B, 128, 10, 32]
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # [B, 256, 5, 16]
            nn.ReLU(),
            nn.Flatten() # Flatten to [B, 256*5*16 = 20480]
        )

        #Latent space parameters
        #layer to compute mean and log variance of latent space (fuzzy representation!)
        self.fc_mu = nn.Linear(256 * 5 * 16, latent_dim)
        self.fc_logvar = nn.Linear(256 * 5 * 16, latent_dim)

        #Decoder: Transposed convolutional layers to reconstruct the spectrogram
        self.decoder_input = nn.Linear(latent_dim, 256 * 5 * 16) #A linear layer to prepare for deconvolution
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (256, 5, 16)), # Reshape to [B, 256, 5, 16]
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1), # [B, 128, 10, 32]
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1), # [B, 64, 20, 64]
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), # [B, 32, 40, 128]
            nn.ReLU(),
            nn.ConvTranspose2d(32, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1), # [B, 1, 80, 256]
            nn.Sigmoid() # Output values between 0 and 1
        )

    def encode(self, x):
        """Encode input spectrogram to latent space parameters"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick to sample from N(mu, var) from N(0,1)"""
        std = torch.exp(0.5 * logvar) # Standard deviation from log variance
        eps = torch.randn_like(std) # Random normal noise
        return mu + eps * std # Sampled latent vector
    
    def decode(self, z):
        """Decode latent vector to reconstruct spectrogram"""
        h = self.decoder_input(z)
        x_recon = self.decoder(h)
        return x_recon
    
    def forward(self, x):
        """Forward pass through the VAE"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
    
# Example usage:

if __name__ == "__main__":
    #check if GPU is available
    #use MPS for macbooks with Apple Silicon
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    model = SpeechVAE().to(device)
    sample_input = torch.randn(4, 1, 80, 256).to(device) # Batch of 4 dummy spectrograms

    print("Passing sample input through the VAE...")
    print(f"Sample input shape: {sample_input.shape}")

    recon, mu, logvar = model(sample_input)

    print(f"\n--- VAE Output Shapes ---")
    print(f"Reconstructed shape: {recon.shape}") # Should be [4, 1, 80, 256]
    print(f"Latent mu shape: {mu.shape}")       # Should be [4, latent_dim]
    print(f"Latent logvar shape: {logvar.shape}") # Should be [4, latent_dim]
    print("\nVAE forward pass successful!")