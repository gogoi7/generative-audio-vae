import torch
import librosa
import numpy as np
import soundfile as sf
from model import SpeechVAE 
from dataset import SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS

#setup device CUDA/MPS/CPU
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Load pre-trained model
LATENT_DIM = 128  # Should match the dimension used during training
model_path = "speech_vae_epoch_10.pth"  # Path to the saved model. Change when trained further
OUTPUT_WAV = "generated_audio.wav"  # Output file for generated audio

print("Loading model...")
model = SpeechVAE(in_channels=1, latent_dim=LATENT_DIM).to(device)
model.load_state_dict(torch.load(model_path, map_location=device)) # Load model weights
model.eval() # Set to evaluation mode (disables dropout, batchnorm, etc.)
print("Model loaded.")

# Generate random latent vector

with torch.no_grad():
    print("Generating random latent vector...")
    z = torch.randn(1, LATENT_DIM).to(device)  # Single sample
    print(f"Latent vector shape: {z.shape}")

    # Decode to spectrogram
    print("Decoding latent vector to spectrogram...")
    recon_spec = model.decode(z)  # Output shape: [1, 1, 80, 256]

#post-process spectrogram to waveform

# Move to CPU and convert to numpy
recon_spec = recon_spec.squeeze().cpu().numpy()  # Shape: [80, 256]
print(f"Reconstructed spectrogram shape: {recon_spec.shape}")
# Denormalize from [0, 1] to original dB range
recon_spec_db = recon_spec * 100 - 100  # Assuming original dB range was [-100, 0]
print("Denormalized spectrogram to dB scale.")

# Convert from decibels to power (amplitude)
recon_spec_power = librosa.db_to_power(recon_spec_db)

# Convert mel spectrogram back to waveform using Griffin-Lim (iterative phase reconstruction)
print("Converting mel spectrogram back to waveform using Griffin-Lim...")
recon_wav = librosa.feature.inverse.mel_to_audio(
    recon_spec_power,
    sr=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH
) #n_iter can be adjusted for quality/speed tradeoff
print(f"Reconstructed waveform shape: {recon_wav.shape}")

# Save to WAV file

print(f"Saving generated audio to {OUTPUT_WAV}...") 
sf.write(OUTPUT_WAV, recon_wav, SAMPLE_RATE)
print("Audio saved.")