import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

#Define parameters for audio processing

SAMPLE_RATE = 22050 # Sample rate for LJ Speech Dataset (check README)
N_FFT = 1024 # FFT window size
HOP_LENGTH = 256 #how many samples between successive frames
N_MELS = 80 # vertical bins in mel spectrogram
FIXED_LENGTH = 256 # number of frames in fixed length segments

class SpeechDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        # List all .wav files in the directory
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.wav')]
        
        # Initialize mel spectrogram transformer
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS
        )
        
        #Amplitude to decibel converter
        self.to_db = torchaudio.transforms.AmplitudeToDB()

    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        # Load audio file
        file_path = os.path.join(self.data_dir, self.file_list[idx])
        waveform, _ = librosa.load(file_path, sr=SAMPLE_RATE) # Load with librosa to ensure consistent sample rate
        wav_tensor = torch.from_numpy(waveform).float() # Convert to tensor

        # Compute mel spectrogram
        mel_spec = self.mel_spectrogram(wav_tensor)
        
        # Convert to decibel scale
        mel_spec_db = self.to_db(mel_spec)

        # Normalize to [0, 1]
        mel_spec_norm = torch.clamp((mel_spec_db + 100) / 100, 0, 1) # Assuming -100 dB is min and 0 dB is max (might need adjustment)

        # zero-pad or trim to fixed length
        if mel_spec_norm.shape[1] < FIXED_LENGTH:
            pad_amount = FIXED_LENGTH - mel_spec_norm.shape[1]
            mel_spec_norm = torch.nn.functional.pad(mel_spec_norm, (0, pad_amount), "constant", 0)
        else:
            # Trim to fixed length (randomly select a segment)
            start_idx = torch.randint(0, mel_spec_norm.shape[1] - FIXED_LENGTH + 1, (1,)).item()
            mel_spec_norm = mel_spec_norm[:, start_idx:start_idx + FIXED_LENGTH]

        # Return normalized mel spectrogram after adding channel dimension (since models expect 3D input)
        return mel_spec_norm.unsqueeze(0)
    
# Function to create DataLoader    
def get_dataloader(data_dir, batch_size=32, shuffle=True, num_workers=4):
    dataset = SpeechDataset(data_dir)
    #use pin_memory for faster transfer to GPU if using GPU
    use_pin_memory = torch.cuda.is_available() # Check if GPU is available

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=use_pin_memory)
    
    return dataloader

# Example usage
if __name__ == "__main__":
    data_dir = "/Users/antareepgogoi/Codes/SpeechVAE/LJSpeech-1.1/wavs" 

    print("Creating DataLoader...")

    if not os.path.exists(data_dir):
        print(f"Data directory {data_dir} does not exist. Please check the path.")
        print("Please download the LJ Speech Dataset from https://keithito.com/LJ-Speech-Dataset/ and extract it to the specified path.")
        exit(1)

    else:
        print(f"Data directory found: {data_dir}")

    dataloader = get_dataloader(data_dir, batch_size=4)
    
    # # Iterate through one batch
    # for batch in dataloader:
    #     print("Batch shape:", batch.shape) # Should be (batch_size, 1, N_MELS, FIXED_LENGTH)
    #     break
    # Get one batch
    batch = next(iter(dataloader))
    print("Batch shape:", batch.shape) # Should be (batch_size, 1, N_MELS, FIXED_LENGTH)

    #visualize one sample
    sample = batch[0].squeeze(0) # Remove channel dimension
    plt.figure(figsize=(10, 4))
    plt.imshow(sample.numpy(), aspect='auto', origin='lower')
    plt.title('Normalized Mel Spectrogram Sample')
    plt.colorbar()
    plt.xlabel('Time Frames')
    plt.ylabel('Mel Bins')
    plt.tight_layout()
    plt.show()