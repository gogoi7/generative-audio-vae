# Generative Audio VAE (PyTorch)

This is a complete, end-to-end generative model for audio synthesis, implemented in PyTorch. The model is a **Variational Autoencoder (VAE)** trained to learn the "texture" of human speech and generate new, synthetic audio clips.

This project was built to gain hands-on experience with:
* Generative models (VAEs)
* Audio processing (`librosa`, `torchaudio`)
* End-to-end PyTorch model development

The generated audio after 10 epochs sounds robotic, which is expected. This demonstrates a successful "proof-of-concept" of the model learning the underlying features of speech audio.

---

## How It Works

The pipeline is built in two main phases:

### 1. Training Phase (`dataset.py`, `model.py`, `train.py`)

1.  **Data Pipeline:** The `dataset.py` script loads `.wav` files from the LJ Speech dataset.
2.  **Audio Processing:** It uses `librosa` and `torchaudio` to convert the 1D audio waveforms into 2D **Mel Spectrograms** (e.g., `[1, 80, 256]` images).
3.  **VAE Model:** The `model.py` script defines the VAE, which consists of:
    * An **Encoder** (a CNN) that compresses the spectrogram into a latent "recipe."
    * A **Decoder** (a Transposed CNN) that reconstructs the spectrogram from that recipe.
4.  **Training:** The `train.py` script trains the model by optimizing a two-part loss function:
    * **Reconstruction Loss (BCE):** Ensures the reconstructed spectrogram looks like the original.
    * **KL Divergence:** Organizes the latent space to make it "creative."

### 2. Generation Phase (`generate.py`)

1.  **Load Model:** Loads the trained `vae_model_epoch_10.pth`.
2.  **Sample:** Generates a random vector (`z`) from the latent space.
3.  **Decode:** Feeds this random vector into the **Decoder** only, which generates a new, synthetic spectrogram.
4.  **Invert:** Uses `librosa`'s Griffin-Lim algorithm (`mel_to_audio`) to convert the 2D spectrogram back into a 1D audio waveform.
5.  **Save:** Saves the final audio as `generated_audio.wav`.

---

## Project Structure

* `dataset.py`: The `Dataset` and `DataLoader` for loading and processing audio.
* `model.py`: Defines the `SpeechVAE` (Encoder/Decoder) architecture.
* `train.py`: The main training script.
* `generate.py`: The script to generate and save new audio.