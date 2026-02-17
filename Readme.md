

# Generative Models with Autoencoders: From Reconstruction to Facial Expression Synthesis

## Project Overview

This project provides a hands-on journey through the world of generative modeling, starting with the fundamentals of Autoencoders (AEs) and culminating in the exploratory power of Variational Autoencoders (VAEs). Using the **FER2013 facial expression dataset**, we move from simple image reconstruction to practical applications like anomaly detection and denoising, and finally to generating novel, synthetic faces and interpreting the learned emotional landscape.
![alt text](dataset.png)
The core progression of this project is:
1.  **Reconstruction:** Learning to compress and reconstruct facial images with a basic Autoencoder.
2.  **Application:** Using the AE for practical tasks like anomaly detection and image denoising.
3.  **Generation:** Building a Variational Autoencoder (VAE) to learn a probabilistic latent space capable of generating new faces.
4.  **Interpretation:** Exploring the VAE's latent space to understand how it organizes emotions, enabling us to morph between expressions and reflect on the continuous nature of human affect.

---

## Key Concepts Covered

*   **Autoencoders (AEs):** Encoder-decoder architecture for unsupervised representation learning.
*   **Denoising Autoencoders (DAEs):** Training a model to reconstruct clean images from corrupted inputs.
*   **Convolutional Autoencoders (CAEs):** Using convolutional layers to respect spatial hierarchies in images.
*   **Anomaly Detection:** Using reconstruction error as a metric to identify out-of-distribution samples (unseen emotions).
*   **Variational Autoencoders (VAEs):** A generative model with a probabilistic latent space.
*   **The Reparameterization Trick:** Enabling gradient-based training of stochastic models.
*   **VAE Loss:** Balancing reconstruction fidelity (MSE/BCE Loss) and latent space structure (KL Divergence).
*   **Generative Sampling:** Creating new, synthetic images by sampling from the latent space.
*   **Latent Space Visualization:** Using PCA and t-SNE to project and interpret high-dimensional embeddings.
*   **Latent Space Interpolation:** Morphing between facial expressions by traversing the learned emotion manifold.

---

## Dataset

This project uses the **FER2013 (Facial Expression Recognition)** dataset. It consists of 48x48 pixel grayscale images of faces, each labeled with one of seven emotions: **Angry, Disgust, Fear, Happy, Sad, Surprise, and Neutral**.

For the purpose of this project, a pre-processed and downsampled version (`fer2013_train.npz`) is used to ensure balanced classes and manageable training times. The models learn in a self-supervised (AE/VAE) or unsupervised manner, using the labels primarily for visualization and interpretation of the learned latent spaces.

---

## Notebooks Overview

This project is structured as a series of four interconnected Jupyter notebooks. It is recommended to run them in order, as later notebooks build upon the models and concepts introduced in earlier ones.

###  Notebook 1: The Basic Autoencoder
[**`Notebook1_Basic_Autoencoder.ipynb`**](Notebook1_Basic_Autoencoder.ipynb)

This notebook introduces the fundamental concepts of autoencoders as a reconstructive generative model.
![alt text](resconstruct.png)
*   **Objectives:**
    *   Understand the architecture of an autoencoder (encoder, decoder, bottleneck).
    *   Prepare and visualize the FER2013 dataset.
    *   Build and train a fully-connected Autoencoder in PyTorch.
    *   Visualize original vs. reconstructed images to assess model performance.
    *   Perform an initial exploration of the latent space using PCA and t-SNE.

### Notebook 2: Anomaly Detection and Denoising with Autoencoders
[**`Notebook2_Applications.ipynb`**](Notebook2_Applications.ipynb)

This notebook uses the trained autoencoder for two practical applications, demonstrating how reconstruction error can be a powerful tool.
![alt text](noisy-reconstruct.png)
*   **Objectives:**
    *   **Anomaly Detection:** Train an AE on a subset of "known" emotions and use its reconstruction error to detect "unknown" (anomalous) emotions.
    *   **Denoising Autoencoder (DAE):** Train an AE to reconstruct clean images from inputs corrupted with Gaussian noise, forcing it to learn robust structural features.
    *   Introduce and implement an optional **Convolutional Autoencoder (CAE)** for improved spatial feature learning.

### Notebook 3: Variational Autoencoders (VAEs) for Generation
[**`Notebook3_Variational_Autoencoder.ipynb`**](Notebook3_Variational_Autoencoder.ipynb)

This notebook makes the leap from deterministic reconstruction to probabilistic generation by introducing the Variational Autoencoder (VAE).
![alt text](ae-vae-diff.png)
*   **Objectives:**
    *   Understand the conceptual shift from a deterministic latent point (AE) to a probabilistic latent distribution (VAE).
    *   Implement the **reparameterization trick** to allow for differentiable sampling.
    *   Define the VAE loss function, combining **reconstruction loss** and **KL divergence**.
    *   Train the VAE on the facial expression data.
    *   **Generate new, synthetic faces** by sampling from the latent prior distribution ($z \sim \mathcal{N}(0, I)$).

### Notebook 4: VAE Exploration and Interpretation
[**`Notebook4_VAE_Interpretation.ipynb`**](Notebook4_VAE_Interpretation.ipynb)

This final notebook dives deep into the rich, structured latent space learned by the VAE to interpret what the model "understands" about emotions.
![alt text](dataset.png)
*   **Objectives:**
    *   Visualize the VAE's latent space and observe how it clusters different emotions.
    *   Perform **latent space interpolation** to create smooth "morphing" transitions between different facial expressions (e.g., Happy → Fear).
    *   Compare the scattered latent space of a standard AE with the smooth, continuous manifold of a VAE.
    *   Reflect on how the VAE's structure mirrors the **"emotion continuum"** in psychology, paving the way for applications in HCI, affective computing, and digital art.

---

## Core Results and Visualizations

Throughout the notebooks, we generate several key visualizations that tell the story of our models:

*   **Reconstructions:** Side-by-side comparisons of original and reconstructed faces show the AE's ability to capture essential features while smoothing noise.
*   **Anomaly Detection Histograms:** Distributions of reconstruction errors clearly show that unseen emotions (anomalies) produce higher errors than known emotions.
*   **Denoising Triplets:** Visuals of `Noisy Input → Reconstructed Output → Original Clean Image` demonstrate the DAE's effectiveness at restoring data.
*   **Generated Faces:** Grids of novel, synthetic faces sampled from the VAE's latent space showcase its generative capabilities.
*   **Latent Space Scatter Plots:** PCA and t-SNE plots colored by emotion reveal the semantic structure of the latent space, with the VAE showing more continuous and organized clusters than the AE.
*   **Emotion Morphing:** Sequences of images showing a smooth transition from one emotion to another (e.g., a smile gradually turning into a frown) by interpolating between latent vectors.

---

## Setup and Usage

### Prerequisites

*   Python 3.8+
*   Git

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Extroverted-introvert/emotion-synthesis-vae
    cd emotion-synthesis-vae
    ```

2.  **Create and activate a virtual environment (Recommended):**
    Using a virtual environment is a best practice to keep project dependencies isolated.
    ```bash
    # Create the virtual environment
    python -m venv venv

    # Activate the environment
    # On Windows:
    .\venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    All required Python packages are listed in the `requirements.txt` file. Install them with a single command:
    ```bash
    pip install -r requirements.txt
    ```

### Running the Project

1.  **Dataset:** Ensure the pre-processed dataset `fer2013_train.npz` is present in the root directory. The code in `Notebook 1` shows how this file can be generated from the original `fer2013.csv`.

2.  **Launch Jupyter:** With your virtual environment activated, start Jupyter Lab:
    ```bash
    jupyter lab
    ```

3.  **Execute Notebooks:** Open and run the notebooks in sequence (from 1 to 4) to train the models and reproduce the analyses.
    *   `Notebook 1` trains and saves `ae_model.pth`.
    *   `Notebook 3` trains and saves `vae_model.pth`.
    *   Notebooks 2 and 4 depend on these saved model files for their analyses.