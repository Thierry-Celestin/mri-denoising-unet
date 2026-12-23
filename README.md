# MRI Denoising with a U-Net Autoencoder

A deep-learning pipeline for removing noise from 2D MRI slices using a lightweight U-Net-style convolutional autoencoder implemented in PyTorch.

The project demonstrates the complete workflow from DICOM loading and preprocessing to model training, quantitative evaluation, failure-case inspection, and visual comparison of noisy, denoised, and clean MRI slices.

## Project Highlights

- Processes paired **noisy and clean MRI DICOM slices**
- Uses **dataset-wide/global normalization** for more stable training
- Implements a compact **2D U-Net-style autoencoder** with skip connections
- Uses **L1 loss** and the **Adam optimizer**
- Evaluates reconstruction quality with **PSNR** and **SSIM**
- Includes **early stopping** and best-model checkpointing
- Inspects low-performing slices to understand model limitations
- Achieves approximately **35.5 dB PSNR** and **0.98 SSIM** on the validation data

## Denoising Results

<img width="880" height="595" alt="image" src="https://github.com/user-attachments/assets/00b07d42-fa8c-4898-b3f7-3103b72a1dfe" />

**Validation performance**
- PSNR: ≈ 35.5 dB
- SSIM: ≈ 0.98

The model substantially reduces noise while preserving the
structural information of the MRI slices.


## Why This Project Matters

MRI denoising aims to reduce image noise while preserving clinically relevant anatomical structure. The main challenge is improving visual quality without smoothing away important details.

This project started with a simpler convolutional autoencoder whose performance plateaued at roughly **15 dB PSNR** and **0.49 SSIM**. The pipeline was progressively improved by:

1. Replacing per-slice normalization with global normalization
2. Removing the Sigmoid output activation to avoid saturation and brightness artifacts
3. Replacing MSE with L1 loss
4. Introducing a U-Net-style architecture with skip connections

These changes substantially improved reconstruction quality.

## Model Architecture

The final network is a lightweight 2D U-Net-style autoencoder:

- Encoder:
  - Conv2D(1 → 32) + ReLU
  - Conv2D(32 → 64, stride=2) + ReLU
  - Conv2D(64 → 128, stride=2) + ReLU
- Decoder:
  - Transposed convolution for upsampling
  - Skip connections from encoder layers
  - Final Conv2D layer with **linear output**

Skip connections help preserve fine spatial information that can otherwise be lost during downsampling.

## Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input | 2D MRI slices |
| Image size | 128 × 128 |
| Loss | L1 / Mean Absolute Error |
| Optimizer | Adam |
| Learning rate | 5e-4 |
| Batch size | 8 |
| Maximum epochs | 30 |
| Early-stopping patience | 7 |
| Train/validation split | 80% / 20% |

The split is performed at the subject-pair level before individual MRI slices are assembled into the corresponding datasets.

## Evaluation

The model is evaluated using:

- **PSNR (Peak Signal-to-Noise Ratio):** measures pixel-level reconstruction quality.
- **SSIM (Structural Similarity Index):** measures preservation of structural information.
- **Visual inspection:** compares `Noisy → Denoised → Clean` slices.
- **Failure-case analysis:** identifies validation slices with PSNR below 25 dB.

### Final Results

| Metric | Validation result |
|---|---:|
| PSNR | ≈ 35.5 dB |
| SSIM | ≈ 0.98 |

The reported results show stable convergence with rare low-performing slices, mainly in low-contrast regions.

## Repository Structure

```text
mri-denoising-unet/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── mri_denoising_unet.ipynb
└── docs/
    └── project_notes.pdf
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Thierry-Celestin/mri-denoising-unet.git
cd mri-denoising-unet
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the data

The notebook expects paired noisy and clean/original MRI data organized approximately as:

```text
IXI-T2-pairs/
├── noisy/
│   ├── 1/
│   │   └── *.dcm
│   ├── 2/
│   └── ...
└── original/
    ├── 1/
    │   └── *.dcm
    ├── 2/
    └── ...
```

Update `DATA_ROOT` in the notebook so that it points to the location of your dataset.

> The MRI dataset itself is not included in this repository.

### 4. Run the notebook

The current notebook was designed for Google Colab and can use a CUDA GPU when available.

Execute the cells sequentially to:

1. Load and inspect DICOM data
2. Compute normalization statistics
3. Construct the training and validation datasets
4. Train the U-Net model
5. Evaluate PSNR and SSIM
6. Inspect difficult slices
7. Visualize denoising results

## Key Engineering Decisions

### 2D instead of 3D

The project uses 2D MRI slices to keep training computationally manageable, particularly in Google Colab. A 3D model could exploit information across neighboring slices but would require more memory and compute.

### Global normalization

Dataset-wide normalization was used instead of independently normalizing each slice. This provided a more consistent intensity scale during training.

### Linear output

The final Sigmoid activation was removed because it could saturate and introduce brightness artifacts. The model therefore performs an unconstrained linear reconstruction at its output.

### L1 loss

L1 loss was selected because it provided a robust reconstruction objective for the denoising task and helped retain image detail.

## Limitations

- Requires paired noisy and clean MRI data
- Processes slices independently and therefore does not explicitly model 3D inter-slice consistency
- Performance was measured on the provided dataset and may change under different MRI acquisition or noise distributions
- The architecture is deliberately lightweight compared with more advanced medical-image denoising models

## Future Work

Potential extensions include:

- 3D CNN or 3D U-Net architectures
- Residual learning that predicts the noise rather than the clean image directly
- Data augmentation for stronger generalization
- Diffusion-based denoising
- GAN-based reconstruction
- More rigorous evaluation across subjects, acquisition settings, and noise distributions

## Technologies

`Python` · `PyTorch` · `pydicom` · `NumPy` · `scikit-image` · `Matplotlib` · `Google Colab`

## Author

**Thierry Célestin LÉGUÉ DOHO**

Data Science & Machine Learning
