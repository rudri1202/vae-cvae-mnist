"""
Part 1: Variational Autoencoder (VAE) on MNIST
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# ─── Hyperparameters ──────────────────────────────────────────────────────────
INPUT_DIM   = 28 * 28   # MNIST images are 28x28
H_ENC       = 512       # encoder hidden size (h_e)
H_DEC       = 512       # decoder hidden size (h_d)
LATENT_DIM  = 20        # dimension of z
BATCH_SIZE  = 128
EPOCHS      = 20
LR          = 1e-3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Encoder ──────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """
    Maps input image x (flattened) → (mu, log_var) of q_phi(z|x).

    Architecture:
        x  →  Linear(INPUT_DIM, H_ENC)  →  ReLU  →  h_e
        h_e → Linear(H_ENC, LATENT_DIM) → mu
        h_e → Linear(H_ENC, LATENT_DIM) → log_var
    """
    def __init__(self, input_dim, h_enc, latent_dim):
        super().__init__()
        self.hidden = nn.Linear(input_dim, h_enc)
        self.fc_mu  = nn.Linear(h_enc, latent_dim)
        self.fc_lv  = nn.Linear(h_enc, latent_dim)   # predicts log(sigma^2)

    def forward(self, x):
        h = F.relu(self.hidden(x))
        mu      = self.fc_mu(h)
        log_var = self.fc_lv(h)
        return mu, log_var


# ─── Decoder ──────────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    """
    Maps latent vector z → reconstructed image x_hat.

    Architecture:
        z → Linear(LATENT_DIM, H_DEC) → ReLU → h_d
        h_d → Linear(H_DEC, INPUT_DIM) → Sigmoid → x_hat
    """
    def __init__(self, latent_dim, h_dec, output_dim):
        super().__init__()
        self.hidden = nn.Linear(latent_dim, h_dec)
        self.out    = nn.Linear(h_dec, output_dim)

    def forward(self, z):
        h     = F.relu(self.hidden(z))
        x_hat = torch.sigmoid(self.out(h))   # pixel values in [0,1]
        return x_hat


# ─── VAE ──────────────────────────────────────────────────────────────────────
class VAE(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, h_enc=H_ENC, h_dec=H_DEC, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = Encoder(input_dim, h_enc, latent_dim)
        self.decoder = Decoder(latent_dim, h_dec, input_dim)
        self.latent_dim = latent_dim

    def reparameterize(self, mu, log_var):
        """
        Reparameterization trick: z = mu + sigma * eps, eps ~ N(0, I)
        sigma = exp(0.5 * log_var)  because log_var = log(sigma^2)
        """
        if self.training:
            std = torch.exp(0.5 * log_var)      # sigma
            eps = torch.randn_like(std)          # eps ~ N(0, I)
            return mu + std * eps
        else:
            return mu   # use mean at test time (deterministic)

    def forward(self, x):
        x_flat  = x.view(x.size(0), -1)         # flatten: (B, 784)
        mu, lv  = self.encoder(x_flat)
        z       = self.reparameterize(mu, lv)
        x_hat   = self.decoder(z)
        return x_hat, mu, lv

    def sample(self, n, device):
        """Generate n images by sampling z ~ N(0,I) and decoding."""
        z = torch.randn(n, self.latent_dim).to(device)
        with torch.no_grad():
            x_hat = self.decoder(z)
        return x_hat.view(n, 1, 28, 28)


# ─── Loss function ────────────────────────────────────────────────────────────
def vae_loss(x_hat, x, mu, log_var):
    """
    Negative ELBO = Reconstruction Loss + KL Divergence

    Reconstruction: Binary cross-entropy (pixel-wise), summed over pixels,
                    averaged over batch.

    KL Divergence between N(mu, sigma^2) and N(0, I):
        D_KL = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    """
    x_flat = x.view(x.size(0), -1)

    # Binary cross-entropy: reduction='sum' then divide by batch size
    recon_loss = F.binary_cross_entropy(x_hat, x_flat, reduction='sum') / x.size(0)

    # KL divergence (closed form for Gaussian vs standard normal)
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)

    return recon_loss + kl_loss, recon_loss, kl_loss


# ─── Data ─────────────────────────────────────────────────────────────────────
def get_data():
    transform = transforms.ToTensor()
    train_set = datasets.MNIST('./data', train=True,  download=True, transform=transform)
    test_set  = datasets.MNIST('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# ─── Training ─────────────────────────────────────────────────────────────────
def train(model, loader, optimizer):
    model.train()
    total_loss = 0
    for x, _ in loader:
        x = x.to(DEVICE)
        x_hat, mu, lv = model(x)
        loss, _, _ = vae_loss(x_hat, x, mu, lv)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            x_hat, mu, lv = model(x)
            loss, _, _ = vae_loss(x_hat, x, mu, lv)
            total_loss += loss.item()
    return total_loss / len(loader)


# ─── Visualisation helpers ────────────────────────────────────────────────────
def show_reconstructions(model, loader, n=8, save_path="vae_reconstructions.png"):
    model.eval()
    x, _ = next(iter(loader))
    x = x[:n].to(DEVICE)
    with torch.no_grad():
        x_hat, _, _ = model(x)
    x_hat = x_hat.view(n, 1, 28, 28)

    fig, axes = plt.subplots(2, n, figsize=(n * 1.5, 3))
    for i in range(n):
        axes[0, i].imshow(x[i].cpu().squeeze(), cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(x_hat[i].cpu().squeeze(), cmap='gray')
        axes[1, i].axis('off')
    axes[0, 0].set_title('Original', loc='left')
    axes[1, 0].set_title('Reconstructed', loc='left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def show_samples(model, n=16, save_path="vae_samples.png"):
    """Sample z ~ N(0,I) and decode to generate new images."""
    samples = model.sample(n, DEVICE).cpu()
    fig, axes = plt.subplots(4, n // 4, figsize=(n // 4 * 1.5, 6))
    axes = axes.flatten()
    for i in range(n):
        axes[i].imshow(samples[i].squeeze(), cmap='gray')
        axes[i].axis('off')
    plt.suptitle("VAE Generated Samples (z ~ N(0,I))")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_loader, test_loader = get_data()

    model     = VAE().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"Training VAE on {DEVICE}  |  latent_dim={LATENT_DIM}")
    for epoch in range(1, EPOCHS + 1):
        tr_loss  = train(model, train_loader, optimizer)
        val_loss = evaluate(model, test_loader)
        print(f"Epoch {epoch:2d}/{EPOCHS}  train={tr_loss:.2f}  val={val_loss:.2f}")

    torch.save(model.state_dict(), "vae.pth")

    show_reconstructions(model, test_loader)
    show_samples(model)
    print("Part 1 done.")
