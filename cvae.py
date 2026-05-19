"""
Part 2: Conditional Variational Autoencoder (CVAE) on MNIST
Generates images conditioned on class label y.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ─── Hyperparameters ──────────────────────────────────────────────────────────
INPUT_DIM   = 28 * 28
NUM_CLASSES = 10
H_ENC       = 512
H_DEC       = 512
LATENT_DIM  = 20
BATCH_SIZE  = 128
EPOCHS      = 20
LR          = 1e-3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def one_hot(labels, num_classes=NUM_CLASSES):
    """Convert integer labels to one-hot vectors."""
    return F.one_hot(labels, num_classes).float()


# ─── Conditional Encoder ──────────────────────────────────────────────────────
class ConditionalEncoder(nn.Module):
    """
    Input: [x_flat | y_onehot]  (dim = INPUT_DIM + NUM_CLASSES)
    Output: mu, log_var  (dim = LATENT_DIM each)

    Conditioning on y lets the encoder produce a latent distribution
    that is aware of which digit class it is encoding.
    """
    def __init__(self, input_dim, num_classes, h_enc, latent_dim):
        super().__init__()
        self.hidden = nn.Linear(input_dim + num_classes, h_enc)
        self.fc_mu  = nn.Linear(h_enc, latent_dim)
        self.fc_lv  = nn.Linear(h_enc, latent_dim)

    def forward(self, x, y):
        xy      = torch.cat([x, y], dim=1)          # concatenate image + label
        h       = F.relu(self.hidden(xy))
        mu      = self.fc_mu(h)
        log_var = self.fc_lv(h)
        return mu, log_var


# ─── Conditional Decoder ──────────────────────────────────────────────────────
class ConditionalDecoder(nn.Module):
    """
    Input: [z | y_onehot]  (dim = LATENT_DIM + NUM_CLASSES)
    Output: x_hat  (dim = INPUT_DIM)

    Conditioning on y lets the decoder know which digit to reconstruct,
    so the latent z only needs to encode style/variation within a class.
    """
    def __init__(self, latent_dim, num_classes, h_dec, output_dim):
        super().__init__()
        self.hidden = nn.Linear(latent_dim + num_classes, h_dec)
        self.out    = nn.Linear(h_dec, output_dim)

    def forward(self, z, y):
        zy    = torch.cat([z, y], dim=1)             # concatenate latent + label
        h     = F.relu(self.hidden(zy))
        x_hat = torch.sigmoid(self.out(h))
        return x_hat


# ─── CVAE ─────────────────────────────────────────────────────────────────────
class CVAE(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, num_classes=NUM_CLASSES,
                 h_enc=H_ENC, h_dec=H_DEC, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = ConditionalEncoder(input_dim, num_classes, h_enc, latent_dim)
        self.decoder = ConditionalDecoder(latent_dim, num_classes, h_dec, input_dim)
        self.latent_dim  = latent_dim
        self.num_classes = num_classes

    def reparameterize(self, mu, log_var):
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + std * eps
        return mu

    def forward(self, x, y):
        x_flat      = x.view(x.size(0), -1)
        mu, log_var = self.encoder(x_flat, y)
        z           = self.reparameterize(mu, log_var)
        x_hat       = self.decoder(z, y)
        return x_hat, mu, log_var

    def generate(self, digit, n, device):
        """
        Generate n images of a specific digit.
        Sample z ~ N(0,I), condition decoder on one-hot(digit).
        """
        z     = torch.randn(n, self.latent_dim).to(device)
        label = torch.tensor([digit] * n).to(device)
        y     = one_hot(label, self.num_classes).to(device)
        with torch.no_grad():
            x_hat = self.decoder(z, y)
        return x_hat.view(n, 1, 28, 28)


# ─── Loss ─────────────────────────────────────────────────────────────────────
def cvae_loss(x_hat, x, mu, log_var):
    x_flat     = x.view(x.size(0), -1)
    recon_loss = F.binary_cross_entropy(x_hat, x_flat, reduction='sum') / x.size(0)
    kl_loss    = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
    return recon_loss + kl_loss, recon_loss, kl_loss


# ─── Data ─────────────────────────────────────────────────────────────────────
def get_data():
    transform    = transforms.ToTensor()
    train_set    = datasets.MNIST('./data', train=True,  download=True, transform=transform)
    test_set     = datasets.MNIST('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# ─── Training ─────────────────────────────────────────────────────────────────
def train(model, loader, optimizer):
    model.train()
    total_loss = 0
    for x, labels in loader:
        x      = x.to(DEVICE)
        y      = one_hot(labels).to(DEVICE)
        x_hat, mu, lv = model(x, y)
        loss, _, _ = cvae_loss(x_hat, x, mu, lv)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for x, labels in loader:
            x  = x.to(DEVICE)
            y  = one_hot(labels).to(DEVICE)
            x_hat, mu, lv = model(x, y)
            loss, _, _ = cvae_loss(x_hat, x, mu, lv)
            total_loss += loss.item()
    return total_loss / len(loader)


# ─── Visualisation ────────────────────────────────────────────────────────────
def show_conditional_samples(model, digits=range(10), n_per_digit=8,
                              save_path="cvae_samples.png"):
    """Generate n_per_digit samples for each requested digit."""
    fig, axes = plt.subplots(len(digits), n_per_digit,
                             figsize=(n_per_digit * 1.2, len(digits) * 1.2))

    for row, digit in enumerate(digits):
        samples = model.generate(digit, n_per_digit, DEVICE).cpu()
        for col in range(n_per_digit):
            ax = axes[row, col] if len(digits) > 1 else axes[col]
            ax.imshow(samples[col].squeeze(), cmap='gray')
            ax.axis('off')
        axes[row, 0].set_ylabel(str(digit), fontsize=12, rotation=0, labelpad=15)

    plt.suptitle("CVAE: Conditional Generation per Digit", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def show_reconstructions(model, loader, n=8, save_path="cvae_reconstructions.png"):
    model.eval()
    x, labels = next(iter(loader))
    x, labels = x[:n].to(DEVICE), labels[:n].to(DEVICE)
    y = one_hot(labels).to(DEVICE)
    with torch.no_grad():
        x_hat, _, _ = model(x, y)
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


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_loader, test_loader = get_data()

    model     = CVAE().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"Training CVAE on {DEVICE}  |  latent_dim={LATENT_DIM}")
    for epoch in range(1, EPOCHS + 1):
        tr_loss  = train(model, train_loader, optimizer)
        val_loss = evaluate(model, test_loader)
        print(f"Epoch {epoch:2d}/{EPOCHS}  train={tr_loss:.2f}  val={val_loss:.2f}")

    torch.save(model.state_dict(), "cvae.pth")

    show_reconstructions(model, test_loader)
    show_conditional_samples(model)
    print("Part 2 done.")
