# Import dependencies

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# seed random number generators

torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hyper-parameters

batch_size = 128
image_width = image_height = 28
image_pixels = image_width * image_height
latent_dim = 64
lr = 0.0002

# load the mnist dataset

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
train_data = datasets.MNIST(
    root='data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(
    root='data', train=False, download=True, transform=transform)

# create dataloaders for train and test sets

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

# Neural Network Models

# Generator (1 fully connected layer + 2 de-convolutional layers)

class Generator(nn.Module):

    def __init__(self, in_dim):
        super().__init__()
        # Layer 1
        self.fc1 = nn.Linear(in_dim, 7 * 7 * 64, bias=False)
        # Layer 2
        self.bn1 = nn.BatchNorm2d(64)
        self.cvt1 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False)
        # Layer 3
        self.bn2 = nn.BatchNorm2d(32)
        self.cvt2 = nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1)
        

    def forward(self, inp):
        x = self.fc1(inp).reshape(-1, 64, 7, 7) # L1
        x = self.cvt1(F.relu(self.bn1(x))) # L2
        x = self.cvt2(F.relu(self.bn2(x))) # L3
        return torch.tanh(x)

generator = Generator(latent_dim).to(device)

# Discriminator (2 convolutional layers + 1 fully connected layer)

class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()
        # Layer 1
        self.cv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)
        # Layer 2
        self.cv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        # Layer 3
        self.fc3 = nn.Linear(64 * 7 * 7, 1)

    def forward(self, inp):
        x = F.leaky_relu(self.cv1(inp)) # L1
        x = F.leaky_relu(self.cv2(x)) # L2 
        x = self.fc3(x.reshape(x.shape[0], -1)) # L3
        return x

discriminator = Discriminator().to(device)

# Error and Optimizer

criterion = nn.BCEWithLogitsLoss()
optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

# Start Training

print("*********** Train ***********")
epochs = 20

D_err = []
G_err = []

eval_generation_epochs = [0, 1, 3, 7, 19]
eval_latent_input = torch.randn(16, latent_dim, device=device)
eval_snapshots = {}

for epoch in range(epochs):
    discriminator.train()
    generator.train()

    tr_err_D = []
    tr_err_G = []
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.to(device)
        real_labels = torch.ones(data.size(0), 1, device=device)
        fake_labels = torch.zeros(data.size(0), 1, device=device)

        # --Train Discriminator--
        discriminator.zero_grad()
        
        # Real data - Train D
        real_D = discriminator(data)
        real_loss_D = criterion(real_D, real_labels)
        real_loss_D.backward()

        # Fake - Train D
        latent_input = torch.randn(data.size(0), latent_dim, device=device)
        fake_G = generator(latent_input)
        fake_D = discriminator(fake_G.detach())
        fake_loss_D = criterion(fake_D, fake_labels)
        fake_loss_D.backward()

        tr_err_D.append(real_loss_D.item() + fake_loss_D.item())

        # Update weignts - discriminator
        optimizer_D.step()

        # --Train Generator--
        generator.zero_grad()

        # Fake - Train G
        fake_D = discriminator(fake_G)
        fake_loss_G = criterion(fake_D, real_labels)
        fake_loss_G.backward()

        # Update weignts - generator
        optimizer_G.step()

        tr_err_G.append(fake_loss_G.item())

        
    if epoch in eval_generation_epochs:
        generator.eval()
        with torch.no_grad():
            eval_generation = generator(eval_latent_input)
            eval_snapshots[epoch] = eval_generation.cpu().squeeze()


    train_err_D = sum(tr_err_D) / len(tr_err_D)
    train_err_G = sum(tr_err_G) / len(tr_err_G)
    D_err.append(train_err_D)
    G_err.append(train_err_G)

    print("Epoch:", epoch, "| Generator Train-error:", float(train_err_G),
          "| Discriminator Train-error:", float(train_err_D))

# Plot Training Error

plt.figure(figsize=(7, 3))

plt.plot(range(1, len(G_err) + 1), G_err, label='Generator loss')
plt.plot(range(1, len(D_err) + 1), D_err, label='Discriminator loss',)

plt.title('Training Error Rate per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(range(1, len(G_err) + 1, max(1, len(D_err) // 10)))
plt.legend(loc='center right')

plt.tight_layout()
plt.show()

# Plot Validation Images

epochs_saved = list(eval_snapshots.keys())
num_epochs = len(epochs_saved)
num_samples = min(8, eval_snapshots[epochs_saved[0]].shape[0])

fig, axes = plt.subplots(num_epochs, num_samples, figsize=(num_samples, num_epochs))

for row_idx, ep in enumerate(epochs_saved):
    imgs = eval_snapshots[ep]

    for col_idx in range(num_samples):
        ax = axes[row_idx, col_idx]
        img = (imgs[col_idx].cpu() + 1) / 2
        ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        
        if col_idx == 0:
            ax.set_title(f"Epoch {ep+1}",fontsize=8)

plt.suptitle("Generator Across Epochs", fontsize=12)
plt.tight_layout()
plt.show()

# Testing

print("\n*********** Test ***********")

discriminator.eval()
generator.eval()

test_errs_G = []
test_errs_D = []

with torch.no_grad():
    for i, (data, _) in enumerate(test_loader):
        data = data.to(device)
        real_labels = torch.ones(data.size(0), 1, device=device)
        fake_labels = torch.zeros(data.size(0), 1, device=device)

        # Real
        real_D = discriminator(data)
        real_loss_D = criterion(real_D, real_labels)
        
        # Fake
        latent_input = torch.randn(data.size(0), latent_dim, device=device)
        fake_G = generator(latent_input)
        fake_D = discriminator(fake_G)
        fake_loss_D = criterion(fake_D, fake_labels)
        fake_loss_G = criterion(fake_D, real_labels)

        test_errs_D.append(real_loss_D.item() + fake_loss_D.item())
        test_errs_G.append(fake_loss_G.item())

total_test_err_G = sum(test_errs_G) / len(test_errs_G)
total_test_err_D = sum(test_errs_D) / len(test_errs_D)
print("Generator Test Error: %.8f, Discriminator Test Error: %.8f" % (total_test_err_G, total_test_err_D))
