# Import Library
import os
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import uuid

# Data loading 
data = pd.read_csv("Heart_ECG/mitbih_train.csv", header=None)
data.iloc[:, -1] = data.iloc[:, -1].astype(int)
data = data[data.iloc[:,187] == 0]
data = data.iloc[:,:-1]
# Data Information
print("===============================================================")
print("Shape of Data is:", data.shape)
print("===============================================================")

# Plotting few data point
np.random.seed(7)
random_num = np.random.randint(0, data.shape[0], size = 5)
plt.figure(figsize=(12,4))
for i in random_num:
    plt.plot(data.iloc[i,:], label = f"{i}")
plt.legend()
plt.xlabel("Timestamps")
plt.ylabel("Normalized Amplitude")
plt.title("Example Segmented ECG Waves")

# Plotting the mean and stadard deviation 1
N_Timesteps = 187
mean_signal = data.mean(axis = 0)
std_signal = data.std(axis  = 0)
x = np.arange(N_Timesteps)

plt.figure(figsize=(12,4))
plt.plot(x, mean_signal, color = "navy", label = "mean")
plt.fill_between(x, mean_signal - std_signal, mean_signal + std_signal, color = "navy", alpha = 0.2, label = "std")
plt.xlabel("Timestamp")
plt.ylabel("Amplitude")
plt.title("Mean Amplitude in ECG Signal")

# Pytorch sppedups
torch.autograd.set_detect_anomaly(False)
torch.autograd.profiler.profile(False)
torch.autograd.profiler.emit_nvtx(False)
torch.backends.cudnn.benchmark = True

# Parameter and Hyperparameters
NUM_EPOCH = 200
NOISE_DIMENSION = 50
BATCH_SIZE = 128
TRAIN_ON_GPU = True
UNIQUE_RUN_ID = str(uuid.uuid4())
PRINT_STATS_AFTER_BATCH = 100
OPTIMIZER_LR = 0.0002
OPTIMIZER_BETAS = (0.5, 0.999)
GENERATOR_OUTPUT_SIGNAL_SHAPE = 187

# Generator
class Generator(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.layers = nn.Sequential(
            # Layer 1
            nn.Linear(NOISE_DIMENSION, 64, bias = False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.25),
            # Layer 2
            nn.Linear(64, 128, bias = False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.25),
            # Layer 3
            nn.Linear(128, GENERATOR_OUTPUT_SIGNAL_SHAPE, bias = False),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.layers(x)

# Discriminator
class Discriminator(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.layers = nn.Sequential(
            # Layer 1
            nn.Linear(GENERATOR_OUTPUT_SIGNAL_SHAPE, 256),
            nn.LeakyReLU(0.25),
            # Layer 2
            nn.Linear(256, 128),
            nn.LeakyReLU(0.25),
            # Layer 3
            nn.Linear(128,64),
            nn.LeakyReLU(0.25),
            # Layer 4
            nn.Linear(64,1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.layers(x)


# Getting Cuda
def get_device():
    return (torch.device("cuda" if torch.cuda.is_available() and TRAIN_ON_GPU else "cpu"))

# Creates Directory to store output
def make_directory_for_run():
    print(f"Preparing Training run {UNIQUE_RUN_ID}")
    if not os.path.exists('./run'):
        os.mkdir("./run")
    os.mkdir(f"./run/{UNIQUE_RUN_ID}")

# Generate Noise
def generate_noise(number_of_signal = 1, noise_dim = NOISE_DIMENSION, device = None):
    return torch.randn(number_of_signal, noise_dim, device=device)

# Generate signal
def generate_signal(generator, epoch = 0, batch = 0, device = get_device()):
    signals = []
    noise = generate_noise(BATCH_SIZE, device=device)
    generator.eval()
    signals = generator(noise)

    plt.figure(figsize = (10,4))
    for i in range(5):
        signal  = signals[i]
        signal = signal.cpu().detach().numpy()

        plt.subplot(5,1,i+1)
        plt.plot(signal)
    if not os.path.exists(f"./run/{UNIQUE_RUN_ID}/signals"):
        os.makedirs(f"./run/{UNIQUE_RUN_ID}/signals", exist_ok=True)
    plt.savefig(f"./run/{UNIQUE_RUN_ID}/signals/epoch{epoch}_batch{batch}.jpg")

# Save Models
def save_models(generator, discriminator, epoch):
    torch.save(generator.state_dict(), f"./run/{UNIQUE_RUN_ID}/generator_{epoch}.pth")
    torch.save(discriminator.state_dict(), f"./run/{UNIQUE_RUN_ID}/discriminator_{epoch}.pth")

# Track Traiining Progress
def training_progress(batch, generator_loss, discriminator_loss):
    print("Loss after mini batch %d: generator %e, discriminator %e"% (batch, generator_loss, discriminator_loss))

# Data Preparation
def prepare_dataset():
    Input  = torch.tensor(data.values, dtype = torch.float32)
    dataset = TensorDataset(Input)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=torch.cuda.is_available())
    return dataloader

# Initialize Models
def initialize_models(device = get_device()):
    generator = Generator()
    discriminator = Discriminator()
    generator.to(device)
    discriminator.to(device)
    return generator, discriminator

# Loss Initialization
def initialize_loss():
    return nn.BCELoss()

# Create Optimizers
def initialize_optimizers(generator, discriminator):
    generator_optimizer = torch.optim.AdamW(generator.parameters(), lr= OPTIMIZER_LR, betas=OPTIMIZER_BETAS)
    discriminator_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=OPTIMIZER_LR, betas=OPTIMIZER_BETAS)
    return generator_optimizer, discriminator_optimizer

# Make Gradient Zeros
def efficient_zero_grad(model):
    for param in model.parameters():
        param.grad = None

# Forward and Backward Pass
def forward_and_backward(model, data, loss_function, target):
    output = model(data)
    error = loss_function(output, target)
    error.backward()
    return error.item()

# Perform a single training step
def perform_train_step(generator, discriminator, real_data, loss_function, generator_optimizer, discriminator_optimizer, device = get_device()):
    real_label, fake_label = 1.0, 0.0
    real_signals  = real_data[0].to(device)
    actual_batch_size = real_signals.size(0)
    label  = torch.full((actual_batch_size, 1), real_label, device=device)

    # Train the discrimiantor
    # For real signals
    efficient_zero_grad(discriminator)
    real_signals  = real_signals.view(real_signals.size(0), -1)
    error_real_signals = forward_and_backward(discriminator, real_signals, loss_function, label)

    # For generated signlas
    noise = generate_noise(actual_batch_size, device=device)
    generated_signals = generator(noise)
    label.fill_(fake_label)
    error_generated_signals = forward_and_backward(discriminator, generated_signals.detach(), loss_function, label)
    discriminator_optimizer.step()

    # Training the generator
    efficient_zero_grad(generator)
    label.fill_(real_label)
    error_generator  = forward_and_backward(discriminator, generated_signals, loss_function, label)
    generator_optimizer.step()

    error_discriminator = error_generator + error_generated_signals
    return error_generator, error_discriminator

# Epoch Run
def perform_epoch(dataloader, generator, discriminator, loss_function, generator_optimizer, discriminator_optimizer, epoch):
    for batch_no, real_data in enumerate(dataloader):
        generator_loss_val, discrimiantor_loss_val = perform_train_step(generator, discriminator, real_data, loss_function, generator_optimizer, discriminator_optimizer)

        if batch_no % PRINT_STATS_AFTER_BATCH == 0:
            training_progress(batch_no, generator_loss_val, discrimiantor_loss_val)
            generate_signal(generator, epoch, batch_no)
    save_models(generator, discriminator, epoch)
    torch.cuda.empty_cache()

def train_dcgan():
    make_directory_for_run()
    torch.manual_seed(7)
    dataloader = prepare_dataset()
    generator, discriminator = initialize_models()
    loss_function = initialize_loss()
    generator_optimizer, discriminator_optimizer = initialize_optimizers(generator, discriminator)

    for epoch in range(NUM_EPOCH):
        print(f"Staring Epoch: {epoch}......")
        perform_epoch(dataloader, generator, discriminator, loss_function, generator_optimizer, discriminator_optimizer, epoch)
    print(f"Finished unique run: {UNIQUE_RUN_ID}")

if __name__ == '__main__':
    train_dcgan()

