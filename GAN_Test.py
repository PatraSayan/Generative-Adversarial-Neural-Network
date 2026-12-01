# Library Used
import os
import torch
from torch import nn
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import uuid

# Configurable Variables
NUM_EPOCH = 50                                                          # Training Loop
NOISE_DIMENTION = 50                                                    # The size of noise get by the generator
BATCH_SIZE = 128                                                        # Nubber of image processed in one batch
TRAIN_ON_GPU = True                                                     # Involve GPU during training
UNIQUE_RUN_ID  = str(uuid.uuid4())                                      # create unique run id to store unique epoch genearted results
PRINT_STATS_AFTER_BATCH = 50                                            # Trainign statistics would be displayed after 50 batches
OPTIMIZER_LR = 0.0002                                                   # Hyperparameter -- Learning rate
OPTIMIZER_BETAS = (0.5, 0.999)                                          # Control the Adam -- first order gradient and aquared gradient
GENERATOR_OUTPUT_IMAGE_SHAPE  = 28 *28 *1                               # Generator output image size

# PyTorch speedups
torch.autograd.set_detect_anomaly(False)                                # Usweful for debugging as it track NaN values
torch.autograd.profiler.profile(False)                                  # Profiler helps to analyze performance of operation
torch.autograd.profiler.emit_nvtx(False)                                # Used for GPU performance analysis
torch.backends.cudnn.benchmark = True                                   # allow cuDNN to benchmark operations

# Building the Generator
class Generator(nn.Module):                                             # Generator class
    def __init__(self, ):                                               # Initialize the generator
        super().__init__()                                              # initialize the nn.Module
        self.layers = nn.Sequential(                                    # combine multiple operation sequentially
            # First upsampling 
            nn.Linear(NOISE_DIMENTION, 128, bias = False),              # take noise and make it 128 neuron
            nn.BatchNorm1d(128, 0.8),                                   # Perform batch normalization
            nn.LeakyReLU(0.25),                                         # Activate the leaky relu actiavtion
            # Second upsampling 
            nn.Linear(128, 256, bias = False),                          # 128 neuron to 256 neuron
            nn.BatchNorm1d(256, 0.8),                                   # batch normalization
            nn.LeakyReLU(0.25),                                         # leakyrelu activation
            # Third upsampling
            nn.Linear(256,512, bias=False),                             # 256 to 512 neuron
            nn.BatchNorm1d(512, 0.8),                                   # normalization
            nn.LeakyReLU(0.25),                                         # leaky relu activation

            nn.Linear(512, GENERATOR_OUTPUT_IMAGE_SHAPE, bias=False),   # Original image set output
            nn.Tanh()                                                   # Tanh activation
        )

    def forward(self, x):                                               # use on input x
        return self.layers(x)                                           # give output

# Building the Discriminator
class Discriminator(nn.Module):                                         # Discriminator class
    def __init__(self):                                                 # initialize the discriminator
        super().__init__()                                              # initialize the nn. Module
        self.layers = nn.Sequential(                                    # Sequential stacking of neuron
            nn.Linear(GENERATOR_OUTPUT_IMAGE_SHAPE, 1024),              # Take image feature and input in 1024 neuron
            nn.LeakyReLU(0.25),                                         # leaky relu activation
            nn.Linear(1024, 512),                                       # 1024 to 512 neuron
            nn.LeakyReLU(0.25),                                         # leaky relu activation
            nn.Linear(512, 256),                                        # 512 to 256 neuron
            nn.LeakyReLU(0.25),                                         # leaky relu activation
            nn.Linear(256, 1),                                          # 256 neuron to binary classification 1 ==> P(fake) = 1 - P(real) # thats why only one class output
            nn.Sigmoid()                                                # convert the output between 0 or 1
        )

    def forward(self, x):                                               # use on input x
        return self.layers(x)                                           # return output

# Getting Cuda
def get_device():
    return(torch.device("cuda" if torch.cuda.is_available() and TRAIN_ON_GPU else "cpu"))

# Creates Directory to store output
def make_directory_for_run():
    print(f"Preparing training run {UNIQUE_RUN_ID}")
    if not os.path.exists('./runs'):
        os.mkdir('./runs')
    os.mkdir(f'./runs/{UNIQUE_RUN_ID}')

#  create noise profile
# Number of image = how many image profile to generate
# noise dimension, from what size to start
def generate_noise(number_of_images = 1, noise_dimension = NOISE_DIMENTION, device = None):
    return torch.randn(number_of_images, noise_dimension, device=device)

# create image from the generator output
def generate_image(generator, epoch = 0, batch = 0, device = get_device()):
    images = []                                                                 # empty list of image
    noise = generate_noise(BATCH_SIZE, device = device)                         # genarate batch size noise profile
    generator.eval()                                                            # generator model in evaluation phase
    images = generator(noise)                                                   # the generator take noise and give image output
    plt.figure(figsize=(10,10))                                                 # make a 10 x 10 image
    for i in range(16):                                                         # for 1 to 16
        image = images[i]                                                       # take image
        image = image.cpu().detach().numpy()                                    # move to cpu and detach from computational graph and make numpy array
        image = np.reshape(image, (28, 28))                                     # reshape 28 x 28

        plt.subplot(4,4,i+1)                                                    # make subplot
        plt.imshow(image, cmap = 'gray')                                        # plot as heatmap
        plt.axis('off')                                                         # no x or y axis visible
    if not os.path.exists(f'./runs/{UNIQUE_RUN_ID}/images'):
        os.makedirs(f'./runs/{UNIQUE_RUN_ID}/images', exist_ok=True)
    plt.savefig(f'./runs/{UNIQUE_RUN_ID}/images/epoch{epoch}_batch{batch}.jpg') # save the file in Unique id folder


# save mosels
def save_models(generator, discriminator, epoch):
    torch.save(generator.state_dict(),f'./runs/{UNIQUE_RUN_ID}/generator_{epoch}.pth')           # save the generator weights
    torch.save(discriminator.state_dict(),f'./runs/{UNIQUE_RUN_ID}/discriminator_{epoch}.pth')   # save the discriminator weights

# track training progress
def print_training_progress(batch, generator_loss, discriminator_loss):     
    print('Loss after mini-batch %5d: generator %e, discriminator %e' % (batch, generator_loss, discriminator_loss))    # print the training progress

# Preparing for MNIST Dataset 
def prepare_dataset():
    dataset = MNIST(os.getcwd(), download=True, train  = True, transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,)) # Dataset preparation
    ]))

    trainloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True) # Datasets in batch preparation for training
    return trainloader

# Initialize model
def initialize_models(device =  get_device()):
    generator = Generator()                                     # initilize the model gnerator
    discriminator = Discriminator()                             # initialize the model discriminator

    generator.to(device)                                        # ship the generator to gpu
    discriminator.to(device)                                    # ship the discriminator to gpu
    return generator, discriminator                             # give output of model

# Loss initialization
def initialize_loss():
    return nn.BCELoss()                                         # Binary Cross entropy loss

# Create Optimizers
def initialize_optimizers(generator, discriminator):                                                                       # Optmizer Creation
    generator_optimizer = torch.optim.AdamW(generator.parameters(), lr  =OPTIMIZER_LR, betas=OPTIMIZER_BETAS)              # Gnerator Optimizer
    discriminator_optimizers = torch.optim.AdamW(discriminator.parameters(), lr = OPTIMIZER_LR, betas=OPTIMIZER_BETAS)     # Discriminator optimizer
    return generator_optimizer, discriminator_optimizers                                                                   # Return the optimizers

# Makes garadient zero
def efficient_zero_grad(model):                                 # Reset the gradient in model
    for param in model.parameters():                            # return all trainable parameters
        param.grad = None                                       # Remove the ecxisting gradient

# Forward and bakward pass
def forward_and_backward(model, data, loss_function, targets):
    outputs = model(data)                                       # gives the model output
    error = loss_function(outputs, targets)                     # calculate the loss of the model
    error.backward()                                            # perform gradient using automatic diffferentiation
    return error.item()                                         # give the loss value --.item make tensor into a number


# Train Step 
def perform_train_step(generator, discriminator, real_data, loss_function, generator_optimizer, discriminator_optimizer, device = get_device()):

    '''Perform a Single Training step'''
    real_label, fake_label = 1.0, 0.0                                       # assiging value for real and fake
    real_images  = real_data[0].to(device)                                  # took image and move to gpu as the shape (image, label)
    actual_batch_size = real_images.size(0)                                 # return number of image in current batch
    label = torch.full((actual_batch_size, 1), real_label, device=device)   # create real label for all the image

    # Training the discriminator
    efficient_zero_grad(discriminator)

    real_images = real_images.view(real_images.size(0), -1)                                     # make the whole batch as (batch, features)
    error_real_images = forward_and_backward(discriminator, real_images, loss_function, label)  # perform forward + backward pass

    # Forward + backward on generated image
    noise = generate_noise(actual_batch_size, device = device)                                                      # Noise creation
    generated_images = generator(noise)                                                                             # generate output of noise
    label.fill_(fake_label)                                                                                         # fake label on fake
    error_generated_images  = forward_and_backward(discriminator, generated_images.detach(), loss_function, label)  # perform forward + backward pass
    discriminator_optimizer.step()                                                                                  # Update the weights of discriminator

    # Training the generator
    efficient_zero_grad(generator)                                                                                  # Reset generator gradient
    label.fill_(real_label)                                                                                         # Change all label to 1 as we want to make the discriminator classify the images as real
    error_generator = forward_and_backward(discriminator, generated_images, loss_function, label)                   # Calculate loss using discriminator to see how isciminator distinguish it
    generator_optimizer.step()                                                                                      # Update generator weights
    error_discriminator = error_real_images + error_generated_images                                                # Total loss of discriminator - it take real image as well as fake image classification loss together
    return error_generator, error_discriminator                                                                     # Return the error of generator and discriminator

# Epoch Run
def perform_epoch(dataloader, generator, discriminator, loss_function, generator_optimizer, discriminator_optimizer, epoch):
    for batch_no, real_data in enumerate(dataloader, 0):
        generator_loss_val, discriminator_loss_val = perform_train_step(generator, discriminator, real_data, loss_function, generator_optimizer, discriminator_optimizer)

        if batch_no%PRINT_STATS_AFTER_BATCH == 0:
            print_training_progress(batch_no, generator_loss_val, discriminator_loss_val)
            generate_image(generator, epoch, batch_no)

    save_models(generator, discriminator, epoch)
    torch.cuda.empty_cache()

# Training Start
def train_dcgan():
    make_directory_for_run()
    # Make directory for unique run
    torch.manual_seed(7)
    dataloader = prepare_dataset()
    generator, discriminator = initialize_models()
    loss_function = initialize_loss()
    generator_optimizer, discriminator_optimizer = initialize_optimizers(generator, discriminator)

    for epoch in range(NUM_EPOCH):
        print(f"Starting Epoch: {epoch}......")
        perform_epoch(dataloader, generator, discriminator, loss_function, generator_optimizer, discriminator_optimizer, epoch)

    print(f"Finished unique run: {UNIQUE_RUN_ID}")


if __name__ == '__main__':
    train_dcgan()

































