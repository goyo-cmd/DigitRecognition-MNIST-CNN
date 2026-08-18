import torch
import torch.nn as nn
import torch.optim as optim
import os
import matplotlib.pyplot as plt

from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

from model import CNN


train_data = datasets.MNIST(
    root = 'data',
    train = True,
    transform = ToTensor(),
    download = True 
)
test_data = datasets.MNIST(
    root = 'data',
    train = False,
    transform = ToTensor(),
    download = True
)

# Create DataLoaders for batching and shuffling the MNIST datasets
loaders = {
    'train': DataLoader(train_data,
                        batch_size = 100,
                        shuffle = True,
                        num_workers = 1),
                        
    'test': DataLoader(test_data,
                        batch_size = 100,
                        shuffle = True,
                        num_workers = 1),
}

# Use GPU acceleration when CUDA is available 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNN().to(device)    # Move model to the selected device

optimizer = optim.Adam(model.parameters(), lr = 0.001)

loss_fn = nn.CrossEntropyLoss() 
#Define the training process:
def train(epoch):      
    model.train()      
    for batch_idx, (data, target) in enumerate(loaders['train']):   #iterate over every batch of the training data. 
        data, target = data.to(device), target.to(device)   
        optimizer.zero_grad()   # Clear gradients from the previous batch
        output = model(data)   # Generate predictions for the current batch
        loss = loss_fn(output, target)  #  compare predictions with true labels
        loss.backward() # compute gradient through backpropogation
        optimizer.step()    # Update model parameters using the computed gradients
        # Log training progress every 20 batches
        if batch_idx % 20 == 0: 

            print(f'Train Epoch: {epoch} [{batch_idx * len(data)} / {len(loaders["train"].dataset)} ({100. * batch_idx / len(loaders["train"]):.0f}%)]\t {loss.item():.6f}')

#define the testing process:
def test():
    model.eval()   # Set model to evaluation mode

    test_loss = 0
    correct = 0
 #disable gradient calcs during inference
    with torch.no_grad():  
        for data, target in loaders["test"]:
            data, target = data.to(device), target.to(device)
            output = model(data)    
            test_loss += loss_fn(output, target).item() * data.size(0)
            
            # Select the class with the highest model output
            pred = output.argmax(dim = 1, keepdim = True)   
            # Count predictions that match the true labels
            correct += pred.eq(target.view_as(pred)).sum().item()   

    test_loss /= len(loaders['test'].dataset)
    accuracy = 100. * correct / len(loaders["test"].dataset)
    print(
    f'\nTest set: Average loss: {test_loss:.4f}, '
    f'Accuracy: {correct}/{len(loaders["test"].dataset)} '
    f'({accuracy:.2f}%)\n'
)
    return test_loss, accuracy
#Start the training
if __name__ == '__main__': #Protect program entry point
    print("Starting training...")
     # Store test metrics from each epoch for plotting
    test_losses = []
    test_accuracies = []

    for epoch in range(1, 11):
        train(epoch)

        test_loss, accuracy = test()

        test_losses.append(test_loss)
        test_accuracies.append(accuracy)

    print("Training finished.")

#store the trained weights
    
    torch.save(model.state_dict(), "models/mnist_cnn.pth")
    print("Model saved. ")

    epochs = range(1, 11)

    # Plot test accuracy across training epochs
    plt.figure()
    plt.plot(epochs, test_accuracies, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy (%)')
    plt.title('MNIST CNN Test Accuracy')
    plt.grid(True)
    plt.savefig('images/test_accuracy.png')
    plt.close()

    # Plot test loss across training epochs
    plt.figure()
    plt.plot(epochs, test_losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Average Test Loss')
    plt.title('MNIST CNN Test Loss')
    plt.grid(True)
    plt.savefig('images/test_loss.png')
    plt.close()