import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):   
    """Convolutional neural network for MNIST digit classification."""
    def __init__(self):

        super(CNN, self).__init__()
#define the model architecture:
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)    
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)   
        self.conv2_drop = nn.Dropout2d()    # Regularization layer used to reduce overfitting
                                           
        self.fc1 = nn.Linear(320, 50)   
        self.fc2 = nn.Linear(50, 10)    
# Define the forward pass through convolutional and fully connected layers
    def forward(self, x):    
        x = F.relu(F.max_pool2d(self.conv1(x), 2))  
                                                    
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2)) 
                                                                  
## Flatten convolutional feature maps before passing them to fully connected layers
        x = x.view(-1, 320) 
        x = F.relu(self.fc1(x)) 
        x = F.dropout(x, training = self.training)  
        x = self.fc2(x)

        return F.softmax(x)   
