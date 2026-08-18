import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from model import CNN

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNN().to(device)

model.load_state_dict(
    torch.load("models/mnist_cnn.pth", map_location=device)
)

model.eval()


img = Image.open("images/my_image2.jpg").convert("L")
# Resize the image to match MNIST dimensions and convert it to a tensor
transform = transforms.Compose([
    transforms.Resize((28,28)),
    transforms.ToTensor()
])

data = transform(img)
data = data.unsqueeze(0).to(device)  # Add a batch dimension because the CNN expects batched input

output = model(data)    

prediction = output.argmax(dim=1, keepdim=True).item()  # Select the digit class with the highest model output

print(f'Prediction: {prediction}')

image = data.squeeze(0).squeeze(0).cpu().numpy()    # Remove batch/channel dimensions and convert the tensor to a NumPy array for display

plt.imshow(image, cmap='gray')
plt.show()