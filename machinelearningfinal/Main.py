import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
from torchmetrics.classification import MulticlassF1Score

import matplotlib.pyplot as plt # For data viz
import pandas as pd
import numpy as np
import sys
from tqdm import tqdm
from PIL import Image
from glob import glob

print('Running')

class PlayingCardDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data = ImageFolder(data_dir, transform=transform)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    @property
    def classes(self):
        return self.data.classes
        
class SimpleCardClassifer(nn.Module):
    def __init__(self, num_classes=53):
        super(SimpleCardClassifer, self).__init__()
        # Where we define all the parts of the model
        self.base_model = timm.create_model('efficientnet_b0')
        self.features = nn.Sequential(*list(self.base_model.children())[:-1])

        enet_out_size = 1280
        # Make a classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(enet_out_size, num_classes)
        )
    
    def forward(self, x):
        # Connect these parts and return the output
        x = self.features(x)
        output = self.classifier(x)
        return output

#For displaying image on individual prediction review, as images get transformed for the model
#Yes the name is misleading.
def preprocess_image(image_path, transform):
    image = Image.open(image_path).convert("RGB")
    return image, transform(image).unsqueeze(0)

# Predict using the model for testing
def predict(model, image_tensor, device):
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    return probabilities.cpu().numpy().flatten()

# Visualization of individual prediction
def visualize_predictions(original_image, probabilities, class_names):
    fig, axarr = plt.subplots(1, 2, figsize=(14, 7))
    
    # Display image
    axarr[0].imshow(original_image)
    axarr[0].axis("off")
    
    # Display predictions
    axarr[1].barh(class_names, probabilities)
    axarr[1].set_xlabel("Probability")
    axarr[1].set_title("Class Predictions")
    axarr[1].set_xlim(0, 1)

    plt.tight_layout()
    plt.show()
    
Data_dir= r'C:\Users\awbur\MLFinal\data\raw\train'


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = SimpleCardClassifer(num_classes=53)
model.to(device)

#loss function
criterion = nn.CrossEntropyLoss()
#optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)


train_folder = r'C:\Users\awbur\MLFinal\data\raw\train'
valid_folder = r'C:\Users\awbur\MLFinal\data\raw\valid'
test_folder = r'C:\Users\awbur\MLFinal\data\raw\test'

train_dataset = PlayingCardDataset(train_folder, transform=transform)
val_dataset = PlayingCardDataset(valid_folder, transform=transform)
test_dataset = PlayingCardDataset(test_folder, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, drop_last = True)


num_epochs = int(input('Number of Epochs:'))
train_losses, val_losses, accuracyOT, f1OT = [], [], [], []
f1_metric = MulticlassF1Score(num_classes=53, average="macro")

for epoch in range(num_epochs):
    # Training phase
	model.train()
	running_loss = 0.0
	for images, labels in tqdm(train_loader, desc='Training loop'):
		# Move inputs and labels to the device
		images, labels = images.to(device), labels.to(device)
        
		optimizer.zero_grad()
		outputs = model(images)
		loss = criterion(outputs, labels)
		loss.backward()
		optimizer.step()
		running_loss += loss.item() * labels.size(0)
	train_loss = running_loss / len(train_loader.dataset)
	train_losses.append(train_loss)
    
    # Validation phase
	model.eval()
	running_loss = 0.0
	correct = 0
	total = 0
	with torch.no_grad():
		for images, labels in tqdm(val_loader, desc='Validation loop'):
			# Move inputs and labels to the device
			images, labels = images.to(device), labels.to(device)
         
			outputs = model(images)
			loss = criterion(outputs, labels)
			predicted = torch.argmax(outputs, dim=1)
			running_loss += loss.item() * labels.size(0)
			total += labels.size(0)
			correct += (predicted == labels).sum().item()
			f1_metric.update(outputs, labels)
	val_loss = running_loss / len(val_loader.dataset)
	val_losses.append(val_loss)
	accuracy = 100 * correct / total
	accuracyOT.append(accuracy)
	f1_score = f1_metric.compute()
	f1OT.append(f1_score)
	f1_metric.reset()
    
   
	#Berry glad there are so many modules that do this for me
	#I suppose thats what happens when the CEOs are convinced they'll make infinite money
 
	print(f"Epoch {epoch+1}/{num_epochs} - Train loss: {train_loss}, Validation loss: {val_loss} - Accuracy: {accuracy:.2f}% ")
    
    
if num_epochs != 0:
	plt.plot(train_losses, label='Training loss')
	plt.plot(val_losses, label='Validation loss')
	plt.legend()
	plt.title("Loss over epochs")
	plt.show()

	plt.plot(accuracyOT, label='Accuracy')
	plt.legend()
	plt.title("Accuracy over epochs")
	plt.show()


	fig, ax = f1_metric.plot(f1OT)
	ax.set_title("Testing F1 Score over Epochs")
	ax.set_xlabel("Epoch")
	plt.show()

numtest = int(input('Number of indvidual tests:'))

test_images = glob(r'C:\Users\awbur\MLFinal\data\raw\test\*\*')
test_examples = np.random.choice(test_images, numtest)

#Using that test set! Displays an image and then makes a prediction on it. The user can see its predictions and the image.
for example in test_examples:
    original_image, image_tensor = preprocess_image(example, transform)
    probabilities = predict(model, image_tensor, device)

    class_names = test_dataset.classes 
    visualize_predictions(original_image, probabilities, class_names)


#Test run at the end
model.eval()

correct = 0
total = 0
with torch.no_grad():
	for images, labels in tqdm(test_loader, desc='Final Test'):
			# Move inputs and labels to the device
			images, labels = images.to(device), labels.to(device)
         
			outputs = model(images)
			predicted = torch.argmax(outputs, dim=1)
			total += labels.size(0)
			correct += (predicted == labels).sum().item()
			f1_metric.update(outputs, labels)
	accuracy = 100 * correct / total
	f1_score = f1_metric.compute()
	f1_metric.reset()
	print(f"FINAL RESULTS(on the test set) || Accuracy: {accuracy:.2f}% -  F1: {f1_score}")
