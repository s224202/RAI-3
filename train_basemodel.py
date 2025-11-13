import torch 
import numpy
import torchvision.transforms as T
import torchvision.datasets as datasets
import torchvision.models

from ppnet.preprocess import mean, std

model = torchvision.models.resnet34(weights='IMAGENET1K_V1')
normalize = T.Normalize(mean=mean, std=std)

# all datasets
# train set
train_dataset = datasets.ImageFolder(
    "datasets/cub200/train",
    T.Compose([
        T.RandomAffine(degrees=20, shear=15),
        T.RandomPerspective(distortion_scale=0.25, p=0.25),
        T.RandomHorizontalFlip(p=0.5),
        T.Resize(size=(224, 224)),
        T.ToTensor(),
        normalize,
    ]))
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=64, shuffle=True,
    num_workers=4, pin_memory=False)

# test set
test_dataset = datasets.ImageFolder(
    "datasets/cub200/test",
    T.Compose([
        T.Resize(size=(224, 224)),
        T.ToTensor(),
        normalize,
    ]))
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=64, shuffle=False,
    num_workers=4, pin_memory=False)

model.train()
model = model.cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()
num_epochs = 300
for epoch in range(num_epochs):
    prev_loss = 10000
    for images, labels in train_loader:
        images = images.cuda()
        labels = labels.cuda()

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
    # stop early if loss flattens out
    if epoch > 10 and abs(prev_loss - loss.item()) < 1e-4:
        print("Loss has flattened out, stopping early.")
        break
    prev_loss = loss.item()



# Evaluation
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images = images.cuda()
        labels = labels.cuda()
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f'Accuracy of the model on the test images: {100 * correct / total} %')

