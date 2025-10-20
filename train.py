import torch 
import torch.nn as nn 
import torch.optim as optim 
from torch.utils.data import DataLoader 
from torchvision import datasets, transforms,models
from chess_model import ChessCNN
from process import class_names,train_loader,val_loader
import matplotlib.pyplot as plt 
import numpy as np


device = torch.device("cpu")
model = ChessCNN(num_classes = len(class_names)).to(device)

#define loss function adam optimizer 
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr = 0.001)

#training loop 
num_epoch = 5
for epoch in range(num_epoch):
    model.train() 
    running_loss, correct,total = 0.0,0,0

    for images, labels in train_loader:
        images,labels = images.to(device), labels.to(device)

        # forwad 
        outputs = model(images)
        loss = criterion(outputs,labels)

        #Backwrad
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _,predicted = torch.max(outputs,1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        train_loss = running_loss/len(train_loader)
        train_acc = 100*correct/total
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images,labels in val_loader:
                images, labels = images.to(device),labels.to(device)
                outputs = model(images)
                loss = criterion(outputs,labels)

                val_loss += loss.item()
                _,predicted = torch.max(outputs,1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                val_loss = val_loss/len(val_loader)
                val_acc = 100* val_correct/val_total
                print(f"Epoch[{epoch+1}/{num_epoch}]")
                print(f"Train loss:{train_loss:4f}") 
                print(f"val loss: {val_loss:4f} | val Acc: {val_acc:2f}%")
torch.save(model.state_dict(),"chess_cnn.pth")
print("model trained")
        
