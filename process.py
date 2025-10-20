import torch 
import torch.nn as nn 
import torch.optim as optim 
from torch.utils.data import DataLoader 
from torchvision import datasets, transforms,models

# creating transformers 
train_transform = transforms.Compose(
    [transforms.Resize((224,224)),
     transforms.RandomHorizontalFlip(),
     transforms.RandomRotation(15),
     transforms.ToTensor(),
     transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])

    ]
)

val_transform = transforms.Compose(
    [transforms.Resize((224,224)),
     transforms.ToTensor(),
     transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])

    ]
)

train_dataset_ = datasets.ImageFolder(root="chess_pieces", transform = train_transform)
val_dataset_ = datasets.ImageFolder(root="chess_pieces", transform = val_transform)
train_size = int(0.8*len(train_dataset_))
val_size = len(train_dataset_)-train_size
train_dataset, _ = torch.utils.data.random_split(train_dataset_, [train_size,val_size],generator=torch.Generator().manual_seed(42))
_, val_dataset = torch.utils.data.random_split(val_dataset_, [train_size,val_size],generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_dataset_,batch_size= 32, shuffle = True)
val_loader = DataLoader(val_dataset_,batch_size= 32, shuffle = False)

class_names = train_dataset_.classes
print("classes:", class_names)