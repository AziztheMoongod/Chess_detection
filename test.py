import torch 
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from chess_model import ChessCNN
import os
from PIL import Image

# transforms 
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5),(0.5),(0.5))
])


# load model
model = ChessCNN(num_classes=5)
model.load_state_dict(torch.load("chess_cnn.pth"))
model.eval()
class_names = ["bishop","king","knight","pawn","rook"]
test_dir = "test_chess_pieces"

# looping through each image and predict 
for img_name in os.listdir(test_dir):
    img_path = os.path.join(test_dir,img_name)
    img = Image.open(img_path).convert("RGB")
    img.show()
    img_tensor = transform(img).unsqueeze(0)
    correct, total = 0,0
    with torch.no_grad():
        outputs = model(img_tensor)
        _,pred = torch.max(outputs,1)

        print(f"{img_name}: Predicted:{class_names[pred.item()]}")