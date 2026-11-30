import os
import torch
import torch.nn as nn

from models.customnet import CustomNet
from data.dataloader import get_data_loaders


def evaluate():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load validation dataset
    _, val_loader = get_data_loaders()

    # Initialize model
    model = CustomNet().to(device)

    # Load saved weights
    checkpoint_path = "checkpoints/best_model.pth"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            "No trained model found. Run train.py first."
        )

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device)
    )

    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    correct = 0
    total = 0

    # Evaluation
    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    val_loss = running_loss / len(val_loader)
    val_accuracy = 100.0 * correct / total

    print(f"Validation Loss: {val_loss:.6f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")


if __name__ == "__main__":
    evaluate()