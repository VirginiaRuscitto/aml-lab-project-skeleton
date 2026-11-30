import os
import torch
import torch.nn as nn
import torch.optim as optim
import wandb

from models.customnet import CustomNet
from data.dataloader import get_data_loaders


# Training configuration
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MOMENTUM = 0.9
NUM_EPOCHS = 10

PROJECT_NAME = "aml-lab3"


def train(epoch, model, train_loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Calculate metrics
        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100.0 * correct / total

    print(
        f"Train Epoch: {epoch} "
        f"Loss: {train_loss:.6f} "
        f"Acc: {train_accuracy:.2f}%"
    )

    return train_loss, train_accuracy


def validate(model, val_loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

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

    print(
        f"Validation Loss: {val_loss:.6f} "
        f"Acc: {val_accuracy:.2f}%"
    )

    return val_loss, val_accuracy


def main():

    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load datasets
    train_loader, val_loader = get_data_loaders(
        batch_size=BATCH_SIZE
    )

    # Initialize model, loss and optimizer
    model = CustomNet().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM
    )

    # Initialize Weights & Biases
    wandb.init(
        project=PROJECT_NAME,
        config={
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "momentum": MOMENTUM,
            "epochs": NUM_EPOCHS,
            "architecture": "CustomNet",
            "dataset": "TinyImageNet"
        }
    )

    best_acc = 0.0

    os.makedirs("checkpoints", exist_ok=True)

    # Training process
    for epoch in range(1, NUM_EPOCHS + 1):

        train_loss, train_accuracy = train(
            epoch,
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
            device
        )

        # Log metrics to Weights & Biases
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        # Save best model
        if val_accuracy > best_acc:

            best_acc = val_accuracy

            torch.save(
                model.state_dict(),
                "checkpoints/best_model.pth"
            )

    print(f"Best validation accuracy: {best_acc:.2f}%")

    wandb.finish()


if __name__ == "__main__":
    main()