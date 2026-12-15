"""
Train PyTorch Computer Vision Model on the Kaggle Car Damage Detection Dataset
Dataset: https://www.kaggle.com/datasets/anujms/car-damage-detection
Path: data/kaggle_car_damage
"""
from __future__ import annotations

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Add backend directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vision_pipeline import DamageSeverityCNN, SEVERITY_CLASSES


def train_kaggle_model(
    data_dir: str = "data/kaggle_car_damage",
    output_weights: str = "backend/models/vision_weights.pt",
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 0.001
):
    print("=" * 65)
    print("TRAINING COMPUTER VISION MODEL ON KAGGLE CAR DAMAGE DATASET")
    print("=" * 65)
    print(f"Dataset root: {data_dir}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data Transforms
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_path = os.path.join(data_dir, "training")
    val_path = os.path.join(data_dir, "validation")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training directory not found at {train_path}")

    # Load Kaggle dataset
    train_dataset = datasets.ImageFolder(train_path, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_path, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Loaded Kaggle Classes: {train_dataset.classes}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print()

    # Initialize Model
    model = DamageSeverityCNN(num_severities=3, num_parts=11, num_damage_types=5).to(device)

    # Classification head for Kaggle damage binary/multi-class task
    damage_classifier = nn.Linear(128, 2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(list(model.parameters()) + list(damage_classifier.parameters()), lr=learning_rate)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        damage_classifier.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            sev_logits, _, _, features = model(images)
            # Use shared feature representation through classifier
            pooled = model.pool(features).view(features.size(0), -1)
            shared = model.fc_shared(model.dropout(pooled))
            logits = damage_classifier(shared)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = (correct / total) * 100.0

        # Validation
        model.eval()
        damage_classifier.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                _, _, _, features = model(images)
                pooled = model.pool(features).view(features.size(0), -1)
                shared = model.fc_shared(pooled)
                logits = damage_classifier(shared)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = (val_correct / val_total) * 100.0
        print(f"Epoch [{epoch}/{epochs}] - Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    total_time = time.time() - start_time
    print()
    print(f"Training completed in: {total_time:.2f} seconds")
    print(f"Final Validation Accuracy on Kaggle Dataset: {val_acc:.2f}%")

    # Save weights
    os.makedirs(os.path.dirname(output_weights), exist_ok=True)
    torch.save(model.state_dict(), output_weights)
    print(f"Model weights successfully saved to: {output_weights}")
    print("=" * 65)

    return {"val_accuracy": val_acc, "weights_path": output_weights}


if __name__ == "__main__":
    train_kaggle_model()
