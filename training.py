import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch import nn
from model import ECGTransformer
from data import split_segment_dataset, ECGSegmentDataset
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
=
import os
import numpy as np
from glob import glob
from augmentation import add_gaussian_noise, time_stretch, amplitude_scale, random_cutout

def augment_signal(signal, methods=None):
    if methods is None:
        methods = ['noise', 'stretch', 'scale', 'cutout']
    if 'noise' in methods:
        signal = add_gaussian_noise(signal)
    if 'stretch' in methods:
        signal = time_stretch(signal)
    if 'scale' in methods:
        signal = amplitude_scale(signal)
    if 'cutout' in methods:
        signal = random_cutout(signal)
    return signal

def prepare_data(target_label="AFIB", segment_dir="/fs/scratch/PCON0003/osu10670/ECG/", train_ratio=0.7, val_ratio=0.25, test_ratio=0.05):
    # Perform stratified split by file base names
    train_bases, val_bases, _ = split_segment_dataset(segment_dir, train_ratio, val_ratio, test_ratio)

    # Create datasets and loaders
    train_dataset = ECGSegmentDataset(segment_dir, base_names=train_bases)
    val_dataset = ECGSegmentDataset(segment_dir, base_names=val_bases)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    return train_loader, val_loader


def train(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10):
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)                       # shape: (B, seq_len, input_dim)
            labels = labels.to(device).long()                # shape: (B, seq_len)

            optimizer.zero_grad()
            outputs = model(inputs)                          # shape: (B, seq_len, num_classes)
            outputs = outputs.permute(0, 2, 1)               # shape: (B, num_classes, seq_len)
            loss = criterion(outputs, labels)                # CrossEntropyLoss expects (B, C, seq_len) + (B, seq_len)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        print(f"Epoch [{epoch}/{num_epochs}]")
        print(f"Training Loss: {avg_train_loss:.4f}")

def evaluate(model, data_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).long()  # shape: (B, seq_len)
            outputs = model(inputs)            # shape: (B, seq_len, num_classes)
            outputs = outputs.permute(0, 2, 1) # shape: (B, num_classes, seq_len)

            loss = criterion(outputs, labels)
            val_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)  # shape: (B, seq_len)

            all_labels.extend(labels.cpu().numpy().flatten())
            all_preds.extend(predicted.cpu().numpy().flatten())

    avg_loss = val_loss / len(data_loader)
    accuracy = (np.array(all_preds) == np.array(all_labels)).mean()
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    print(f"Validation Loss: {avg_loss:.4f}")
    print(f"Validation Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("-" * 50)

    return avg_loss, accuracy, precision, recall, f1, cm



def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    train_loader, val_loader = prepare_data()

    # Initialize model, criterion, optimizer
    model = ECGTransformer().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # Train the model
    train(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10)

    # Final evaluation
    print("Evaluating on validation set after training:")
    val_loss, accuracy, precision, recall, f1, cm = evaluate(model, val_loader, criterion, device)
    print(f"Final Validation Loss: {val_loss:.4f}")
    print(f"Final Validation Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()
