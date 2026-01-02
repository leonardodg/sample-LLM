import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import TextDataset
from src.model import Model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(
        model: Model,
        optimizer: torch.optim.Optimizer,
        train_dataloader: DataLoader,
        batch_size: int = 32,
        num_epochs: int = 10,
        learning_rate: float = 0.001
    ):

    steps = 0
    model.to(device)
    model.train()
    optimizer.zero_grad()

    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in train_dataloader:
            token_x, token_y = batch
            token_x = token_x.to(device)
            token_y = token_y.to(device)

            optimizer.zero_grad()
            loss = model.train_step((token_x, token_y))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")