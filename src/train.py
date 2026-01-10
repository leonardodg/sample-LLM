import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import TextDataset
from model import Model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def validate_model(
        model: Model,
        valid_dataloader: DataLoader,
    ) -> float:

    model.eval()
    losses = []

    for batch in valid_dataloader:
        for i in range(len(batch)):
            batch[i] = batch[i].to(device)

        loss = model.valid_step(batch)
        losses.extend(loss.detach().cpu().tolist())

    return np.mean(losses) # type: ignore


def train_model(
        model: Model,
        optimizer: torch.optim.Optimizer,
        train_dataloader: DataLoader,
        valid_dataloader: DataLoader,
        num_epochs: int = 10
    ):

    steps = 0
    best_valid = None
    valid_count = 0
    model.train()
    optimizer.zero_grad()

    for epoch in range(num_epochs):
        for batch in train_dataloader:

            for i in range(len(batch)):
                batch[i] = batch[i].to(device)

            loss = model.train_step(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            steps += 1

            if steps % 100 == 0:
                print(f"Epoch [{epoch}] step {steps}, TrainLoss: {loss.detach().cpu().item():.4f}")

            if steps % 1000 == 0:
                valid_loss = validate_model(model, valid_dataloader)
                print(f"Validation Loss after {steps} steps: {valid_loss:.4f}")

                if best_valid is None:
                    best_valid = valid_loss
                elif valid_loss < best_valid:
                    torch.save(model.state_dict(), './data/best_model.pt')
                    valid_count = 0
                else:
                    valid_count += 1

                model.train()

            if valid_count >= 3:
                print("Early stopping triggered.")
                break

        if valid_count >= 3:
            break



if __name__ == "__main__":
    MAX_LENGTH=200


    # Example usage (assuming DataLoader and Model are properly defined)
    data = pd.read_parquet('./data/base_processed.pq')
    train = data[data.split == 'train'].reset_index(drop=True)
    valid = data[data.split == 'valid'].reset_index(drop=True)

    train_dataloader = DataLoader(dataset=TextDataset(train, MAX_LENGTH), batch_size=32, shuffle=True, num_workers=4) # type: ignore
    valid_dataloader = DataLoader(dataset=TextDataset(valid, MAX_LENGTH), batch_size=32, shuffle=False, num_workers=4) # type: ignore

    model = Model(vocab_size=1465, embedding_dim=128, hidden_dim=256, num_layers=1)  # Example vocab size
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.to(device)

    train_model(
        model=model,
        optimizer=optimizer,
        train_dataloader=train_dataloader,
        valid_dataloader=valid_dataloader,
        num_epochs=3
    )
