import token
from typing_extensions import Self
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.0):
        super(Model, self).__init__()

        self.n_layers = num_layers
        self.hidden_dim = hidden_dim


        # transformer model architecture token to vetors 
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # batch_first - edit as your data shape
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout, bidirectional=False)

        # do projection to vocab size
        # calc logits for each token in vocab
        self.fc = nn.Linear(hidden_dim, vocab_size)

    # H and C memory states for LSTM
    def forward(self, tokens: torch.Tensor, h: None, c: None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # B - batch size, L - sequence length
        B, L, = tokens.shape
        x = self.embedding(tokens)
        if h is None and c is None:
            h = torch.zeros((self.n_layers, B, self.hidden_dim), device=x.device)
            c = torch.zeros((self.n_layers, B, self.hidden_dim), device=x.device)

        x, (h, c) = self.rnn(x, (h, c))
        logits = self.fc(x)

        return logits, h, c
    

    def train_step(self, batch) -> torch.Tensor:
        token_x, token_y = batch
        logits, _, _ = self.forward(token_x) # shape logits = (B, L, vocab_size)

        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), token_y.reshape(-1), ignore_index=0)
        return loss
