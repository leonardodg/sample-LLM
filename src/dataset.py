import pandas as pd
from sympy import limit
import torch
from torch.utils.data import Dataset


from src.tokenizer import Tokenizer, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN

class TextDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, tokenizer: Tokenizer, max_length: int = 512):
        self.dataframe = dataframe
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        text = self.dataframe.loc[idx]['text']
        tokens = self.tokenizer.tokenize(text)

        # Add BOS and EOS tokens
        tokens = [BOS_TOKEN] + tokens + [EOS_TOKEN]

        limit = self.max_length + 1  # +1 for EOS token
        length = len(tokens)

        # Pad or truncate tokens to max_length
        if length > limit:
            tokens = tokens[:self.max_length]
        else:
            diff = limit - length
            tokens += [PAD_TOKEN] + [PAD_TOKEN for _ in range(diff)]


        x = tokens[:-1]  # input tokens
        y = tokens[1:]   # target tokens

        x = torch.tensor(x, dtype=torch.int)
        y = torch.tensor(y, dtype=torch.long)

        return x, y