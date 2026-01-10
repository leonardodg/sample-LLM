import pandas as pd
import torch
from torch.utils.data import Dataset


from tokenizer import Tokenizer, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN

"""Dataset class for preparing text data for model training."""
class TextDataset(Dataset):
    """
    Args:
        dataframe (pd.DataFrame): DataFrame containing the text data.
        tokenizer (Tokenizer): An instance of the Tokenizer class.
        max_length (int): Controle length of token sequences.
    """
    def __init__(self, dataframe: pd.DataFrame, max_length: int = 512):
        self.dataframe = dataframe
        self.max_length = max_length
        self.tokenizer = Tokenizer()

    """Override the __len__ method to return the number of samples in the dataset."""
    def __len__(self) -> int:
        return len(self.dataframe)

    """Override the __getitem__ method to retrieve a sample from the dataset."""
    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        text = self.dataframe.loc[idx]['text']
        tokens = self.tokenizer.tokenize(text)

        # Add BOS and EOS tokens
        tokens = [BOS_TOKEN] + tokens + [EOS_TOKEN]

        limit = self.max_length + 1  # +1 for EOS token = next token prediction

        # Truncate if too long, otherwise pad to exactly `limit` tokens
        if len(tokens) > limit:
            tokens = tokens[:limit]
        elif len(tokens) < limit:
            tokens += [PAD_TOKEN] * (limit - len(tokens))

        x = tokens[:-1]  # input tokens (length = max_length)
        y = tokens[1:]   # target tokens (length = max_length)

        # Use long tensors for token indices to be compatible with loss/indexing
        x = torch.tensor(x, dtype=torch.int)
        y = torch.tensor(y, dtype=torch.long)

        return x, y