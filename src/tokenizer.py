from calendar import c
from itertools import tee
import json
from pathlib import Path
from pyclbr import Class

# 3 tokens for special purposes are reserved.
# Beginning of Sequence Token
# End of Sequence Token
# Padding Token
PAD_TOKEN = 0
BOS_TOKEN = 1
EOS_TOKEN = 2

class Tokenizer:
    def __init__(
            self,
            tokenize_dict_path: str = './data/tokenize_dict.json',
            detokenize_dict_path: str = './data/detokenize_dict.json'
        ):
        self.tokenize_dict = json.loads(Path(tokenize_dict_path).read_text(encoding="utf8"))
        self.detokenize_dict = json.loads(Path(detokenize_dict_path).read_text(encoding="utf8"))

        # shift keys by 3 to reserve special tokens
        self.tokenize_dict = { key : value + 3 for key, value in self.tokenize_dict.items() }
        # force key and value types to int to detokenize_dict
        self.detokenize_dict = { int(key) + 3: value for key, value in self.detokenize_dict.items() }

    def tokenize(self, text: str) -> list[int]:
        tokens = []
        for char in text:
            tokens.append(self.tokenize_dict[char])
        return tokens

    def detokenize(self, tokens: list[int]) -> str:
        text = ""
        for token in tokens:
            if token not in [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]:
                text += self.detokenize_dict[token]

        return text


if __name__ == "__main__":
    tokenizer = Tokenizer()
    sample_text = "This is a sample text."
    tokens = tokenizer.tokenize(sample_text)
    print(f"Text: {sample_text}")
    print(f"Tokens: {tokens}")
    detokenized_text = tokenizer.detokenize(tokens)
    print(f"Detokenized Text: {detokenized_text}")