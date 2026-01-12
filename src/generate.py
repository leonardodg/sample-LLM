import token
import torch

from tokenizer import Tokenizer, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN
from model import Model


device = "cuda" if torch.cuda.is_available() else "cpu"


"""Function to generate text using the trained model."""
def generate_text(model: Model, tokenizer: Tokenizer, prompt: str, temp: float = 1.0, max_length: int = 100) -> str:

    tokens = tokenizer.tokenize(prompt)
    tokens = [BOS_TOKEN] + tokens  # Add Beginning of Sequence token

    # Begin Memory
    h,c = None, None

    for _ in range(max_length):
        # Prepare input tensor
        input_tokens = torch.tensor([tokens], dtype=torch.int).to(device)

        with torch.no_grad():
            # Get model predictions
            logits, (h, c) = model(input_tokens, h, c)

        # Get the last token's logits and apply softmax to get probabilities
        next_token_logits = logits[0, -1, :] / temp  # Shape: (vocab_size,)
        probabilities = torch.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1).detach().cpu().item()

        # Append the predicted token to the sequence
        tokens.append(next_token) # type: ignore

        # Stop if End of Sequence token is generated
        if next_token == EOS_TOKEN:
            break

    # Detokenize the generated tokens to get the final text
    generated_text = tokenizer.detokenize(tokens)
    return generated_text

if __name__ == "__main__":
    # Example usage
    tokenizer = Tokenizer()
    model = Model(
        vocab_size=1465,  # +3 for special tokens
        embedding_dim=128,
        hidden_dim=256,
        num_layers=1
    )
    model.load_state_dict(torch.load('./data/best_model.pt', map_location="cpu"))
    model.to(device)
    model.eval()

    prompt = "Adorei"
    print(f"Prompt: {prompt}")

    for t in range(1, 11):
        temp = t / 10.0
        for _ in range(2):
            generated = generate_text(model, tokenizer, prompt, temp=temp)
            print(f"Generated Text: {generated} - Temp: {temp}")

