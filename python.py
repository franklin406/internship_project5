from transformers import AutoTokenizer, AutoModel
import torch

class TextPreprocessor:
    def __init__(self, model_name="bert-base-uncased"):
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    def encode(self, text_list):
        """
        Tokenize and encode a list of text descriptions into embeddings.
        """
        # Tokenize
        inputs = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Use [CLS] token representation or mean pooling
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_dim]
        mean_embeddings = outputs.last_hidden_state.mean(dim=1)

        return {
            "cls_embeddings": cls_embeddings,
            "mean_embeddings": mean_embeddings,
            "tokens": inputs["input_ids"]
        }

# Example usage
if __name__ == "__main__":
    preprocessor = TextPreprocessor("bert-base-uncased")

    descriptions = [
        "A group of people playing frisbee in a park.",
        "A cat sitting on a window sill looking outside.",
        "Two buses driving down a busy city street."
    ]

    embeddings = preprocessor.encode(descriptions)

    print("CLS Embeddings shape:", embeddings["cls_embeddings"].shape)
    print("Mean Embeddings shape:", embeddings["mean_embeddings"].shape)
    print("Token IDs:", embeddings["tokens"])