import torch
from typing import Tuple
from config import ModelConfig
from pretraining.tokenization.tokenizer import (
    CharacterTokenizer,
    CharacterTokenizerWithTorch,
    SimpleBPETokenizer,
    BPETokenizer,
    SentencePieceTokenizer,
)


def bpe_simple_target_size(requested: int) -> int:
    """Vocabulary size the simple BPE tokenizer is trained to: capped at 5,000."""
    return min(requested, 5000)


def sentencepiece_target_size(requested: int) -> int:
    """Vocabulary size the SentencePiece tokenizer is trained to: capped at 10,000."""
    return min(requested, 10000)


def vocab_size_for(tokenizer_type: str, text: str, requested: int) -> int:
    """The vocabulary size TransformerDataset will end up with for this text.

    Works it out without training a tokenizer, which for bpe-simple and
    SentencePiece can take minutes, so the Pre-Training page can show the real
    parameter count as settings change.

    For bpe-simple the result assumes the text has enough distinct character
    pairs to make every merge, which holds for any realistic training text.
    """
    if tokenizer_type in ("character", "character_torch"):
        return len(set(text))
    if tokenizer_type == "bpe-simple":
        # Training starts from every distinct character, then adds merges.
        return max(len(set(text)), bpe_simple_target_size(requested))
    if tokenizer_type in ("bpe-tiktoken", "bpe"):
        return BPETokenizer().vocab_size
    if tokenizer_type == "sentencepiece":
        return sentencepiece_target_size(requested)
    raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")


class TransformerDataset:
    def __init__(
        self,
        text: str,
        cfg: ModelConfig,
        tokenizer_type: str = "character",
        train_split: float = 0.9,
    ):
        self.text = text
        self.cfg = cfg
        self.tokenizer_type = tokenizer_type
        self.train_split = train_split

        # Create tokenizer
        self._create_tokenizer()

        # Update config to match tokenizer vocab size
        self.cfg.d_vocab = self.tokenizer.vocab_size

        # Encode text to tokens
        # self.data: [total_tokens] - flattened tensor of token IDs
        self.data = self.tokenizer.encode_tensor(text)

        # Create dataset
        self.X, self.Y = self._create_sequences()

        # Split into train/val
        self.X_train, self.Y_train, self.X_val, self.Y_val = self._split_data()

    def _create_tokenizer(self):
        """Create tokenizer based on type"""
        if self.tokenizer_type == "character":
            self.tokenizer = CharacterTokenizer(self.text)
        elif self.tokenizer_type == "character_torch":
            self.tokenizer = CharacterTokenizerWithTorch(self.text)
        elif self.tokenizer_type == "bpe-simple":
            # Use a reasonable vocab size for simple BPE
            vocab_size = bpe_simple_target_size(getattr(self.cfg, 'd_vocab', 1000))
            self.tokenizer = SimpleBPETokenizer(self.text, vocab_size=vocab_size)
        elif self.tokenizer_type == "bpe-tiktoken" or self.tokenizer_type == "bpe":
            # Support "bpe" for backward compatibility with old checkpoints
            self.tokenizer = BPETokenizer(self.text)
        elif self.tokenizer_type == "sentencepiece":
            self.tokenizer = SentencePieceTokenizer(
                self.text, vocab_size=sentencepiece_target_size(self.cfg.d_vocab)
            )
        else:
            raise ValueError(f"Unknown tokenizer type: {self.tokenizer_type}")

        print(f"Using {self.tokenizer_type} tokenizer")
        print(f"Vocabulary size: {self.tokenizer.vocab_size}")

    def _create_sequences(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create (input, target) pairs where target is input shifted by 1"""
        block_size = self.cfg.n_ctx
        # self.data: [total_tokens] - flattened token sequence
        if len(self.data) <= block_size:
            raise ValueError(
                f"Text too short to create sequences: need > {block_size} tokens, got {len(self.data)}."
            )
        X = []
        Y = []
        for i in range(len(self.data) - block_size):
            # X[i]: [block_size] - input sequence
            # Y[i]: [block_size] - target sequence (shifted by 1)
            X.append(self.data[i: i + block_size])
            Y.append(self.data[i + 1: i + block_size + 1])
        # X: [num_sequences, block_size]
        # Y: [num_sequences, block_size]
        return torch.stack(X), torch.stack(Y)

    def _split_data(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split data into train and validation sets"""
        # self.X: [num_sequences, block_size]
        # self.Y: [num_sequences, block_size]
        split_idx = int(self.train_split * len(self.X))
        # X_train: [num_train_sequences, block_size]
        # Y_train: [num_train_sequences, block_size]
        X_train = self.X[:split_idx]
        Y_train = self.Y[:split_idx]
        # X_val: [num_val_sequences, block_size]
        # Y_val: [num_val_sequences, block_size]
        X_val = self.X[split_idx:]
        Y_val = self.Y[split_idx:]
        return X_train, Y_train, X_val, Y_val

    def get_train_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get training data"""
        return self.X_train, self.Y_train

    def get_val_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get validation data"""
        return self.X_val, self.Y_val

    def get_all_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get all data (train + val)"""
        return self.X, self.Y

    def print_info(self):
        """Print dataset information"""
        print(f"Total tokens: {len(self.data)}")
        print(f"Block size (sequence length): {self.cfg.n_ctx}")
        print(f"Created {len(self.X)} training sequences")
        print(f"Input shape: {self.X.shape}, Target shape: {self.Y.shape}")
        print(
            f"Train: {len(self.X_train)} sequences, Val: {len(self.X_val)} sequences"
        )
