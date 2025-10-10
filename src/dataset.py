"""src/dataset.py
Dataset and DataLoader utilities for Pokémon image captioning.
"""

from __future__ import annotations
import os
from pathlib import Path
import torch
from torchvision.io import read_image
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import spacy
import pandas as pd

# Load English tokenizer from spaCy
spacy_tokenizer = spacy.load("en_core_web_sm")


class Vocabulary:
    """Vocabulary utility for mapping between tokens and numeric IDs.

    Builds a token ↔ ID mapping from text sequences using a frequency
    threshold, and provides tokenization, encoding, and decoding methods.
    """

    def __init__(self, freq_threshold: int = 2) -> None:
        """Initialize the vocabulary.

        Args:
            freq_threshold (int, optional): Minimum number of occurrences
                required for a token to be added to the vocabulary.
                Defaults to 2.
        """
        self.itos: dict[int, str] = {
            0: "<PAD>",
            1: "<SOS>",
            2: "<EOS>",
            3: "<UNK>",
        }
        self.stoi: dict[str, int] = {v: k for k, v in self.itos.items()}
        self.freq_threshold = freq_threshold

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text into lowercase tokens using spaCy.

        Args:
            text (str): Raw text input.

        Returns:
            list[str]: List of token strings.
        """
        return [t.text.lower() for t in spacy_tokenizer.tokenizer(text)]

    def make_vocabulary(self, sequences: list[str]) -> None:
        """Build the vocabulary from a list of text sequences.

        Tokens are added to the vocabulary when their frequency reaches
        the defined threshold.

        Args:
            sequences (list[str]): List of text strings used to build the vocabulary.
        """
        current_idx = len(self.itos)
        freqs: dict[str, int] = {}

        for seq in sequences:
            for w in self.tokenize(seq):
                freqs[w] = freqs.get(w, 0) + 1
                if freqs[w] == self.freq_threshold:
                    self.stoi[w] = current_idx
                    self.itos[current_idx] = w
                    current_idx += 1

    def encode(self, text: str, add_specials: bool = True) -> list[int]:
        """Convert a text string into a list of token IDs.

        Args:
            text (str): Input text to encode.
            add_specials (bool, optional): Whether to add <SOS> and <EOS>
                tokens around the sequence. Defaults to True.

        Returns:
            list[int]: Encoded token IDs.
        """
        ids = [
            self.stoi.get(tok, self.stoi["<UNK>"])
            for tok in self.tokenize(text)
        ]
        if add_specials:
            ids = [self.stoi["<SOS>"]] + ids + [self.stoi["<EOS>"]]
        return ids

    def decode(self, ids: list[int]) -> list[str]:
        """Convert a sequence of token IDs back to words.

        Args:
            ids (list[int]): Sequence of token IDs.

        Returns:
            list[str]: Corresponding list of token strings.
        """
        return [self.itos.get(i, "<UNK>") for i in ids]

    def __len__(self) -> int:
        """Return the total vocabulary size, including special tokens."""
        return len(self.itos)


class CustomPKMNDataset(Dataset):
    """Dataset for (image, caption, type) triples from a CSV file.

    Expected CSV columns:
        - **image**: filename (e.g., "772.png")
        - **type**: class string (e.g., "rock")
        - **caption**: text description

    Each sample returned by `__getitem__` is a tuple:
        `(image_tensor [C,H,W], caption_ids [T], type_id [])`
    """

    def __init__(
        self,
        img_dir: Path | str,
        data_file: Path | str,
        transform=None,
        freq_threshold: int = 2,
    ) -> None:
        """Initialize the dataset.

        Args:
            img_dir (Path | str): Directory containing Pokémon images.
            data_file (Path | str): Path to the CSV file with columns
                `image`, `type`, and `caption`.
            transform (callable, optional): Optional transform applied to each image tensor.
            freq_threshold (int, optional): Frequency threshold for vocabulary building.
                Defaults to 2.
        """
        self.img_dir = img_dir
        self.df = pd.read_csv(data_file)
        assert {"image", "type", "caption"}.issubset(
            self.df.columns
        ), "CSV must include columns: image,type,caption"

        # Build vocabulary from all captions
        self.vocab = Vocabulary(freq_threshold=freq_threshold)
        self.vocab.make_vocabulary(self.df["caption"].astype(str).tolist())

        # Create type ↔ index mappings
        types = sorted(self.df["type"].astype(str).unique().tolist())
        self.type2idx: dict[str, int] = {t: i for i, t in enumerate(types)}
        self.idx2type: dict[int, str] = {i: t for t, i in self.type2idx.items()}

        self.transform = transform

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.df)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retrieve one (image, caption, type) sample by index.

        Args:
            idx (int): Sample index.

        Returns:
            tuple:
                - `image` (`torch.Tensor`): Image tensor `[3, H, W]` with pixel values in `[0,1]`.
                - `caption_ids` (`torch.Tensor`): Encoded caption token IDs `[T]`.
                - `type_id` (`torch.Tensor`): Pokémon type ID `[]`.
        """
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image"])
        img = read_image(img_path)  # [C,H,W], uint8

        # Ensure 3 channels (some images may be grayscale or have alpha)
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] == 4:
            img = img[:3]

        img = img.float().div(255)  # Normalize to [0,1]

        if self.transform is not None:
            img = self.transform(img)

        caption_ids = torch.tensor(
            self.vocab.encode(str(row["caption"]), add_specials=True),
            dtype=torch.long,
        )

        type_id = torch.tensor(
            self.type2idx[str(row["type"])],
            dtype=torch.long,
        )

        return img, caption_ids, type_id


class PaddingCollate:
    """Collate function to pad caption sequences in a batch.

    Pads variable-length caption sequences to the same length using the
    provided pad index, and stacks images and type labels into tensors.
    """

    def __init__(self, pad_idx: int) -> None:
        """Initialize the collate function.

        Args:
            pad_idx (int): Token ID used for padding sequences.
        """
        self.pad_idx = pad_idx

    def __call__(
        self, batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collate a list of samples into a padded batch.

        Args:
            batch (list[tuple]): List of (image, caption_ids, type_id) tuples.

        Returns:
            tuple:
                - `images` (`torch.Tensor`): Batched image tensor `[B, 3, H, W]`.
                - `captions` (`torch.Tensor`): Padded caption tensor `[B, T]`.
                - `types` (`torch.Tensor`): Type ID tensor `[B]`.
        """
        imgs = torch.stack([b[0] for b in batch], dim=0)
        captions = pad_sequence(
            [b[1] for b in batch], batch_first=True, padding_value=self.pad_idx
        )
        types = torch.stack([b[2] for b in batch], dim=0)
        return imgs, captions, types


def make_loader(
    img_dir: Path,
    data_file: Path,
    transform=None,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool = True,
    pin_memory: bool = True,
    freq_threshold: int = 2,
) -> tuple[DataLoader, CustomPKMNDataset]:
    """Create a DataLoader and dataset for Pokémon image captioning.

    Args:
        img_dir (Path): Directory containing Pokémon images.
        data_file (Path): Path to the CSV file with columns (image, type, caption).
        transform (callable, optional): Optional transform applied to images.
        batch_size (int, optional): Batch size for the DataLoader. Defaults to 32.
        num_workers (int, optional): Number of parallel worker processes. Defaults to 0.
        shuffle (bool, optional): Whether to shuffle samples each epoch. Defaults to True.
        pin_memory (bool, optional): Whether to use pinned memory. Defaults to True.
        freq_threshold (int, optional): Minimum token frequency for vocabulary inclusion. Defaults to 2.

    Returns:
        tuple:
            - `loader` (`torch.utils.data.DataLoader`): DataLoader for batching samples.
            - `dataset` (`CustomPKMNDataset`): Underlying dataset instance.
    """
    dataset = CustomPKMNDataset(
        img_dir=img_dir,
        data_file=data_file,
        transform=transform,
        freq_threshold=freq_threshold,
    )
    pad_idx = dataset.vocab.stoi["<PAD>"]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=PaddingCollate(pad_idx),
    )
    return loader, dataset
