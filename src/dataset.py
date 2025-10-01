"""Dataset and DataLoader for Pokémon image captioning."""

import os
from pathlib import Path
import torch
from torchvision.io import read_image
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import spacy
import pandas as pd

spacy_tokenizer = spacy.load("en_core_web_sm")


class Vocabulary:
    """Simple vocabulary wrapper that maps tokens to ids and vice versa.

    Builds a token ↔ id mapping from a collection of text sequences with a
    frequency threshold, and provides encode/decode helpers.
    """

    def __init__(self, freq_threshold=2):
        """Initializes the vocabulary.

        Args:
            freq_threshold: Minimum frequency for a token to enter the vocab.
        """
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}
        self.freq_threshold = freq_threshold

    def tokenize(self, text):
        """Tokenizes text into lowercase spaCy tokens.

        Args:
            text: Raw input string.

        Returns:
            List[str]: Token strings.
        """
        return [t.text.lower() for t in spacy_tokenizer.tokenizer(text)]

    def make_vocabulary(self, sequences):
        """Builds the vocabulary from an iterable of text sequences.

        A token is added to the vocabulary the first time its running count
        reaches `freq_threshold`.

        Args:
            sequences: Iterable of text strings used to build the vocab.
        """
        current_idx = len(self.itos)
        freqs = {}
        for seq in sequences:
            for w in self.tokenize(seq):
                freqs[w] = freqs.get(w, 0) + 1
                if freqs[w] == self.freq_threshold:
                    self.stoi[w] = current_idx
                    self.itos[current_idx] = w
                    current_idx += 1

    def encode(self, text, add_specials=True):
        """Converts a string into a list of token ids.

        Args:
            text: Text to encode.
            add_specials: If True, wrap ids with <SOS> and <EOS>.

        Returns:
            List[int]: Encoded token ids.
        """
        ids = [
            self.stoi.get(tok, self.stoi["<UNK>"])
            for tok in self.tokenize(text)
        ]
        if add_specials:
            ids = [self.stoi["<SOS>"]] + ids + [self.stoi["<EOS>"]]
        return ids

    def decode(self, ids):
        """Converts token ids back to token strings.

        Args:
            ids: Iterable of token ids.

        Returns:
            List[str]: Decoded tokens.
        """
        return [self.itos.get(i, "<UNK>") for i in ids]

    def __len__(self):
        """Returns the vocabulary size (including special tokens)."""
        return len(self.itos)


class CustomPKMNDataset(Dataset):
    """Dataset for (image, caption, type) triples from a CSV file.

    Expected CSV columns:
        - image: filename (e.g., "772.png")
        - type: class string (e.g., "rock")
        - caption: text description

    Each __getitem__ returns:
        (image_tensor [C,H,W] float in [0,1], caption_ids LongTensor [T],
        type_id LongTensor [])
    """

    def __init__(self, img_dir, data_file, transform=None, freq_threshold=2):
        """Initializes the dataset.

        Args:
            img_dir: Directory containing the image files.
            data_file: Path to the CSV file.
            transform: Optional callable applied to the image tensor.
            freq_threshold: Frequency threshold for building the vocabulary.
        """
        self.img_dir = img_dir
        self.df = pd.read_csv(data_file)
        assert {"image", "type", "caption"}.issubset(
            self.df.columns
        ), "CSV must have columns: image,type,caption"

        # build vocab on all captions
        self.vocab = Vocabulary(freq_threshold=freq_threshold)
        self.vocab.make_vocabulary(self.df["caption"].astype(str).tolist())

        # type -> index mapping
        types = sorted(self.df["type"].astype(str).unique().tolist())
        self.type2idx = {t: i for i, t in enumerate(types)}
        self.idx2type = {i: t for t, i in self.type2idx.items()}

        self.transform = transform

    def __len__(self):
        """Returns the number of samples."""
        return len(self.df)

    def __getitem__(self, idx):
        """Loads and returns one sample.

        Args:
            idx: Row index (int).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: (image,
            caption_ids, type_id)
        """
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image"])
        img = read_image(img_path)  # CxHxW, uint8

        # optional: ensure 3 channels (some PNGs could be grayscale/4ch)
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] == 4:  # drop alpha
            img = img[:3]

        # convert to float [0,1]
        img = img.float().div(255)

        if self.transform is not None:
            img = self.transform(img)

        # text -> ids (with <SOS>/<EOS>)
        cap_ids = torch.tensor(
            self.vocab.encode(str(row["caption"]), add_specials=True),
            dtype=torch.long,
        )

        # type -> class id
        type_id = torch.tensor(
            self.type2idx[str(row["type"])], dtype=torch.long
        )

        return img, cap_ids, type_id


class PaddingCollate:
    """Custom collate function to pad caption sequences within a batch.

    Pads variable-length caption id sequences to the max length in the batch
    using the provided PAD index.
    """

    def __init__(self, pad_idx):
        """Initializes the collate with the pad index.

        Args:
            pad_idx: The integer id used for padding tokens.
        """
        self.pad_idx = pad_idx

    def __call__(self, batch):
        """Collates a list of samples into a batch with padded sequences.

        Args:
            batch: List of tuples (image, caption_ids, type_id).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - images: FloatTensor [B,C,H,W]
                - targets: LongTensor [B,T] (padded)
                - types: LongTensor [B]
        """
        imgs = torch.stack([b[0] for b in batch], dim=0)  # [B,C,H,W]
        targets = pad_sequence(
            [b[1] for b in batch], batch_first=True, padding_value=self.pad_idx
        )  # [B,T]
        types = torch.stack([b[2] for b in batch], dim=0)  # [B]
        return imgs, targets, types


def make_loader(
    img_dir: Path,
    data_file: Path,
    transform=None,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool = True,
    pin_memory: bool = True,
    freq_threshold: int = 2,
):
    """Creates a DataLoader and underlying dataset for the Pokémon captions.

    Args:
        img_dir: Directory containing the image files.
        data_file: Path to the CSV file (image,type,caption).
        transform: Optional callable applied to each image tensor.
        batch_size: Batch size for the DataLoader.
        num_workers: Number of worker processes for data loading.
        shuffle: Whether to shuffle the dataset.
        pin_memory: Whether to enable pinned memory in the DataLoader.
        freq_threshold: Frequency threshold used to build the vocabulary.

    Returns:
        Tuple[torch.utils.data.DataLoader, CustomPKMNDataset]: The loader and
        the dataset.
    """
    dataset = CustomPKMNDataset(
        img_dir, data_file, transform=transform, freq_threshold=freq_threshold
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
