"""src/utils/captioning_utils.py
Utility functions for image captioning models.

Includes helper functions for:
- Generating causal attention masks.
- Forwarding batches through the encoder–decoder pipeline.
- Greedy caption generation.
- Converting token sequences into readable text.
"""

from __future__ import annotations
import torch


def causal_bool_mask(T: int, device: torch.device) -> torch.Tensor:
    """Create a boolean upper-triangular mask for causal self-attention.

    This mask prevents attention to future tokens by setting the upper
    triangle to `True` (masked positions).

    Args:
        T (int): Sequence length.
        device (torch.device): Device on which to create the mask.

    Returns:
        torch.Tensor: Boolean tensor of shape `(T, T)` where `True`
        indicates positions that should be masked.
    """
    return torch.triu(
        torch.ones((T, T), dtype=torch.bool, device=device), diagonal=1
    )


def step_batch(
    images: torch.Tensor,
    captions: torch.Tensor,
    encoder: torch.nn.Module,
    projector: torch.nn.Module,
    decoder: torch.nn.Module,
    device: torch.device,
    cap_trunc_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Process a training or validation batch through the captioning pipeline.

    This function handles image encoding, feature projection, and caption
    decoding, returning model logits and shifted caption targets.

    Args:
        images (torch.Tensor): Batch of input images of shape `(B, 3, H, W)`.
        captions (torch.Tensor): Tokenized captions of shape `(B, T)`.
        encoder (torch.nn.Module): CNN encoder model for image feature extraction.
        projector (torch.nn.Module): Linear layer mapping encoder features to the decoder dimension.
        decoder (torch.nn.Module): Transformer decoder model for caption generation.
        device (torch.device): Computation device (`"cpu"` or `"cuda"`).
        cap_trunc_tokens (int | None, optional): Maximum caption length to process. Defaults to None.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            - `logits`: Decoder output tensor of shape `(T-1, B, vocab_size)`.
            - `targets`: Target tokens tensor of shape `(T-1, B)`.
    """
    if cap_trunc_tokens is not None and captions.size(1) > cap_trunc_tokens:
        captions = captions[:, :cap_trunc_tokens]

    images, captions = images.to(device), captions.to(device)

    with torch.no_grad():
        feats = encoder(images).squeeze(-1).squeeze(-1)  # [B, 512]
        img_feats = projector(feats)  # [B, d_model]

    logits = decoder(img_feats, captions)  # [T-1, B, V]
    targets = captions[:, 1:].transpose(0, 1)  # [T-1, B]
    return logits, targets


@torch.no_grad()
def greedy_generate(
    encoder: torch.nn.Module,
    projector: torch.nn.Module,
    decoder: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
    sos_idx: int,
    eos_idx: int,
    max_len: int = 50,
) -> list[int]:
    """Generate a caption for a single image using greedy decoding.

    Starts from the `<SOS>` token and iteratively selects the most probable
    next token until the `<EOS>` token is reached or `max_len` is exceeded.

    Args:
        encoder (torch.nn.Module): CNN encoder used to extract image features.
        projector (torch.nn.Module): Linear projection layer mapping features to the decoder dimension.
        decoder (torch.nn.Module): Transformer decoder used for autoregressive caption generation.
        image_tensor (torch.Tensor): Input image tensor of shape `(3, H, W)`.
        device (torch.device): Device for computation (`"cpu"` or `"cuda"`).
        sos_idx (int): Index of the start-of-sequence token.
        eos_idx (int): Index of the end-of-sequence token.
        max_len (int, optional): Maximum number of tokens to generate. Defaults to 50.

    Returns:
        list[int]: List of generated token IDs (excluding `<SOS>` and `<EOS>`).
    """
    encoder.eval()
    decoder.eval()

    # Prepare image
    img = image_tensor.unsqueeze(0).to(device)  # [1, 3, H, W]

    # Extract and project CNN features
    feats = encoder(img)
    if feats.ndim == 4:
        feats = feats.squeeze(-1).squeeze(-1)  # [1, 512]
    img_feat = projector(feats)  # [1, d_model]

    # Start decoding from <SOS>
    ys = torch.tensor([[sos_idx]], dtype=torch.long, device=device)

    for _ in range(max_len):
        logits = decoder.infer(img_feat, ys)  # [T, 1, V]
        next_token = logits[-1, 0].argmax(dim=-1, keepdim=True)
        ys = torch.cat([ys, next_token.unsqueeze(0)], dim=1)
        if next_token.item() == eos_idx:
            break

    # Remove <SOS> and stop at <EOS>
    ids = ys[0, 1:].tolist()
    if eos_idx in ids:
        ids = ids[: ids.index(eos_idx)]
    return ids


def tokens_to_text(ids: list[int], vocab: object) -> str:
    """Convert a list of token IDs into a human-readable caption.

    Args:
        ids (list[int]): List of token indices representing a caption.
        vocab: Vocabulary object with a `.decode()` method mapping IDs to words.

    Returns:
        str: Decoded caption as a space-separated string.
    """
    return " ".join(vocab.decode(ids))
