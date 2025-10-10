"""src/utils/inference_utils.py
Utility functions for loading pretrained models and running inference.

Includes helper functions for:
- Downloading models from Hugging Face Hub
- Loading the classifier, encoder, and captioning models
- Generating Pokémon type predictions and image captions
"""

from __future__ import annotations
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

from src.models.classifier import PokemonTypeClassifier
from src.models.captioner import CaptionTransformer
from src.utils.captioning_utils import greedy_generate, tokens_to_text


def load_models(
    hf_username: str,
    device: torch.device,
    classifier_repo: str | None = None,
    caption_repo: str | None = None,
) -> tuple[
    PokemonTypeClassifier,
    nn.Module,
    nn.Linear,
    CaptionTransformer,
    dict,
    object | None,
    dict[int, str] | None,
]:
    """Load all pretrained models and assets from the Hugging Face Hub.

    Downloads and loads the Pokémon type classifier, image captioner,
    vocabulary, and label mappings for inference.

    Args:
        hf_username (str): Your Hugging Face username or organization name.
        device (torch.device): Device to load models on (`"cpu"` or `"cuda"`).
        classifier_repo (str | None, optional): Repository ID for the classifier checkpoint.
            Defaults to `"{hf_username}/pokemon-type-classifier"`.
        caption_repo (str | None, optional): Repository ID for the captioner checkpoint.
            Defaults to `"{hf_username}/pokemon-image-captioner"`.

    Returns:
        tuple:
            - **classifier** (`PokemonTypeClassifier`): Trained Pokémon type classifier.
            - **encoder** (`nn.Module`): CNN encoder extracted from the classifier (frozen).
            - **encoder_projector** (`nn.Linear`): Linear projection layer mapping image features.
            - **decoder** (`CaptionTransformer`): Transformer-based caption generator.
            - **ckpt** (`dict`): Loaded captioner checkpoint dictionary.
            - **vocab** (`object | None`): Vocabulary object with `.decode()` method, if available.
            - **idx2type** (`dict[int, str] | None`): Mapping from class indices to Pokémon type names.
    """
    classifier_repo = (
        classifier_repo or f"{hf_username}/pokemon-type-classifier"
    )
    caption_repo = caption_repo or f"{hf_username}/pokemon-image-captioner"

    # ------------------------------------------------------------------
    # 1) Load classifier checkpoint (may include type2idx mapping)
    # ------------------------------------------------------------------
    classifier_path = hf_hub_download(
        repo_id=classifier_repo, filename="pokemon-type-classifier.pth"
    )
    cls_ckpt = torch.load(classifier_path, map_location=device)

    if isinstance(cls_ckpt, dict) and "model_state" in cls_ckpt:
        classifier = PokemonTypeClassifier(
            num_classes=len(cls_ckpt["type2idx"])
        )
        classifier.load_state_dict(cls_ckpt["model_state"])
        type2idx = cls_ckpt.get("type2idx", {})
    else:
        # Backward compatibility for older checkpoints
        classifier = PokemonTypeClassifier()
        classifier.load_state_dict(cls_ckpt)
        type2idx = {}

    classifier.eval().to(device)

    # Build reverse mapping
    idx2type = {v: k for k, v in type2idx.items()} if type2idx else None
    if idx2type:
        print(f"✅ Loaded {len(idx2type)} Pokémon type labels.")
    else:
        print("⚠️ No type2idx mapping found — will display numeric type IDs.")

    # ------------------------------------------------------------------
    # 2) Load captioning model checkpoint
    # ------------------------------------------------------------------
    caption_ckpt = hf_hub_download(
        repo_id=caption_repo, filename="pokemon-captioner.pth"
    )
    ckpt = torch.load(caption_ckpt, map_location=device)

    # ------------------------------------------------------------------
    # 3) Reuse encoder from classifier (frozen)
    # ------------------------------------------------------------------
    encoder = classifier.get_encoder().to(device)
    for p in encoder.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------
    # 4) Linear projection (512 → d_model)
    # ------------------------------------------------------------------
    encoder_projector = nn.Linear(512, ckpt["d_model"]).to(device)
    encoder_projector.load_state_dict(ckpt["encoder_projector"])

    # ------------------------------------------------------------------
    # 5) Transformer decoder for caption generation
    # ------------------------------------------------------------------
    decoder = CaptionTransformer(
        vocab_size=ckpt["vocab_size"],
        d_model=ckpt["d_model"],
        nhead=4,
        num_layers=1,
        ffn_dim=512,
        dropout=0.4,
        pad_idx=ckpt["pad_idx"],
        sos_idx=ckpt["sos_idx"],
        eos_idx=ckpt["eos_idx"],
        unk_idx=ckpt.get("unk_idx", ckpt["pad_idx"]),
        word_dropout_p=0.0,
        cap_trunc_tokens=None,
    ).to(device)
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()

    # ------------------------------------------------------------------
    # 6) Rebuild vocabulary (if saved in checkpoint)
    # ------------------------------------------------------------------
    vocab = None
    if "itos" in ckpt:
        itos_data = ckpt["itos"]
        if isinstance(itos_data, dict):
            itos_list = [itos_data[i] for i in range(len(itos_data))]
        else:
            itos_list = itos_data

        class DummyVocab:
            """Simple vocabulary wrapper supporting only decoding."""

            def __init__(self, itos: list[str]) -> None:
                self.itos = itos

            def decode(self, ids: list[int]) -> list[str]:
                """Convert token IDs into a list of tokens. Raises IndexError for invalid IDs."""
                return [self.itos[i] if 0 <= i < len(self.itos) else self._raise_invalid_id(i) for i in ids]

            def _raise_invalid_id(self, i: int):
                raise IndexError(f"Token ID {i} is out of bounds for vocabulary of size {len(self.itos)}")
        vocab = DummyVocab(itos_list)
        print(f"✅ Vocab reconstructed ({len(vocab.itos)} tokens).")
    else:
        print(
            "⚠️ No vocab found in captioner checkpoint — output will show token IDs."
        )

    return (
        classifier,
        encoder,
        encoder_projector,
        decoder,
        ckpt,
        vocab,
        idx2type,
    )


# -------------------------------------------------------------------------
#  PREDICTION HELPERS
# -------------------------------------------------------------------------
@torch.no_grad()
def predict_pokemon_type(
    classifier: PokemonTypeClassifier,
    image_tensor: torch.Tensor,
    device: torch.device,
    idx2type: dict[int, str] | None = None,
) -> tuple[str, float]:
    """Predict a Pokémon’s type from an input image.

    Args:
        classifier (PokemonTypeClassifier): Trained classifier model.
        image_tensor (torch.Tensor): Preprocessed image tensor of shape `(1, 3, 224, 224)`.
        device (torch.device): Computation device (`"cpu"` or `"cuda"`).
        idx2type (dict[int, str] | None, optional): Optional mapping from class IDs to type names.

    Returns:
        tuple[str, float]:
            - `type_label` (str): Predicted Pokémon type (e.g. "Fire", "Water").
            - `confidence` (float): Probability of the predicted class.
    """
    pred_idx, conf = classifier.predict(image_tensor, device=device)
    if idx2type is not None:
        type_label = idx2type.get(pred_idx, f"Unknown ({pred_idx})")
    else:
        type_label = f"Type {pred_idx}"
    return type_label.capitalize(), conf


@torch.no_grad()
def generate_caption(
    encoder: nn.Module,
    projector: nn.Linear,
    decoder: CaptionTransformer,
    image_tensor: torch.Tensor,
    ckpt: dict,
    device: torch.device,
    vocab: object | None = None,
    max_len: int = 30,
) -> str:
    """Generate a descriptive caption for a Pokémon image.

    Args:
        encoder (nn.Module): CNN encoder for feature extraction.
        projector (nn.Linear): Linear projection from encoder output to decoder dimension.
        decoder (CaptionTransformer): Trained transformer decoder.
        image_tensor (torch.Tensor): Input image tensor of shape `(3, H, W)`.
        ckpt (dict): Captioner checkpoint dictionary (must contain SOS/EOS indices).
        device (torch.device): Computation device (`"cpu"` or `"cuda"`).
        vocab (object | None, optional): Vocabulary object for decoding token IDs. Defaults to None.
        max_len (int, optional): Maximum number of tokens to generate. Defaults to 30.

    Returns:
        str: Generated caption as plain text.
    """

    pred_ids = greedy_generate(
        encoder=encoder,
        projector=projector,
        decoder=decoder,
        image_tensor=image_tensor,
        device=device,
        sos_idx=ckpt["sos_idx"],
        eos_idx=ckpt["eos_idx"],
        max_len=max_len,
    )

    return tokens_to_text(pred_ids, vocab or None)
