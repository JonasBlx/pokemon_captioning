# Pokémon Captioning 🕹️🐦‍🔥🐣🐉

Generate short, descriptive captions for Pokémon images using a vision encoder + text decoder.  
The repo includes a minimal app for inference, notebooks for experimentation, and utilities for training and evaluation.

---

<p align="center">
  <img src="assets/bulbasaur_caption.png" alt="Bulbasaur Demo caption" width="40%">
</p>


---

## 🚀 Quick start

### 1) Install 🧩
```bash
git clone https://github.com/JonasBlx/pokemon_captioning.git
cd pokemon_captioning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

### 2) Configure ⚙️
```bash
cp template.env .env
# open .env and set any required paths/vars (e.g., models/, device)
```

### 3) Run the app ▶️
```bash
python app/main.py
```

The app loads the captioning model and lets you upload a Pokémon image to get a caption.

---

## How it works ❓

An image encoder (pretrained vision backbone) extracts features from the Pokémon image.
A decoder then generates a short natural-language caption from those features.
Utilities handle data loading, normalization, inference, and training.

---

### Training 🏋️

- **Classifier training** (for Pokémon type classification):
```bash
python -m src.training.train_classifier
```
- **Captioner**: iterate via the notebooks under notebooks/.
- **Model weights** live in the models/ folder.

### Repository structure 🗂️

```bash
.
|-- LICENSE                              # Project license (Apache-2.0 or as provided)
|-- app
|   `-- main.py                          # App entrypoint (runs the captioning UI/inference server)
|-- models                               
|   |-- pokemon-captioner.pth            # Trained captioning model weights
|   `-- pokemon-type-classifier.pth      # Trained Pokémon type classifier weights
|-- notebooks
|   |-- data_visualization.ipynb         # Explore dataset (images, captions, types) + sanity checks
|   |-- decoder_training.ipynb           # Experiments for the text decoder / captioning loop
|   `-- encoder_training.ipynb           # Experiments for the vision encoder / feature extraction
|-- pyproject.toml                        # Python project + dependencies (install with `pip install -e .`)
|-- scripts
|   `-- upload_models.py                 # Helper script to upload/download model weights
|-- src
|   |-- __init__.py                      # Makes `src` a package
|   |-- dataset.py                       # Dataset + dataloaders (images, captions, types, transforms)
|   |-- models
|   |   |-- __init__.py                  # Models subpackage init
|   |   |-- captioner.py                 # Captioning model (encoder-decoder architecture)
|   |   `-- classifier.py                # Pokémon type classifier model
|   |-- training
|   |   `-- train_classifier.py          # Training loop/CLI for the type classifier
|   `-- utils
|       |-- __init__.py                  # Utils subpackage init
|       |-- captioning_utils.py          # Caption generation helpers (greedy/beam, tokenization, etc.)
|       |-- inference_utils.py           # Load models, run forward pass, post-process captions
|       |-- misc.py                      # Small helpers (e.g., normalization, seeding, paths)
|       `-- training_utils.py            # Common training utilities (loops, metrics, checkpointing)
`-- template.env                         # Copy to .env; holds configurable environment variables
```

---

### Notebooks
- data_visualization.ipynb – inspect samples and augmentations
- encoder_training.ipynb – fine-tune or probe the vision backbone
- decoder_training.ipynb – prototype caption generation

---

### License
See ```LICENSE``` file.