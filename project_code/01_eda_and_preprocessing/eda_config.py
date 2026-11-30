"""Source-confirmed storage channels for descriptive Chapter 3 regeneration.

Kept independent of the classifier runtime. The launcher verifies these against
loso_training_pipeline.py without importing PyTorch or running a model.
"""
CHANNELS = (4, 5, 8, 9, 10, 11, 16)
CHANNEL_NAMES = ("ED_F7", "ED_F3", "ED_P7", "ED_O1", "ED_O2", "ED_P8", "ED_AF4")
CHANNEL_SOURCE = "https://www.kaggle.com/datasets/inancigdem/eeg-data-for-mental-attention-state-detection/discussion/104782"
CHANNEL_NOTE = "Device storage labels only; ordered relocated scalp-site crosswalk unavailable."
VERSION = "chapter3-eda-author-channels-2026-09-17"
