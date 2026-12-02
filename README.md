# CAPTCHA solver CNN (PyTorch)

## Setup

1. **Download the images** from Kaggle: https://www.kaggle.com/datasets/parsasam/captcha-dataset
   Put all 113,062 `.jpg` files directly in the `Data/` folder.
   Delete `Data/.gitkeep`. The notebook reads every file in that folder, so the placeholder file would break it.
2. Run `captcha_solver_main.ipynb` to train the CNN.

## Dashboard (Streamlit, optional)

Compares the CNN with Claude on 20 test images and has a race game.

1. Save the trained model. This runs the notebook unchanged:
   `python dashboard/export_model.py`
2. Add your Claude API key in `dashboard/.streamlit/secrets.toml` (this file is git-ignored):
   `ANTHROPIC_API_KEY = "your-key"`
3. Start it from the `dashboard` folder: `streamlit run app.py`

Needs `torch`, `torchvision`, `numpy`, `pillow`, `matplotlib`, `nbclient` and `nbformat`. The dashboard also needs `streamlit` and `anthropic`.
