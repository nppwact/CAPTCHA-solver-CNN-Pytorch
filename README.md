# CAPTCHA solver CNN (PyTorch)

## Setup

1. **Download the images** from Kaggle: https://www.kaggle.com/datasets/parsasam/captcha-dataset
   Put all 113,062 `.jpg` files directly in the `Data/` folder.
   Delete `Data/.gitkeep`. The notebook reads every file in that folder, so the placeholder file would break it.
2. Run `captcha_solver_main.ipynb` to train the CNN.

## Dashboard (Streamlit, optional)

Compares the CNN with Claude on 20 test images and has a race game.

1. Save the trained model. After the notebook has finished training (keep it open), run:
   `python dashboard/export_model.py`
   It copies the model out of the running notebook, so nothing is retrained. To run the whole notebook again from scratch instead, add `--retrain`.
   Save the notebook too (Ctrl+S): the dashboard reads its training printout from the file.
2. Add your Claude API key in `dashboard/.streamlit/secrets.toml` (this file is git-ignored):
   `ANTHROPIC_API_KEY = "your-key"`
3. Start it by double-clicking `run.bat`, or from the `dashboard` folder run `streamlit run app.py`

Needs `torch`, `torchvision`, `numpy`, `pillow`, `matplotlib`, `nbclient` and `nbformat`. The dashboard also needs `streamlit` and `anthropic`.
