"""Runs captcha_solver_main.ipynb exactly as written (the file is never modified),
then saves the trained model + train/val/test file lists for the dashboard.

Run with the same Python environment you use for the notebook:
    python dashboard/export_model.py
"""
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

# use the "pytorch" Jupyter kernel if this machine has one, otherwise the default one
KERNEL = "pytorch" if "pytorch" in KernelSpecManager().find_kernel_specs() else "python3"

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
NOTEBOOK = PROJECT / "captcha_solver_main.ipynb"
OUT = HERE / "captcha_cnn.pt"

# Extra cell that only exists in memory: it runs after the notebook finishes,
# in the same kernel, so it can see network, idx, train_set, etc.
SAVE_CELL = f'''
idx_list = idx.tolist()

network.eval()
whole_right, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        guesses = network(images.to(device).float() / 255.0).view(-1, 5, 60).argmax(dim=2)
        whole_right += (guesses == to_targets(labels).to(device)).all(dim=1).sum().item()
        total += len(images)

torch.save({{
    "model": {{k: v.cpu() for k, v in network.state_dict().items()}},
    "unique_chars": unique_chars,
    "train_files": [list_imgs[idx_list[i]] for i in train_set.indices],
    "val_files":   [list_imgs[idx_list[i]] for i in val_set.indices],
    "test_files":  [list_imgs[idx_list[i]] for i in test_set.indices],
    "n_epochs": n_epochs,
    "train_accs": train_accs, "val_accs": val_accs, "test_accs": test_accs,
    "test_captcha_acc": 100 * whole_right / total,
}}, {str(OUT)!r})
print("saved", {str(OUT)!r})
'''

nb = nbformat.read(NOTEBOOK, as_version=4)
nb.cells.append(nbformat.v4.new_code_cell(SAVE_CELL))

print("Running the notebook (loads ~113k images, then trains) ...")
NotebookClient(nb, kernel_name=KERNEL, timeout=None,
               resources={"metadata": {"path": str(PROJECT)}}).execute()

# Keep the epoch-by-epoch training printout for the dashboard
for cell in nb.cells:
    if cell.cell_type == "code" and "for epoch in range" in cell.source:
        log = "".join(o.get("text", "") for o in cell.outputs)
        (HERE / "training_log.txt").write_text(log, encoding="utf-8")

print("Done ->", OUT)
