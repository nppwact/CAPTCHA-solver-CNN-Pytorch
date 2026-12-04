"""Saves the trained CNN from captcha_solver_main.ipynb for the dashboard (the notebook file is never modified).

    python dashboard/export_model.py            # grab the model from your RUNNING notebook (no retraining)
    python dashboard/export_model.py --retrain  # run the whole notebook again from scratch, then save

Default mode connects to the Jupyter kernel where you already trained the notebook and saves
`network` + the train/val/test split from memory. Run it after training has finished.
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
NOTEBOOK = PROJECT / "captcha_solver_main.ipynb"
OUT = HERE / "captcha_cnn.pt"

# Runs inside the notebook's kernel, after training, so it can see network, idx, train_set, ...
SAVE_CODE = f'''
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
    "n_epochs": len(test_accs),
    "train_accs": train_accs, "val_accs": val_accs, "test_accs": test_accs,
    "train_losses": train_losses, "val_losses": val_losses, "test_losses": test_losses,
    "test_captcha_acc": 100 * whole_right / total,
}}, {str(OUT)!r})
'''

# Asked of every running kernel: has it got a trained network from this notebook? (epochs done, else None)
PROBE = ("len(test_accs) if all(n in globals() for n in "
         "('network', 'train_set', 'test_accs', 'list_imgs', 'idx')) else None")


def running_kernels(files):
    """Old kernels leave their connection files behind, and VS Code reuses the same ports.
    Keep the newest file for each port that is still open (files come in newest-first)."""
    import json
    import psutil
    open_ports = {c.laddr.port for c in psutil.net_connections("tcp") if c.status == psutil.CONN_LISTEN}
    newest = {}
    for f in files:
        port = json.loads(f.read_text())["shell_port"]
        if port in open_ports:
            newest.setdefault(port, f)
    return list(newest.values())


def from_running_kernel():
    from jupyter_client import BlockingKernelClient
    from jupyter_core.paths import jupyter_runtime_dir

    files = sorted(Path(jupyter_runtime_dir()).glob("kernel-*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    found, busy = [], []
    for f in running_kernels(files):
        kc = BlockingKernelClient()
        kc.load_connection_file(str(f))
        kc.start_channels()
        try:
            msg_id = kc.execute("", silent=True, store_history=False, user_expressions={"e": PROBE})
            reply = kc.get_shell_msg(timeout=5)
            while reply["parent_header"].get("msg_id") != msg_id:
                reply = kc.get_shell_msg(timeout=5)
            value = reply["content"]["user_expressions"]["e"]
            if value.get("status") == "ok" and value["data"]["text/plain"] != "None":
                found.append((int(value["data"]["text/plain"]), f, kc))
                continue
        except Exception:  # no answer in 5 s: kernel is busy (still training?) or gone
            busy.append(f.name)
        kc.stop_channels()

    if not found:
        print("No running notebook kernel with a trained model was found.")
        if busy:
            print(f"{len(busy)} kernel(s) didn't answer; probably still training. Re-run this when training is done.")
        print("Or retrain from scratch with:  python dashboard/export_model.py --retrain")
        raise SystemExit(1)

    epochs, f, kc = max(found, key=lambda t: t[0])  # the kernel that trained the most epochs
    print(f"Using kernel {f.name} ({epochs} epochs trained). Saving ...")
    msg_id = kc.execute(SAVE_CODE, silent=True, store_history=False)
    reply = kc.get_shell_msg(timeout=600)
    while reply["parent_header"].get("msg_id") != msg_id:
        reply = kc.get_shell_msg(timeout=600)
    for _, _, other in found:
        other.stop_channels()
    if reply["content"]["status"] != "ok":
        raise SystemExit(f"Saving failed: {reply['content'].get('ename')}: {reply['content'].get('evalue')}")
    print("Saved ->", OUT)


def retrain():
    import nbformat
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    kernel = "pytorch" if "pytorch" in KernelSpecManager().find_kernel_specs() else "python3"
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nb.cells.append(nbformat.v4.new_code_cell(SAVE_CODE))  # in memory only
    print("Running the notebook from scratch (loads ~113k images, then trains) ...")
    NotebookClient(nb, kernel_name=kernel, timeout=None,
                   resources={"metadata": {"path": str(PROJECT)}}).execute()
    print("Saved ->", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="re-run the notebook from scratch instead")
    retrain() if ap.parse_args().retrain else from_running_kernel()
