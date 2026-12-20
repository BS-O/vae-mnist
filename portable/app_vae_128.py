"""Portable CIFAR-10 VAE sample generator (ONNX Runtime, no PyTorch needed).

Modes:
    python app_vae_128.py                          # open the GUI
    python app_vae_128.py --selftest out.png --seed 42   # headless smoke test
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

LATENT_DIM = 128
NUM_SAMPLES = 64
GRID = 8
MODEL_NAME = "vae_decoder_128.onnx"


def find_model() -> Path:
    here = Path(__file__).resolve().parent
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / MODEL_NAME)
    candidates += [
        here / MODEL_NAME,
        here / "portable" / MODEL_NAME,
        Path.cwd() / MODEL_NAME,
        Path.cwd() / "portable" / MODEL_NAME,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"找不到 {MODEL_NAME}，已查找: {[str(c) for c in candidates]}")


def load_session() -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(find_model()), sess_options=opts, providers=["CPUExecutionProvider"])


def generate_images(session, seed=None, n=NUM_SAMPLES, noise_scale=1.0):
    """Sample z ~ N(0, noise_scale^2 * I) and decode into [n, 3, 128, 128] in [0, 1]."""
    rng = np.random.default_rng(seed)
    z = (rng.standard_normal((n, LATENT_DIM)).astype(np.float32) * np.float32(noise_scale))
    imgs = session.run(["image"], {"z": z})[0]
    return np.clip(imgs, 0.0, 1.0)


def build_grid(imgs, grid=GRID, pad=3, scale=2, bg=(18, 18, 18)):
    tile = imgs.shape[2] * scale
    side = grid * tile + (grid + 1) * pad
    canvas = Image.new("RGB", (side, side), bg)
    for i in range(min(len(imgs), grid * grid)):
        arr = (imgs[i].transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)
        tile_img = Image.fromarray(arr, "RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        r, c = divmod(i, grid)
        canvas.paste(tile_img, (pad + c * (tile + pad), pad + r * (tile + pad)))
    return canvas


def run_selftest(out_path, seed):
    start = time.perf_counter()
    session = load_session()
    imgs = generate_images(session, seed)
    elapsed_ms = (time.perf_counter() - start) * 1000
    img = build_grid(imgs, scale=2)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    providers = session.get_providers()
    print(f"selftest OK: {out} ({img.width}x{img.height}, {out.stat().st_size} bytes)")
    print(f"seed={seed} batch={len(imgs)} elapsed={elapsed_ms:.1f} ms providers={providers}")


def run_gui():
    import random
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    session = load_session()
    state = {"seed": 42, "image": None, "photo": None, "busy": False}

    root = tk.Tk()
    root.title("VAE CIFAR-10 128×128 便携版 · 随机生成彩色图")
    root.resizable(False, False)
    try:
        root.iconbitmap(default="")
    except Exception:
        pass

    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")

    top = ttk.Frame(root, padding=(12, 12, 12, 6))
    top.pack(fill="x")

    ttk.Label(top, text="种子:").pack(side="left")
    seed_var = tk.StringVar(value="42")
    seed_entry = ttk.Entry(top, textvariable=seed_var, width=12)
    seed_entry.pack(side="left", padx=(6, 12))

    def set_status(text):
        status_var.set(text)

    def do_generate():
        if state["busy"]:
            return
        raw = seed_var.get().strip()
        if raw == "":
            seed = random.randint(0, 2**31 - 1)
            seed_var.set(str(seed))
        else:
            try:
                seed = int(raw)
            except ValueError:
                messagebox.showerror("输入错误", "种子必须是整数，留空则随机。")
                return
        state["busy"] = True
        root.config(cursor="watch")
        root.update_idletasks()
        try:
            t0 = time.perf_counter()
            imgs = generate_images(session, seed)
            elapsed = (time.perf_counter() - t0) * 1000
            display = build_grid(imgs, scale=1)
            photo = ImageTk.PhotoImage(display)
            state["photo"] = photo
            state["image"] = build_grid(imgs, scale=2)
            state["seed"] = seed
            image_label.configure(image=photo)
            set_status(f"种子 {seed} · 生成 64 张用时 {elapsed:.0f} ms · 点击“保存图片”导出高清 PNG")
        finally:
            state["busy"] = False
            root.config(cursor="")

    def do_save():
        if state["image"] is None:
            messagebox.showinfo("提示", "请先生成图片。")
            return
        default_name = f"vae_samples_seed{state['seed']}.png"
        path = filedialog.asksaveasfilename(
            title="保存图片",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG 图片", "*.png")],
        )
        if path:
            state["image"].save(path)
            set_status(f"已保存: {path}")

    ttk.Button(top, text="🎲 随机种子", command=lambda: seed_var.set(str(random.randint(0, 999999)))).pack(side="left")
    ttk.Button(top, text="生成", command=do_generate).pack(side="left", padx=(8, 4))
    ttk.Button(top, text="保存图片", command=do_save).pack(side="left", padx=4)

    image_label = ttk.Label(root, padding=(12, 0, 12, 6))
    image_label.pack()

    status_var = tk.StringVar(value="点击“生成”开始；64 张图 = 8×8 网格")
    status = ttk.Label(root, textvariable=status_var, padding=(12, 0, 12, 10), foreground="#444")
    status.pack(fill="x")

    seed_entry.bind("<Return>", lambda _e: do_generate())
    root.bind("<space>", lambda _e: do_generate())

    root.update_idletasks()
    w, h = root.winfo_width(), root.winfo_height()
    x = (root.winfo_screenwidth() - w) // 2
    y = max(0, (root.winfo_screenheight() - h) // 2 - 20)
    root.geometry(f"+{x}+{y}")

    do_generate()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Portable VAE CIFAR-10 sample generator")
    parser.add_argument("--selftest", metavar="OUT_PNG", help="headless test: generate a 64-image grid and exit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.selftest:
        run_selftest(args.selftest, args.seed)
    else:
        run_gui()


if __name__ == "__main__":
    main()
