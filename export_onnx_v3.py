"""Export the trained CIFAR-10 128x128 VAE (v3) decoder to ONNX for portable inference."""

from pathlib import Path

import torch
import torch.onnx
import onnxruntime as ort

from train_vae_cifar_v3 import VAE128

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "outputs_cifar_v3" / "vae_cifar_v3.pth"
OUT = ROOT / "portable" / "vae_decoder_128.onnx"

ckpt = torch.load(CKPT, weights_only=True)
model = VAE128(latent_dim=ckpt["latent_dim"])
model.load_state_dict(ckpt["model_state"])
model.eval()
print("latent_dim:", ckpt["latent_dim"])

dummy = torch.randn(1, ckpt["latent_dim"])
torch.onnx.export(
    model.decoder,
    dummy,
    OUT,
    input_names=["z"],
    output_names=["image"],
    dynamic_axes={"z": {0: "batch"}, "image": {0: "batch"}},
    opset_version=17,
    dynamo=False,
)
print("saved:", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")

# verify ONNX output matches PyTorch
with torch.no_grad():
    torch_out = model.decode(dummy).numpy()
sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
onnx_out = sess.run(["image"], {"z": dummy.numpy()})[0]
diff = abs(torch_out - onnx_out).max()
print("max abs diff vs PyTorch:", float(diff))
assert diff < 1e-4, "ONNX export does not match PyTorch"
print("OK")
