!pip install onnx onnxscript --quiet
import torch
import os

model.eval()
dummy_input = torch.randn(1, 3, 224, 224, device=device)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    opset_version=13,
)

print("File size (MB):", os.path.getsize("model.onnx") / (1024*1024))
