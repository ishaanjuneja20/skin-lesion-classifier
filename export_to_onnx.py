# Run this in the SAME Colab session right after training (or after re-loading
# best_model.pth), so `model` and `num_classes` are already defined.
#
# This exports your EfficientNet-B0 classifier to ONNX format, which the
# static web frontend (index.html / app.js) loads and runs directly in the
# browser — no server needed.

import torch

# If you're in a fresh session, uncomment these two lines to reload the model
# first (must match the architecture built in the training notebook):
#
# model = models.efficientnet_b0(weights=None)
# model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(model.classifier[1].in_features, num_classes))
# model.load_state_dict(torch.load('best_model.pth', map_location=device))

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

print("Exported model.onnx")
print("Download it from the Colab file browser, then place it at:")
print("  webapp/model/model.onnx")
