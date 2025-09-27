import multiprocessing
from pathlib import Path
from collections import OrderedDict
import torch
from transformers import AutoModel, ConvNextImageProcessor
from transformers.onnx import export, OnnxConfig

# For fp16 conversion
import onnx
from onnxconverter_common import convert_float_to_float16

class DinoV3OnnxConfig(OnnxConfig):
    @property
    def inputs(self) -> "OrderedDict[str, dict[int, str]]":
        return OrderedDict(
            [
                ("pixel_values", {0: "batch", 1: "channels", 2: "height", 3: "width"}),
            ]
        )

    @property
    def outputs(self) -> "OrderedDict[str, dict[int, str]]":
        return OrderedDict([("last_hidden_state", {0: "batch"})])

def main():
    # Model directory
    model_dir = "models"
    # ONNX model output path (fp32 intermediate)
    output_path = Path("app/model_fp32.onnx")
    # Final fp16 ONNX model output path
    output_path_fp16 = Path("app/model_fp16.onnx")

    # Load model and preprocessor (in fp32 to avoid export issues)
    print("Loading model and preprocessor...")
    model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).to(torch.device("cpu"))
    preprocessor = ConvNextImageProcessor.from_pretrained(model_dir)
    print("Model and preprocessor loaded.")

    # Get the ONNX configuration manually
    print("Using custom ONNX config...")
    onnx_config = DinoV3OnnxConfig(model.config)

    # Export to ONNX (fp32)
    print("Exporting to ONNX...")
    export(
        preprocessor=preprocessor,
        model=model,
        config=onnx_config,
        output=output_path,
        opset=17,  # Compatible with WebGPU/WASM/WONNX
    )
    print(f"Model converted to fp32 ONNX at {output_path}")

    # Convert to fp16
    print("Converting ONNX model to fp16...")
    onnx_model = onnx.load(str(output_path))
    fp16_model = convert_float_to_float16(onnx_model)
    onnx.save(fp16_model, str(output_path_fp16))
    print(f"Model converted to fp16 ONNX at {output_path_fp16}")

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()