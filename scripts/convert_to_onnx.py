import multiprocessing
from pathlib import Path
from collections import OrderedDict
import torch
from transformers import AutoModel, ConvNextImageProcessor
from transformers.onnx import export, OnnxConfig
import argparse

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="models", help="Path to the local model directory to convert.")
    parser.add_argument("--output_path", type=str, default="app/model_fp16.onnx", help="Path to save the converted FP16 ONNX model.")
    args = parser.parse_args()

    output_path_fp16 = Path(args.output_path)
    output_path_fp32 = output_path_fp16.with_name(output_path_fp16.stem + "_fp32.onnx")

    # Load model and preprocessor (in fp32 to avoid export issues)
    print(f"Loading model and preprocessor for {args.model_name}...")
    model = AutoModel.from_pretrained(args.model_name, dtype=torch.float32).to(torch.device("cpu"))
    preprocessor = ConvNextImageProcessor.from_pretrained(args.model_name)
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
        output=output_path_fp32,
        opset=17,  # Compatible with WebGPU/WASM/WONNX
    )
    print(f"Model converted to fp32 ONNX at {output_path_fp32}")

    # Convert to fp16
    print("Converting ONNX model to fp16...")
    onnx_model = onnx.load(str(output_path_fp32))
    fp16_model = convert_float_to_float16(onnx_model)
    onnx.save(fp16_model, str(output_path_fp16))
    print(f"Model converted to fp16 ONNX at {output_path_fp16}")

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()