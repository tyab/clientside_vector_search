import multiprocessing
from pathlib import Path
from collections import OrderedDict
from transformers import AutoModel, AutoFeatureExtractor
from transformers.onnx import export, OnnxConfig

# ONNX Runtimeの量子化を追加
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
import numpy as np
from PIL import Image  # 画像読み込み用

class DinoV3OnnxConfig(OnnxConfig):
    @property
    def inputs(self) -> "OrderedDict[str, dict[int, str]]":
        return OrderedDict(
            [
                ("pixel_values", {0: "batch", 1: "channels", 2: "height", 3: "width"}),  # 形状修正: channelsを追加
            ]
        )

    @property
    def outputs(self) -> "OrderedDict[str, dict[int, str]]":
        return OrderedDict([("last_hidden_state", {0: "batch"})])

class ImageCalibrationDataReader(CalibrationDataReader):
    def __init__(self, calibration_image_folder: str, preprocessor, input_shape=(3, 224, 224), num_samples=100):
        self.calibration_image_folder = Path(calibration_image_folder)
        self.preprocessor = preprocessor
        self.image_paths = list(self.calibration_image_folder.glob("*.jpg"))[:num_samples]  # JPG画像をロード（調整可能）
        self.enum_data_dicts = None
        self.rewind()

    def get_next(self):
        if self.enum_data_dicts is None:
            return None
        return next(self.enum_data_dicts, None)

    def rewind(self):
        data_list = []
        for img_path in self.image_paths:
            image = Image.open(img_path).convert("RGB")
            processed = self.preprocessor(images=image, return_tensors="np")["pixel_values"]  # shape: (1, 3, H, W)
            data_list.append(processed)
        self.enum_data_dicts = iter([{"pixel_values": d} for d in data_list])

def main():
    # Model directory
    model_dir = "models"
    # ONNX model output path
    output_path = Path("app/model.onnx")
    # Quantized ONNX model output path
    quantized_output_path = Path("app/model_int8.onnx")

    # Load model and preprocessor
    print("Loading model and preprocessor...")
    model = AutoModel.from_pretrained(model_dir, torch_dtype="float32")
    preprocessor = AutoFeatureExtractor.from_pretrained(model_dir)
    print("Model and preprocessor loaded.")

    # Get the ONNX configuration manually
    print("Using custom ONNX config...")
    onnx_config = DinoV3OnnxConfig(model.config)

    # Static quantization
    print("Quantizing ONNX model to int8 with static quantization...")
    calibration_data_reader = ImageCalibrationDataReader(
        calibration_image_folder="calibration_images",  # 実際の画像フォルダパスに変更（例: ImageNetサンプル）
        preprocessor=preprocessor,
        num_samples=100  # サンプル数を調整
    )
    quantize_static(
        model_input=output_path,
        model_output=quantized_output_path,
        calibration_data_reader=calibration_data_reader,
        quant_format=QuantFormat.QDQ,  # QDQ形式: Quantize/DeQuantize + Conv（サポートされやすい）
        per_channel=False,  # チャネルごとの量子化（Trueにすると精度向上の可能性）
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,  # アクティベーションをuint8に（モデルによる調整）
    )
    print(f"Model quantized to int8 ONNX at {quantized_output_path}")

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()