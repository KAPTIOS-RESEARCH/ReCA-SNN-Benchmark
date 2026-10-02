import onnx
from onnx import external_data_helper

def combine_model_files(model_path: str):
    model = onnx.load(model_path, load_external_data=True)
    external_data_helper.load_external_data_for_model(model, ".")
    onnx.save_model(
        model,
        model_path,
        save_as_external_data=False
    )