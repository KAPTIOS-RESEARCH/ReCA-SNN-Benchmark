import os, torch
from pathlib import Path
import lightning as L
import warnings

class ONNXExportCallback(L.Callback):
    """Lightning callback to export trained models to ONNX format.

    Exports the standard ``{model_name}.onnx`` (opset 18, batch-dynamic) and, when
    ``edge`` is set, an additional ``{model_name}_edge.onnx`` targeting old runtimes
    such as JetPack 4.6 / TensorRT 8.2 on a Jetson Nano.

    The edge model is exported at a lower opset and with **fully static** shapes
    (fixed batch and spatial dims taken from ``example_input_array``). Static
    shapes are what make it TensorRT-ingestible: they let the decoder's
    ``pad_to_match`` size arithmetic constant-fold away, so the graph carries no
    ``Shape/Reshape/Pad`` shape-tensor ops that TRT's ONNX parser rejects. Change
    the deployment patch size by re-exporting with that ``input_shape``.

    Only fp32 ONNX is written; INT8 is left to TensorRT (build the engine with
    ``trtexec --int8`` and a calibration cache), which quantizes the fp32 edge
    model directly on-device.
    """
    def __init__(
        self,
        output_dir: str = "./logs",
        model_name: str = "model",
        verbose: bool = True,
        edge: bool = False,
        edge_opset: int = 13,
        edge_suffix: str = "_edge",
    ):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        self.verbose = verbose
        self.edge = edge
        self.edge_opset = edge_opset
        self.edge_suffix = edge_suffix
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _batch_dynamic_axes() -> dict:
        """Mark only the batch axis dynamic (spatial dims stay fixed)."""
        return {"input": {0: "batch_size"}, "output": {0: "batch_size"}}

    def _export(self, pl_module, path: Path, opset: int, dynamic_axes: dict | None) -> None:
        dummy_input = torch.randn(1, *pl_module.example_input_array.shape[1:]).to(pl_module.device)
        torch.onnx.export(
            pl_module.model,
            dummy_input,
            path,
            export_params=True,
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            # ``None`` -> fully static (every axis fixed). Static shapes let the
            # decoder's pad/size arithmetic fold to constants, which is what keeps
            # the graph free of the shape-tensor ops TensorRT cannot parse.
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            external_data=False,
            dynamo=False,
        )
        if self.verbose:
            shape_desc = "batch-dynamic" if dynamic_axes else "static"
            print(f"  Exported {path.name} (opset {opset}, {shape_desc})")
            self._print_model_size(path)

    def export_to_onnx(self, pl_module):
        pl_module.eval()

        if hasattr(pl_module.model, 'export_to_onnx'):
            if self.verbose:
                print(f"  Using custom export_to_onnx method from {type(pl_module.model).__name__}")
            pl_module.model.export_to_onnx(
                output_path=str(self.output_dir / f"{self.model_name}.onnx"),
                opset_version=18,
                dynamic_batch=True
            )
        else:
            self._export(
                pl_module,
                self.output_dir / f"{self.model_name}.onnx",
                opset=18,
                dynamic_axes=self._batch_dynamic_axes(),
            )

        if self.edge:
            # Fully static
            self._export(
                pl_module,
                self.output_dir / f"{self.model_name}{self.edge_suffix}.onnx",
                opset=self.edge_opset,
                dynamic_axes=None,
            )

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        try:
            self.export_to_onnx(pl_module)
        except Exception as exc:
            warnings.warn(f"ONNX export failed and was skipped: {type(exc).__name__}: {exc}")

    @staticmethod
    def _print_model_size(model_path: Path) -> None:
        size_mb = os.path.getsize(model_path) / (1024 ** 2)
        print(f"  File size: {size_mb:.2f} MB")
