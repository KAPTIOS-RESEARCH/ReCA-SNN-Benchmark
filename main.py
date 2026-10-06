import logging, warnings, os, sys, tempfile, torch, yaml
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision('medium')
from src.models import *
from src.data import *
warnings.filterwarnings("ignore")
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import OmegaConf
from datetime import datetime
from dotenv import load_dotenv

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def _include(path, *, _root_):
    node = OmegaConf.load(os.path.join(_PROJECT_ROOT, path))
    node._set_parent(_root_)
    return node

OmegaConf.register_new_resolver(
    "timestamp",
    lambda fmt="%Y%m%d_%H%M%S": datetime.now().strftime(fmt),
)
OmegaConf.register_new_resolver("include", _include)
OmegaConf.register_new_resolver("classname", lambda p: str(p).rsplit(".", 1)[-1])

PROJECT_NAME = "via_rsnn"

def setup_logging() -> None:
    fmt = f"%(asctime)s - {PROJECT_NAME} - %(levelname)s - %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        stream=sys.stdout,
        force=True,
    )

    for name in ("lightning.pytorch", "lightning", "pytorch_lightning"):
        logging.getLogger(name).propagate = False


RUN_NAME_FIELDS = ("architecture", "dimensions", "network_type")
#: Datamodule argument -> run tag, set when the datamodule has that argument.
DATA_TAG_FIELDS = {"flag": "dataset", "size": "image_size", "fold": "fold"}
RUN_DIR_FIELDS = ("dirpath", "output_dir")
#: Callback arguments set from the CLI's `upload_models` option.
UPLOAD_FIELDS = ("upload",)

#: Matches the `timestamp` OmegaConf resolver above.
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"

def _datamodule_attribute(name: str, target: str, convert):
    """Build a `compute_fn` reading `name` off the instantiated datamodule.

    Linked rather than written in the model config: input width, class
    count and image size are properties of the dataset, so hand-authoring
    them in a second place only lets the two drift apart. `convert` gets the
    attribute and the datamodule.
    """
    def compute(datamodule):
        value = getattr(datamodule, name, None)
        if value is None:
            raise ValueError(
                f"{type(datamodule).__name__} does not expose `{name}`; add it "
                f"so {target} can be derived from the data."
            )
        return convert(value, datamodule)
    return compute


def _input_shape(image_shape, datamodule) -> tuple:
    """[1, C, *image_shape]: a batch of one for `example_input_array`."""
    return (1, int(datamodule.input_channels), *(int(s) for s in image_shape))


#: Datamodule attribute -> (model argument it determines, conversion).
DATA_LINKS = {
    "input_channels": ("model.init_args.model_config.in_channels", lambda v, _: int(v)),
    "num_classes": ("model.init_args.model_config.out_channels", lambda v, _: int(v)),
    "image_shape": ("model.init_args.model_config.input_shape", _input_shape),
}


def _group_parent_run(tracking_uri, experiment_name: str, group: str) -> str:
    """Find or create the parent run that every run tagged `run_group=<group>`
    nests under, so a pipeline's runs appear grouped in the MLflow UI.

    Looked up by tag rather than created up front: the first job of a pipeline
    creates it and later jobs reuse it. Jobs run one at a time (shared
    `resource_group`), so two cannot race to create it.
    """
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(experiment_name)

    found = client.search_runs(
        [experiment_id],
        filter_string=f"tags.run_group = '{group}' AND tags.group_parent = 'true'",
        max_results=1,
    )
    if found:
        return found[0].info.run_id

    tags = {"run_group": group, "group_parent": "true"}
    if os.environ.get("CI_PIPELINE_URL"):
        tags["pipeline_url"] = os.environ["CI_PIPELINE_URL"]
    parent = client.create_run(experiment_id, run_name=group, tags=tags)
    # A container only: nothing is logged to it, so close it straight away
    client.set_terminated(parent.info.run_id)
    return parent.info.run_id


class CustomLightningCLI(LightningCLI):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        setup_logging()

    def add_arguments_to_parser(self, parser):
        """Derive dataset-determined model arguments instead of duplicating them."""
        parser.add_argument(
            "--upload_models", type=bool, default=True,
            help="Upload the best checkpoint and ONNX export to the MLflow run. "
                 "Metrics and figures are logged either way.",
        )
        for attribute, (target, convert) in DATA_LINKS.items():
            parser.link_arguments(
                "data",
                target,
                compute_fn=_datamodule_attribute(attribute, target, convert),
                apply_on="instantiate",
            )

    def before_instantiate_classes(self):
        """Point the run's name, tags and artifact paths at the model that will
        actually run.

        OmegaConf resolves ``${...}`` as each config file loads, which is before
        the CLI (and so `jobs/*.yaml`) overrides are merged. Anything
        interpolated out of ``model_config`` therefore froze at the base file's
        values: every experiment reported the base architecture and wrote its
        checkpoint to the same directory, overwriting the previous run.
        Deriving here -- after the merge, before objects are built -- keeps them
        in step whatever the override path.

        The name carries a timestamp, so re-running one experiment neither
        collides in MLflow nor overwrites the previous run's artifacts. It is
        taken once here and reused for the directory, which is what keeps the
        two matched.
        """
        config = self.config.get(self.subcommand, self.config)
        model_config = config.model.init_args.model_config
        identity = {field: str(model_config[field]) for field in RUN_NAME_FIELDS}
        data_args = getattr(config.data, "init_args", None) or {}
        data_tags = {
            tag: str(data_args[arg])
            for arg, tag in DATA_TAG_FIELDS.items()
            if data_args.get(arg) is not None
        }
        started_at = datetime.now().strftime(RUN_TIMESTAMP_FORMAT)
        # dataset and fold tell a sweep's runs apart in the MLflow run list
        name_parts = [*(identity[field] for field in RUN_NAME_FIELDS)]
        if "dataset" in data_tags:
            name_parts.append(data_tags["dataset"])
        if "fold" in data_tags:
            name_parts.append(f"f{data_tags['fold']}")
        seed = config.get("seed_everything")
        # an int seed; `seed_everything` may also be a bool (and 0 == False, 1 == True)
        if isinstance(seed, int) and not isinstance(seed, bool):
            # repeated runs of one experiment differ only by seed
            data_tags["seed"] = str(seed)
            name_parts.append(f"s{seed}")
        run_name = "_".join([*name_parts, started_at])

        logger = config.trainer.logger
        if logger and "MLFlowLogger" in str(logger.class_path):
            logger.init_args.run_name = run_name
            tags = dict(logger.init_args.tags or {})
            tags.update(identity)
            tags.update(data_tags)
            if tags.get("run_group"):
                tags["mlflow.parentRunId"] = _group_parent_run(
                    logger.init_args.get("tracking_uri"),
                    logger.init_args.get("experiment_name") or "lightning_logs",
                    str(tags["run_group"]),
                )
            logger.init_args.tags = tags

        run_dir = os.path.join(".", "logs", run_name)
        for callback in config.trainer.callbacks or []:
            init_args = getattr(callback, "init_args", None)
            if init_args is None:
                continue
            for field in RUN_DIR_FIELDS:
                if field in init_args:
                    init_args[field] = run_dir
            for field in UPLOAD_FIELDS:
                if field in init_args:
                    init_args[field] = config.upload_models

    def _log_merged_config(self) -> None:
        """Archive the config the run actually used.

        Logging the base file straight off disk recorded it as written, without
        the `jobs/*.yaml` overrides layered on -- so a sweep attached four
        identical configs, none matching the run beside them. Dumping the parsed
        config instead captures the merged result, including the derived run
        name and artifact paths.
        """
        merged = self.parser.dump(self.config, format="yaml", skip_none=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.yaml")
            with open(path, "w") as handle:
                handle.write(merged)
            self.trainer.logger.experiment.log_artifact(
                self.trainer.logger.run_id,
                path,
                artifact_path="configs",
            )

    def before_fit(self):
        setup_logging()
        # MLflow steps = epochs (EpochMLFlowLogger)
        if hasattr(self.trainer.logger, "bind_trainer"):
            self.trainer.logger.bind_trainer(self.trainer)
        if isinstance(self.trainer.logger, MLFlowLogger):
            if self.trainer.logger.tags:
                self.trainer.logger.tags = {
                    k: str(v) for k, v in self.trainer.logger.tags.items()
                }
            self._log_merged_config()

    def after_fit(self):
        # Test first: uploads can be slow, and the test metrics should not wait.
        # A task testing every epoch has already logged its test curve.
        if getattr(self.model, "test_every_epoch", False):
            logging.info("test_every_epoch=true: test split was scored every epoch, skipping final test")
        else:
            self._test_best_checkpoint()
        config = self.config.get(self.subcommand, self.config)
        if not config.get("upload_models", True):
            logging.info("upload_models=false: keeping checkpoint and ONNX export local")
            return
        callback = self.trainer.checkpoint_callback
        if hasattr(callback, "upload_best_checkpoint"):
            callback.upload_best_checkpoint(self.trainer)
        if isinstance(self.trainer.logger, MLFlowLogger):
            run_dir = f"./logs/{self.trainer.logger._run_name}"
            artifacts = ["model.onnx", "model_edge.onnx"]
            for name in artifacts:
                path = os.path.join(run_dir, name)
                if os.path.exists(path):
                    self.trainer.logger.experiment.log_artifact(
                        self.trainer.logger.run_id,
                        path,
                        artifact_path="checkpoints",
                    )
                else:
                    # model_edge.onnx only exists with ONNXExportCallback(edge=True)
                    logging.info("Skipping missing artifact: %s", path)

    def _test_best_checkpoint(self) -> None:
        """Score the selected model on the held-out test split.

        Uses the checkpoint picked on validation, not the last epoch's weights;
        runs without one (e.g. `fast_dev_run`) test the current weights.
        Test metrics land in the same MLflow run as training.
        """
        callback = self.trainer.checkpoint_callback
        ckpt_path = "best" if callback is not None and callback.best_model_path else None
        logging.info("Testing %s", "best checkpoint" if ckpt_path else "final weights")
        # weights_only=False: our own checkpoint, whose hparams hold ModelConfig
        self.trainer.test(self.model, datamodule=self.datamodule, ckpt_path=ckpt_path, weights_only=False)


def cli_main():
    setup_logging()

    if os.path.exists(".env"):
        load_dotenv(".env")
        logging.info("Loaded .env")
    elif os.path.exists(".env.example"):
        load_dotenv(".env.example")
        logging.info("Loaded .env.example")
    else:
        logging.error("No .env or .env.example file found")

    cli = CustomLightningCLI(
        run=True,
        save_config_callback=None,
        parser_kwargs={"parser_mode": "omegaconf"},
    )
if __name__ == "__main__":
    cli_main()