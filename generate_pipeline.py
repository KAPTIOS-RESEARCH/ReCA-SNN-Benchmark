import yaml
import re
import os
import json
import shlex
import itertools
from datetime import datetime

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

#: `${include:path}` used as a whole value, mirroring main.py's OmegaConf
#: resolver: the same syntax composes config/ and jobs/, and paths are
#: relative to the repo root in both.
INCLUDE_PATTERN = re.compile(r"^\$\{include:([^}]+)\}$")

VAR_PATTERN = re.compile(r"\$\{([^}:]+)\}")


def substitute_variables(obj, variables: dict):
    """Replace ${variable} patterns with actual values in nested structures"""
    if isinstance(obj, dict):
        return {substitute_variables(k, variables): substitute_variables(v, variables)
                for k, v in obj.items()}
    elif isinstance(obj, list):
        return [substitute_variables(item, variables) for item in obj]
    elif isinstance(obj, str):
        # A value that is exactly one reference keeps the variable's own type,
        # so `data.fold: ${fold}` stays an int rather than becoming "0".
        whole = VAR_PATTERN.fullmatch(obj.strip())
        if whole and whole.group(1) in variables:
            return variables[whole.group(1)]

        def replace_var(match):
            var_name = match.group(1)
            if var_name in variables:
                return str(variables[var_name])
            else:
                return match.group(0)

        return VAR_PATTERN.sub(replace_var, obj)
    else:
        return obj


def resolve_includes(node, stack: tuple = ()):
    """Inline every `${include:path}` value, recursively."""
    if isinstance(node, dict):
        return {k: resolve_includes(v, stack) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve_includes(item, stack) for item in node]
    if isinstance(node, str):
        match = INCLUDE_PATTERN.match(node.strip())
        if match:
            path = os.path.normpath(os.path.join(_PROJECT_ROOT, match.group(1)))
            if path in stack:
                cycle = " -> ".join([*stack, path])
                raise ValueError(f"Circular include: {cycle}")
            with open(path) as f:
                return resolve_includes(yaml.safe_load(f), (*stack, path))
    return node


def deep_merge(base: dict, extra: dict) -> dict:
    """Merge `extra` over `base`, recursing into nested dicts.

    Layering rather than replacing is what lets an experiment pull in a block
    and then bend one leaf of it -- e.g. flip `gradient_checkpointing` without
    restating the whole `model_params` tree.
    """
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def expand_matrix(matrix: dict | None) -> list[dict]:
    """Cartesian product of a `matrix:` block, as a list of variable sets."""
    if not matrix:
        return [{}]
    keys = list(matrix)
    return [dict(zip(keys, values))
            for values in itertools.product(*(matrix[k] for k in keys))]


#: Same format as main.py's run-name timestamp.
PIPELINE_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


def load_experiments(path: str = "./jobs/base.yaml", timestamp: str | None = None) -> list[dict]:
    """Expand a jobs file into one experiment per matrix combination.

    `${pipeline_timestamp}` is available everywhere: taken once per call, i.e.
    once per generated pipeline, so e.g. `run_group: ${model}_${pipeline_timestamp}`
    gives every job of the pipeline the same MLflow group.
    """
    with open(path) as f:
        document = resolve_includes(yaml.safe_load(f))

    default_config = document.get("config")
    shared_overrides = document.get("defaults") or {}
    shared_vars = {
        "pipeline_timestamp": timestamp or datetime.now().strftime(PIPELINE_TIMESTAMP_FORMAT),
        **(document.get("vars") or {}),
    }

    experiments = []
    for exp in document["experiments"]:
        layers = exp.get("overrides") or {}
        if isinstance(layers, dict):
            layers = [layers]

        for combination in expand_matrix(exp.get("matrix")):
            variables = {**shared_vars, **combination}

            overrides = dict(shared_overrides)
            for layer in layers:
                layer = resolve_includes(substitute_variables(layer, variables))
                overrides = deep_merge(overrides, layer)

            # `run_group` labels every job a matrix expands to with one shared
            # MLflow tag. It rides on the logger's tags, which main.py preserves,
            # and main.py nests each run under a parent run named after the group.
            run_group = exp.get("run_group")
            if run_group:
                tag_key = "trainer.logger.init_args.tags"
                tags = dict(overrides.get(tag_key) or {})
                tags["run_group"] = substitute_variables(run_group, variables)
                overrides[tag_key] = tags

            experiments.append({
                "name": substitute_variables(exp["name"], variables),
                "config": exp.get("config", default_config),
                "overrides": overrides,
            })

    names = [exp["name"] for exp in experiments]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        # GitLab silently keeps one job per name, so a matrix whose name does
        # not interpolate its variables would quietly drop runs.
        raise ValueError(
            f"Duplicate experiment names in {path}: {sorted(duplicates)}. "
            "Interpolate the matrix variables into `name`."
        )

    return experiments


def find_checkpoint_path_recursive(obj, path="") -> str | None:
    """Recursively search for checkpoint_path anywhere in the object"""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "checkpoint_path":
                return value
            result = find_checkpoint_path_recursive(value, f"{path}.{key}" if path else key)
            if result:
                return result
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            result = find_checkpoint_path_recursive(item, f"{path}[{i}]")
            if result:
                return result
    return None


def extract_checkpoint_path(config_path: str) -> str | None:
    """Extract checkpoint_path from config file if it exists"""
    if not os.path.exists(config_path):
        return None
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
        return find_checkpoint_path_recursive(config)


def build_script(exp: dict) -> list[str]:
    def format_value(v):
        if isinstance(v, bool):
            # YAML/jsonargparse spelling, not Python's "True"/"False"
            return "true" if v else "false"
        if v is None:
            # jsonargparse reads the CLI token `null` as None; str(None) would
            # pass the literal string "None" and fail Optional[int]-style checks.
            return "null"
        if isinstance(v, dict):
            # Pass structure as JSON rather than flattening it into dotted keys:
            # a dotted key cannot address a dict-of-objects like CompositeLoss's
            # `sub_losses`, where `sub_losses.mae.class_path` reads as the dict
            # key "mae.class_path" instead of nesting under "mae".
            return shlex.quote(json.dumps(v))
        if isinstance(v, list):
            return f'"{v}"'
        return str(v)

    # Start with base command
    script_parts = []
    
    # Add checkpoint download if needed
    config_path = exp['config']
    checkpoint_path = extract_checkpoint_path(config_path)
    if checkpoint_path:
        # Use mc cp for single file, mc mirror is for folders only
        script_parts.extend([
            "mc alias set minio $AWS_ENDPOINT_URL $AWS_ACCESS_KEY_ID $AWS_SECRET_ACCESS_KEY",
            f"mc cp minio/models/{os.path.basename(checkpoint_path)} ./{os.path.basename(checkpoint_path)}"
        ])
    
    # Build training command with all arguments.
    # Run in the project environment prepared by CI's uv cache. A bare
    # `python` may resolve to the base image interpreter, which lacks deps.
    training_cmd = "uv run --frozen python main.py fit"
    training_args = [f"--config {exp['config']}"]
    
    # Add overrides
    for k, v in exp.get("overrides", {}).items():
        training_args.append(f"--{k} {format_value(v)}")
    
    # Add complete training command
    script_parts.append(f"{training_cmd} {' '.join(training_args)}")
    
    return script_parts


def build_job(exp: dict, prev_job: str | None) -> dict:
    job = {
        "extends": ".train_base",
        "stage": "train",
        "timeout": "72h",
        "resource_group": "training_lock",
        "script": build_script(exp),
        "allow_failure": True,
        "artifacts": {
            "when": "always",
            "paths": ["logs/**/model.ckpt"],
            "expire_in": "never",
        },
    }
    if prev_job:
        job["needs"] = [{"job": prev_job, "optional": True}]
    return job


def build_pipeline(experiments: list[dict]) -> dict:
    # Every training job runs on the pre-built, dependency-baked image that
    # lives in the host's local Docker store (built by the `build-image` job).
    # Pull behaviour is set at the runner level (pull_policy = "if-not-present"),
    # so the local image is used without ever reaching out to a registry.
    train_base_template = {
        "image": "registry.gitlab.com/kaptios/devops/ci-python:313", #"via-rsnn-train:latest",
        "tags": ["gpu", "upjv"], #["kaptios-ai-gpu"],
    }

    jobs = {".train_base": train_base_template}
    prev_job = None

    for exp in experiments:
        job_name = exp["name"]
        jobs[job_name] = build_job(exp, prev_job)
        prev_job = job_name

    stages = ["train"]
    groups = run_groups(experiments)
    if groups:
        stages.append("summarize")
        jobs["summarize-cv"] = build_summary_job(groups)

    return {"stages": stages, **jobs}


def run_groups(experiments: list[dict]) -> list[str]:
    """The pipeline's MLflow run groups, in first-seen order."""
    groups = []
    for exp in experiments:
        group = (exp["overrides"].get("trainer.logger.init_args.tags") or {}).get("run_group")
        if group and group not in groups:
            groups.append(group)
    return groups


def build_summary_job(groups: list[str]) -> dict:
    """Aggregate each group's runs (e.g. cross-validation folds) into its
    MLflow parent run once every training job has finished.

    A later stage rather than `needs:` on every training job: it waits for the
    whole train stage without GitLab's cap on `needs` entries, and `when:
    always` still summarizes the folds that succeeded if some failed.
    """
    args = " ".join(f"--run-group {shlex.quote(g)}" for g in groups)
    return {
        "extends": ".train_base",
        "stage": "summarize",
        "when": "always",
        "timeout": "72h",
        "script": [f"uv run --frozen python summarize_cv.py {args}"],
    }


if __name__ == "__main__":
    import sys

    # Sweeps live under experiments/<dataset>/; default to the repo-root file.
    path = sys.argv[1] if len(sys.argv) > 1 else "./jobs/base.yaml"
    experiments = load_experiments(path)
    pipeline = build_pipeline(experiments)

    with open("generated-pipeline.yml", "w") as f:
        yaml.dump(pipeline, f, default_flow_style=False, sort_keys=False)

    print(f"✅ Generated pipeline with {len(experiments)} experiments:")
    for exp in experiments:
        print(f"   - {exp['name']}")