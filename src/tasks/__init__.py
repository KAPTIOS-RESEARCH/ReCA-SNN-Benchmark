from src.models.registry import Registry

TASK_REGISTRY = Registry("task")

from .classification import ClassificationTask
