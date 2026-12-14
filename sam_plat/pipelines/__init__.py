"""Pipelines runnable via `run.py <name>`; the default config is configs/<name>.yaml."""

from sam_plat.pipelines.damage import damage_pipeline
from sam_plat.pipelines.damage_feedback import damage_feedback_pipeline
from sam_plat.pipelines.detector import detector_pipeline
from sam_plat.pipelines.detector_feedback import detector_feedback_pipeline
from sam_plat.pipelines.monitor import monitor_pipeline
from sam_plat.pipelines.smoke import smoke_pipeline
from sam_plat.pipelines.train import train_pipeline

PIPELINES = {
    "damage": damage_pipeline,
    "damage-feedback": damage_feedback_pipeline,
    "detector": detector_pipeline,
    "detector-feedback": detector_feedback_pipeline,
    "monitor": monitor_pipeline,
    "smoke": smoke_pipeline,
    "train": train_pipeline,
}

__all__ = ["PIPELINES"]
