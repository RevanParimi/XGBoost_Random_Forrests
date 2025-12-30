"""
Pipelines module
"""
from pipelines.train_pipeline import MLPipeline
from pipelines.inference_pipeline import InferencePipeline

__all__ = ['MLPipeline', 'InferencePipeline']