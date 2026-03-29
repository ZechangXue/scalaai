"""
DeepSurg-AI LLM Interpretation Module
Integrates GPT-based interpretation for annotated surgical videos
"""

__version__ = "2.0.0"
__author__ = "DeepSurg Team"

from .config import LLMConfig
from .state_exporter_optimized import OptimizedVideoStateExporter
from .frame_selector import FrameSelector
from .llm_interpreter_optimized import OptimizedLLMInterpreter

__all__ = [
    "LLMConfig",
    "OptimizedVideoStateExporter", 
    "FrameSelector",
    "OptimizedLLMInterpreter"
]

