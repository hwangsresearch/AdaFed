"""
Autonomous driving model implementations.

Model registry and factory for creating model agents.
"""

import importlib

from hete_fl.models.basic_driving_agent import BasicDrivingAgent

# Model registry: name -> (module_path, class_name)
MODEL_REGISTRY = {
    "TCP": ("hete_fl.models.tcp.tcp_agent", "TCPAgent"),
    "TransFuser": ("hete_fl.models.transfuser.transfuser_agent", "TransFuserAgent"),
    "InterFuser": ("hete_fl.models.interfuser.interfuser_agent", "InterFuserAgent"),
    "LAV": ("hete_fl.models.lav.lav_agent", "LAVAgent"),
    "ReasonNet": ("hete_fl.models.reasonnet.reasonnet_agent", "ReasonNetAgent"),
    "VAD": ("hete_fl.models.vad.vad_agent", "VADAgent"),
    "UniAD": ("hete_fl.models.uniad.uniad_agent", "UniADAgent"),
}


def create_agent(model_name: str, device: str = "cuda") -> BasicDrivingAgent:
    """
    Create a model agent by name.

    Args:
        model_name: One of MODEL_REGISTRY keys
        device: "cuda" or "cpu"

    Returns:
        Initialized agent (model built but not yet setup with vehicle)
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )

    module_path, class_name = MODEL_REGISTRY[model_name]
    module = importlib.import_module(module_path)
    agent_cls = getattr(module, class_name)
    return agent_cls(model_name=model_name, device=device)
