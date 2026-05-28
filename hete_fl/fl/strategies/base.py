"""
Base strategy interface for Federated Learning.

All FL strategies inherit from BaseStrategy and implement:
  - pre_round: prepare data/kwargs for local training
  - aggregate: aggregate after local training
"""

from abc import ABC, abstractmethod

from hete_fl.fl.client import FLClient


class BaseStrategy(ABC):
    """Abstract base class for FL strategies."""

    def __init__(self, clients: list[FLClient], **kwargs):
        self.clients = clients
        self.client_map = {c.model_name: c for c in clients}

    @abstractmethod
    def get_strategy_name(self) -> str:
        """Return strategy name for logging/filenames."""
        ...

    @abstractmethod
    def pre_round(self, round_num: int) -> dict[str, dict]:
        """
        Prepare for a round of local training.

        Returns:
            {model_name: kwargs_for_local_train}
            These kwargs are passed to client.local_train(**kwargs).
        """
        ...

    @abstractmethod
    def aggregate(self, round_num: int) -> None:
        """
        Aggregate client models after local training.
        Typically: extract weights → average → inject back.
        """
        ...

    def post_round(self, round_num: int) -> dict:
        """Optional post-round processing. Returns extra metrics."""
        return {}
