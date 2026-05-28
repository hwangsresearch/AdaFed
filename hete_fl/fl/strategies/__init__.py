"""FL Strategy registry."""

from hete_fl.fl.strategies.fedavg import FedAvgPartial
from hete_fl.fl.strategies.fedprox import FedProxPartial
from hete_fl.fl.strategies.scaffold import SCAFFOLDPartial
from hete_fl.fl.strategies.fedmd import FedMD
from hete_fl.fl.strategies.feddf import FedDF
from hete_fl.fl.strategies.adafed import AdaFedPartial

STRATEGY_REGISTRY = {
    "fedavg": FedAvgPartial,
    "fedprox": FedProxPartial,
    "scaffold": SCAFFOLDPartial,
    "fedmd": FedMD,
    "feddf": FedDF,
    "adafed": AdaFedPartial,
}
