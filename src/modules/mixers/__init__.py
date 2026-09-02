from .qmix import QMixer
from .vdn import VDNMixer
from .causal_qmix import CausalQMixer

REGISTRY = {}

REGISTRY["qmix"] = QMixer
REGISTRY["vdn"] = VDNMixer
REGISTRY["causal_qmix"] = CausalQMixer