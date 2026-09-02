from .q_learner import QLearner
from .coma_learner import COMALearner
from .qtran_learner import QLearner as QTranLearner
from .causal_q_learner import CausalQLearner



REGISTRY = {}

REGISTRY["causal_q_learner"] = CausalQLearner
REGISTRY["q_learner"] = QLearner
REGISTRY["coma_learner"] = COMALearner
REGISTRY["qtran_learner"] = QTranLearner
