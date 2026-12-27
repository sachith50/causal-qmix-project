# Causal-QMIX

### Causal Credit Assignment for Cooperative Multi-Agent Reinforcement Learning

Causal-QMIX is a research-oriented extension of **QMIX** for cooperative multi-agent reinforcement learning (MARL). It augments value decomposition with a learned causal structure to improve how the global team value is attributed to individual agents.

The implementation is built on the **PyMARL** framework and evaluated in the **StarCraft Multi-Agent Challenge (SMAC)** environment. See the [Acknowledgements](#acknowledgements) for original framework credit and the Causal-QMIX-specific files.

---

## Overview

In cooperative multi-agent reinforcement learning, agents receive a shared team reward, making it difficult to determine which agents and interactions were responsible for successful or unsuccessful outcomes.

**QMIX** addresses this through monotonic value function factorisation:

$$
Q_{tot} = f(Q_1, Q_2, \ldots, Q_n, s)
$$

where individual agent utilities are combined into a global action-value function.

Causal-QMIX extends this idea by introducing a learned causal component that estimates the influence of agent-level representations on the joint decision process.

The resulting architecture combines:

- Individual recurrent agent networks
- QMIX-style monotonic value decomposition
- A learned causal graph
- Causal credit-assignment weights
- Auxiliary causal learning objectives
- Temporal-difference learning
- Target networks for stable training

The goal is to provide a more structured mechanism for assigning credit among cooperating agents.

---

## Architecture

```text
                 Global State
                      |
                      v
              +---------------+
              | Causal Graph  |
              |    Learner    |
              +-------+-------+
                      |
              Causal Relationships
                      |
                      v
Agent Observations --> Individual RNN Agents
                      |
                      v
                Individual Q_i
                      |
                      v
             Causal-QMIX Mixer
                      |
                      v
                   Q_tot
                      |
                      v
                TD Learning
```

### Core Components

#### 1. Individual Agent Networks

Each agent processes its local observation using a recurrent neural network and produces an individual action-value estimate:

```text
o_i, h_i -> RNN -> Q_i(a)
```

The recurrent architecture allows agents to maintain temporal information from previous observations.

#### 2. Causal Graph Learner

The causal module learns relationships between agent representations.

Rather than treating all agents as equally responsible for the team outcome, the learned structure provides information about which agent-level representations have greater influence on the joint value.

Implemented in:

```text
src/modules/causal/causal_graph_learner.py
```

#### 3. Causal-QMIX Mixer

The individual agent values are combined using a QMIX-style monotonic mixing network.

Implemented in:

```text
src/modules/mixers/causal_qmix.py
```

The mixer incorporates the learned causal information when constructing the global value:

```text
Q_1, Q_2, ..., Q_n
        |
        v
Causal Credit Assignment
        |
        v
   QMIX Mixing Network
        |
        v
      Q_tot
```

#### 4. Causal Auxiliary Objective

In addition to the standard TD objective, the Causal-QMIX learner uses an auxiliary causal objective to encourage the learned causal representation to capture useful relationships between agents.

Implemented in:

```text
src/learners/causal_q_learner.py
```

---

## Repository Structure

```text
causal-qmix-project/
│
├── docker/
│   ├── Dockerfile
│   └── build.sh
│
├── src/
│   ├── components/
│   ├── config/
│   │   ├── algs/
│   │   │   ├── causal_qmix.yaml
│   │   │   ├── qmix.yaml
│   │   │   └── ...
│   │   ├── envs/
│   │   └── default.yaml
│   │
│   ├── controllers/
│   ├── envs/
│   ├── learners/
│   │   ├── causal_q_learner.py
│   │   ├── q_learner.py
│   │   └── ...
│   │
│   ├── modules/
│   │   ├── agents/
│   │   ├── causal/
│   │   │   └── causal_graph_learner.py
│   │   ├── critics/
│   │   └── mixers/
│   │       ├── causal_qmix.py
│   │       ├── qmix.py
│   │       └── ...
│   │
│   ├── runners/
│   ├── utils/
│   ├── main.py
│   └── run.py
│
├── .gitignore
├── install_sc2.sh
├── requirements.txt
└── README.md
```

---

## Experimental Evaluation

Causal-QMIX was evaluated against the vanilla QMIX implementation on the SMAC environment.

The experiments compared trained checkpoints using evaluation runs across multiple random seeds.

### Evaluation Results

| Algorithm | Evaluation Seeds | Evaluation Episodes | Overall Win Rate | Mean Return |
|-----------|------------------:|---------------------:|-----------------:|------------:|
| QMIX | 5 | 500 | 60% | 14.99 |
| **Causal-QMIX** | **5** | **500** | **80%** | **17.53** |

At the selected evaluation checkpoints:

- **Causal-QMIX:** 4/5 seeds achieved a 100% evaluation win rate
- **QMIX:** 3/5 seeds achieved a 100% evaluation win rate
- Causal-QMIX achieved a **+20 percentage-point** improvement in overall win rate
- Mean return improved by approximately **2.54**

These results are an initial experimental comparison rather than a claim of statistical significance. The selected checkpoints have different training timestep counts, so this comparison is not evidence of an advantage under an identical training budget. More seeds, maps, comparable checkpoint selection, raw evaluation outputs and repeated runs would be required for a rigorous generalization study.

---

## Evaluation Setup

The reported comparison used 5 evaluation seeds with 100 episodes per seed.

### Causal-QMIX

Checkpoint:

```text
35079
```

Evaluation:

```text
5 seeds
100 episodes per seed
500 total evaluation episodes
```

### QMIX

Checkpoint:

```text
40038
```

Evaluation:

```text
5 seeds
100 episodes per seed
500 total evaluation episodes
```

The evaluation script reports:

- Mean return
- Return standard deviation
- Win rate
- Dead enemies
- Dead allies
- Episode length

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/sachith50/causal-qmix-project.git
cd causal-qmix-project
```

### 2. Install dependencies

A Python virtual environment can be used:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Install StarCraft II and SMAC

```bash
bash install_sc2.sh
```

The script installs the required StarCraft II environment and SMAC maps.

---

## Running QMIX

The original QMIX implementation can be run with:

```bash
python3 src/main.py \
    --config=qmix \
    --env-config=sc2 \
    with env_args.map_name=2s3z
```

---

## Running Causal-QMIX

Run Causal-QMIX using:

```bash
python3 src/main.py \
    --config=causal_qmix \
    --env-config=sc2 \
    with env_args.map_name=2s3z
```

The algorithm configuration is located at:

```text
src/config/algs/causal_qmix.yaml
```

Environment configurations are located at:

```text
src/config/envs/
```

---

## Docker

A Docker environment is also provided.

Build the container:

```bash
cd docker
bash build.sh
```

Experiments can then be launched using:

```bash
bash run.sh $GPU python3 src/main.py \
    --config=causal_qmix \
    --env-config=sc2 \
    with env_args.map_name=2s3z
```

---

## Model Checkpoints

Causal-QMIX is configured to periodically save model checkpoints.

The relevant configuration is:

```yaml
save_model: True
save_model_interval: 5000
```

Saved models are organized by training timestep.

For example:

```text
results/
└── models/
    └── <experiment>/
        ├── 5000/
        ├── 10000/
        ├── 15000/
        └── ...
```

Training artifacts and generated results are intentionally excluded from version control through `.gitignore`.

---

## Loading a Checkpoint

A trained model can be loaded by specifying:

```text
checkpoint_path
```

in the experiment configuration.

This allows evaluation or continued training from a previously saved checkpoint.

---

## StarCraft II Version

**The StarCraft II version matters when comparing SMAC results.**

Performance is not necessarily comparable across different StarCraft II versions.

The original SMAC paper reports experiments using:

```text
SC2.4.6.2.69232
```

rather than:

```text
SC2.4.10
```

Therefore, results from different SC2 versions should not automatically be treated as directly comparable.

For the original SMAC benchmark and methodology, see:

**The StarCraft Multi-Agent Challenge**

https://arxiv.org/abs/1902.04043

---

## Research Context

Causal-QMIX is motivated by the **credit assignment problem** in cooperative MARL.

When multiple agents contribute to a shared reward, the learning algorithm must determine how much each agent's behaviour contributed to the final outcome.

The project explores whether explicitly modelling relationships between agent representations can provide a more informative credit-assignment mechanism than standard value decomposition alone.

The main research question is:

> Can learned causal relationships between agents improve credit assignment in monotonic value decomposition?

---

## Algorithms Included

The repository retains the PyMARL implementations used as the underlying MARL framework, including:

- QMIX
- COMA
- VDN
- IQL
- QTRAN

In addition, this project introduces:

- **Causal-QMIX**

---

## Citation

If you use the underlying SMAC environment or PyMARL framework, please cite the original SMAC work:

```bibtex
@article{samvelyan19smac,
  title = {{The} {StarCraft Multi-Agent Challenge}},
  author = {Mikayel Samvelyan and Tabish Rashid and Christian Schroeder de Witt
            and Gregory Farquhar and Nantas Nardelli and Tim G. J. Rudner
            and Chia-Man Hung and Philiph H. S. Torr and Jakob Foerster
            and Shimon Whiteson},
  journal = {CoRR},
  volume = {abs/1902.04043},
  year = {2019},
}
```

SMAC paper:

https://arxiv.org/abs/1902.04043

QMIX:

https://arxiv.org/abs/1803.11485

---

## Acknowledgements

This project is built on the **PyMARL** multi-agent reinforcement learning framework developed by WhiRL at the University of Oxford.

The original framework provides implementations of several cooperative MARL algorithms and the infrastructure used for experiments with SMAC.

Original PyMARL repository:

https://github.com/oxwhirl/pymarl

Causal-QMIX-specific components and modifications are contained primarily in:

```text
src/learners/causal_q_learner.py
src/modules/causal/causal_graph_learner.py
src/modules/mixers/causal_qmix.py
src/config/algs/causal_qmix.yaml
```

---

## License

The underlying PyMARL code is licensed under the **Apache License 2.0**.

See:

```text
LICENSE
```

for the applicable license terms.
