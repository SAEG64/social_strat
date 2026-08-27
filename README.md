# Belief-Guided Policy Compression in Sequential Social Decision-Making

This repository contains code and pseudonymized behavioral data associated with **Study 3** of the doctoral dissertation:

**Values, Features, and Beliefs in Adaptive Sequential Decision-Making**  
Sergej Golowin  
Heidelberg University, 2026

## Overview

The study examines how beliefs about a social partner's hidden behavioral strategy influence sequential decision-making.

Participants interacted with three computer-controlled opponents:

- All Cooperate
- Random
- All Defect

The primary computational analyses compare:

1. a normative MDP-derived Delta-Q model (see folder optimal_policy_computation),
2. a belief-dependent Delta-Q learner,
3. a compressed feature learner in which belief modulates weather and belief certainty modulates self-energy.

The compressed feature model provided the best predictive account of behavior.

## Data

The experiment included:

- Pilot sample: N = 28
- Replication sample: N = 33

The primary computational analyses are based on the replication sample.

Pseudonymized participant data are stored in:

```text
DATA_FIN/
├── pilot/
└── replication/
```

Participant identifiers use pseudonyms such as:

```text
pilot_001
replication_001
```

Original Prolific IDs and the mapping between original IDs and pseudonyms are not included in this repository.

## Repository Contents

The repository contains code for:

- task and environment definitions,
- normative MDP and optimal-policy computation,
- behavioral data loading,
- normative feature-importance analyses,
- trial-wise belief-learning models,
- hierarchical Bayesian model comparison,
- generative policy-compression simulations.

## Selecting the Dataset

In the data-loading script, select either:

```python
sample = "pilot"
```

or:

```python
sample = "replication"
```

Use the replication sample to reproduce the primary Study 3 analyses.

## Requirements

Main Python packages include:

```text
numpy
pandas
scipy
matplotlib
seaborn
pymc
arviz
scikit-learn
statsmodels
```

## Running the Repository

Clone the repository:

```bash
git clone https://github.com/SAEG64/social_strat.git
cd social_strat
```

Install the required Python packages and run the analysis scripts in the order indicated by their filenames.

## Preregistration

The replication study was preregistered before data collection:

https://osf.io/38evf/

## Citation

Golowin, S. (2026).  
**Values, Features, and Beliefs in Adaptive Sequential Decision-Making.**  
Doctoral dissertation, Heidelberg University.

## Data Privacy

Only pseudonymized analysis data are included. Original participant identifiers and directly identifying recruitment data are excluded.
