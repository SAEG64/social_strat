#!/usr/bin/env python3
# %% FILE HEADER
"""

Description: Bayesian analysis script using PyMC.
Dependencies: pymc, arviz, numpy
Python Version: 3.10.17

---------------------------------------------------------------------------

Hierarchical belief-learning models implemented in PyMC to examine how
participants adapt their decision policies during repeated interactions
with different social partners.

The models assume that participants learn beliefs about an opponent's
probability of cooperation through trial-by-trial prediction-error learning.
These beliefs are then propagated into competing decision representations
that generate choice behavior.

Two alternative computational accounts are evaluated:

1. Belief-based ΔQ model

   * Learned beliefs are combined with state-action values from a normative
     Markov Decision Process (MDP).

   * Trial-wise decision values are computed as:

     ```
     ΔQ = Q(cooperate) − Q(defect)
     ```

   * Choices are modeled as a function of ΔQ and a ΔQ × Trial interaction,
     allowing alignment with the normative policy to change over experience.

2. Belief-based feature model

   * Learned beliefs are transformed into a compressed feature
     representation motivated by normative feature importance analyses.
   * The model uses:
     belief × weather
     certainty × energy
     as decision features.
   * Choices are modeled as a function of these features and their
     interactions with trial number, allowing feature-based policy
     alignment to change over experience.

Both models employ hierarchical Bayesian estimation with partial pooling
across subject-agent pairs, allowing individual differences in belief
updating and policy implementation while estimating group-level learning
effects.

Model comparison is used to evaluate whether behavior is better explained
by a belief-based normative value representation (ΔQ) or by a compressed
feature-based decision policy derived from the same learned beliefs.

"""

# %%
# -------- PREPROCESSING --------
# ===============================
# %% Specifications
"""
Creates a long-format dataframe suitable for:

1. Trial-wise belief updating
2. Mapping pure MDP state-action values to each trial
3. Computing belief-weighted action values later inside PyMC
4. Hierarchical mixture model

Output columns:
---------------
subj_idx
agent_idx
trial_idx
participant_choice
opponent_choice

R
S
Tpay
P

state_self
weather_type
day_idx

current_energy_participant
current_energy_agent

"""

# %% Get data
# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import pandas as pd

# =============================================================================
# LOAD DATA
# =============================================================================

from strat_1_extract_data import dat_REV

# %% Compute pure MDP with naive prior
# =============================================================================
# GET PURE MDP VALUES
# =============================================================================
# ----------------------------------------------------
def get_success_probability(weather, outcome, one_dead=False):
    """Get MDP success probability based on weather and outcome (numpy version)."""
    # Weather-dependent base success probabilities
    if weather == 1:  # Good weather
        p_success_base = 0.4
    else:  # Bad weather
        p_success_base = 0.2
        
    if outcome == 'R' and one_dead == False:  # Joint foraging (mutual cooperation)
        return min(p_success_base * 2, 0.8)  # Joint bonus, capped
    else:  # Individual foraging or punishment
        return p_success_base

def compute_transition_probabilities():

    n_states = 9
    n_weather = 2
    n_days = 3

    R, S, T, P = 0, 1, 2, 3

    X_enc = [R, S, T, P]
    Y_enc = [R, T, S, P]

    gains = [1, 0, 1, -1]
    costs = [-1, -2, 1, -1]

    trans = np.zeros(
        (n_states, n_states, n_weather, n_days, 4),
        dtype=np.float32
    )

    def encode(p_energy, a_energy):
        return p_energy * 3 + a_energy

    for state in range(n_states):

        p_e = state // 3
        a_e = state % 3

        for weather in range(n_weather):

            for day in range(n_days):

                # =====================================================
                # BOTH DEAD
                # =====================================================

                if p_e == 0 and a_e == 0:

                    trans[state, 0, weather, day, :] = 1.0
                    continue

                # =====================================================
                # BOTH ALIVE
                # =====================================================

                if p_e > 0 and a_e > 0:

                    for outcome in range(4):

                        x_enc = X_enc[outcome]
                        y_enc = Y_enc[outcome]

                        x_prob = ["R","S","T","P"][x_enc]

                        # historical special case
                        if x_prob == "T":
                            x_prob = "S"

                        p = get_success_probability(
                            weather,
                            x_prob,
                            one_dead=False
                        )

                        # SUCCESS

                        p_succ = np.clip(
                            p_e + gains[x_enc],
                            0,
                            2
                        )

                        a_succ = np.clip(
                            a_e + gains[y_enc],
                            0,
                            2
                        )

                        succ_idx = encode(
                            p_succ,
                            a_succ
                        )

                        # FAILURE

                        p_fail = np.clip(
                            p_e + costs[x_enc],
                            0,
                            2
                        )

                        a_fail = np.clip(
                            a_e + costs[y_enc],
                            0,
                            2
                        )

                        fail_idx = encode(
                            p_fail,
                            a_fail
                        )

                        trans[
                            state,
                            succ_idx,
                            weather,
                            day,
                            outcome
                        ] += p

                        trans[
                            state,
                            fail_idx,
                            weather,
                            day,
                            outcome
                        ] += (1.0 - p)

                    continue

                # =====================================================
                # AGENT DEAD
                # =====================================================

                if a_e == 0:

                    gain = 1
                    cost = -1

                    p_s = get_success_probability(
                        weather,
                        "S",
                        one_dead=True
                    )

                    p_p = get_success_probability(
                        weather,
                        "P",
                        one_dead=True
                    )

                    # ---------- R ----------

                    succ = encode(
                        np.clip(p_e + gain,0,2),
                        0
                    )

                    fail = encode(
                        np.clip(p_e + cost,0,2),
                        0
                    )

                    trans[state,succ,weather,day,R] += p_s
                    trans[state,fail,weather,day,R] += 1-p_s

                    # ---------- S ----------

                    trans[state,succ,weather,day,S] += p_s
                    trans[state,fail,weather,day,S] += 1-p_s

                    # ---------- T ----------

                    trans[state,fail,weather,day,T] = 1.0

                    # ---------- P ----------

                    trans[state,fail,weather,day,P] = 1.0

                    continue

                # =====================================================
                # PARTICIPANT DEAD
                # =====================================================

                if p_e == 0:

                    gain = 1
                    cost = -1

                    p_s = get_success_probability(
                        weather,
                        "S",
                        one_dead=True
                    )

                    p_p = get_success_probability(
                        weather,
                        "P",
                        one_dead=True
                    )

                    # ---------- R ----------

                    succ = encode(
                        0,
                        np.clip(a_e + gain,0,2)
                    )

                    fail = encode(
                        0,
                        np.clip(a_e + cost,0,2)
                    )

                    trans[state,succ,weather,day,R] += p_s
                    trans[state,fail,weather,day,R] += 1-p_s

                    # ---------- T ----------
                    # note Y_enc swap

                    trans[state,succ,weather,day,T] += p_s
                    trans[state,fail,weather,day,T] += 1-p_s

                    # ---------- S ----------

                    trans[state,fail,weather,day,S] = 1.0

                    # ---------- P ----------

                    trans[state,fail,weather,day,P] = 1.0

    return trans

def pure_MDP():

    trans_mat_pure = np.array(
        compute_transition_probabilities()
    )

    # (state, weather, day+1, outcome)
    # outcomes:
    # 0 = CC (R)
    # 1 = CD (S)
    # 2 = DC (T)
    # 3 = DD (P)

    q_table_pure = np.zeros(
        (9, 2, 4, 4),
        dtype=np.float32
    )

    # death states
    q_table_pure[:3, :, :, :] = -1.0

    for update_day in range(2, -1, -1):

        next_day_idx = update_day + 1

        # =====================================================
        # Random-AGENT VALUE FUNCTION
        # =====================================================

        qc_weather = (
            0.5 * q_table_pure[:, :, next_day_idx, 0]
            +
            0.5 * q_table_pure[:, :, next_day_idx, 1]
        )

        qd_weather = (
            0.5 * q_table_pure[:, :, next_day_idx, 2]
            +
            0.5 * q_table_pure[:, :, next_day_idx, 3]
        )

        v_next = np.mean(
            np.maximum(
                qc_weather,
                qd_weather
            ),
            axis=1
        )

        # =====================================================
        # TRANSITIONS
        # =====================================================

        R_trans = trans_mat_pure[:, :, :, update_day, 0]
        S_trans = trans_mat_pure[:, :, :, update_day, 1]
        T_trans = trans_mat_pure[:, :, :, update_day, 2]
        P_trans = trans_mat_pure[:, :, :, update_day, 3]

        # =====================================================
        # EXPECTED FUTURE VALUES
        # =====================================================

        exp_R = np.sum(
            R_trans * v_next[None, :, None],
            axis=1
        )

        exp_S = np.sum(
            S_trans * v_next[None, :, None],
            axis=1
        )

        exp_T = np.sum(
            T_trans * v_next[None, :, None],
            axis=1
        )

        exp_P = np.sum(
            P_trans * v_next[None, :, None],
            axis=1
        )

        # =====================================================
        # STORE OUTCOME-SPECIFIC VALUES
        # =====================================================

        q_table_pure[:, :, update_day, 0] = exp_R
        q_table_pure[:, :, update_day, 1] = exp_S
        q_table_pure[:, :, update_day, 2] = exp_T
        q_table_pure[:, :, update_day, 3] = exp_P
        # Absorbing death states
        q_table_pure[:3, :, update_day, :] = -1.0

    return q_table_pure, trans_mat_pure


mdp_q_table, trans_mat_pure = pure_MDP()

# mdp_q_table shape:
# (state, weather, day, payoff)
#
# payoff order:
# 0 = R
# 1 = S
# 2 = T
# 3 = P

# %% Map pure MDP values to trial data
# =============================================================================
# BASIC CLEANING
# =============================================================================

df = dat_REV.copy()

required_cols = [

    "subj_nr",
    "agent_type",

    "participant_forages",
    "agent_forages",

    "current_energy_participant",
    "current_energy_agent",

    "current_day",
    "weather_type",

    "forest_nr"

]

missing = [c for c in required_cols if c not in df.columns]

if len(missing) > 0:
    raise ValueError(f"Missing columns: {missing}")

# =============================================================================
# SUBJECT INDEX
# =============================================================================

df["subj_idx"] = (
    pd.Categorical(df["subj_nr"])
    .codes
    .astype("int32")
)

# =============================================================================
# AGENT INDEX
# =============================================================================

agent_map = {
    "allC": 0,
    "rand": 1,
    "allD": 2,
}

df["agent_idx"] = (
    df["agent_type"]
    .map(agent_map)
    .astype("int32")
)

# =============================================================================
# WEATHER NORMALIZATION
# =============================================================================

def normalize_weather(x):

    if pd.isna(x):
        return np.nan

    if isinstance(x, str):

        x = x.lower().strip()

        if x in ["good", "sunny"]:
            return 1

        if x in ["bad", "rainy"]:
            return 0

    return int(x)

df["weather_type"] = (
    df["weather_type"]
    .apply(normalize_weather)
    .astype("int32")
)

# =============================================================================
# DAY INDEX
# =============================================================================

# MDP:
# day 1 -> 0
# day 2 -> 1
# day 3 -> 2

df["day_idx"] = (
    df["current_day"]
    .astype(int)
    - 1
).clip(0, 2)

# =============================================================================
# JOINT STATE INDEX
# =============================================================================

df["current_energy_participant"] = (
    df["current_energy_participant"]
    .astype(int)
)

df["current_energy_agent"] = (
    df["current_energy_agent"]
    .astype(int)
)

df["state_self"] = (

    df["current_energy_participant"] * 3
    + df["current_energy_agent"]

).astype("int32")

# =============================================================================
# SAFETY CHECKS
# =============================================================================

assert df["state_self"].between(0, 8).all()
assert df["weather_type"].between(0, 1).all()
assert df["day_idx"].between(0, 2).all()

# =============================================================================
# SORT TRUE TRIAL ORDER
# =============================================================================

df = (

    df
    .sort_values(
        [
            "subj_idx",
            "agent_idx",
            "forest_nr",
            "current_day"
        ]
    )
    .reset_index(drop=True)

)

# =============================================================================
# TRIAL INDEX WITHIN SUBJECT × AGENT
# =============================================================================

df["trial_idx"] = (

    df
    .groupby(
        [
            "subj_idx",
            "agent_idx"
        ]
    )
    .cumcount()

)

# =============================================================================
# SEQUENCE STARTS
# =============================================================================

df["new_sequence"] = (
    df["trial_idx"] == 0
).astype("int8")

# =============================================================================
# UNIQUE SEQUENCE ID
# =============================================================================

df["sequence_id"] = (

    df.groupby(
        [
            "subj_idx",
            "agent_idx"
        ]
    )
    .ngroup()

).astype("int32")

# =============================================================================
# GLOBAL OBSERVATION INDEX
# =============================================================================

df["obs_idx"] = np.arange(len(df), dtype="int32")

# =============================================================================
# EXTRACT PURE MDP PAYOFFS
# =============================================================================

def extract_payoffs(row):

    s = int(row["state_self"])
    w = int(row["weather_type"])
    d = int(row["day_idx"])

    if (
        s < 0 or s >= mdp_q_table.shape[0]
        or w < 0 or w >= mdp_q_table.shape[1]
        or d < 0 or d >= 3
    ):
        return np.array([np.nan] * 4, dtype="float32")

    return mdp_q_table[s, w, d].astype("float32")

qvals = np.stack(
    df.apply(
        extract_payoffs,
        axis=1
    )
)

# =============================================================================
# MAP STATE-ACTION VALUES
# =============================================================================

df["R"]    = qvals[:, 0]
df["S"]    = qvals[:, 1]
df["Tpay"] = qvals[:, 2]
df["P"]    = qvals[:, 3]

# =============================================================================
# CHOICE VARIABLES
# =============================================================================

df["participant_choice"] = (
    df["participant_forages"]
    .astype("int8")
)

df["opponent_choice"] = (
    df["agent_forages"]
    .astype("int8")
)

# =============================================================================
# DROP FAILED MAPPINGS
# =============================================================================

df = (
    df
    .dropna(
        subset=[
            "R",
            "S",
            "Tpay",
            "P"
        ]
    )
    .reset_index(drop=True)
)

# =============================================================================
# MODEL DATAFRAME
# =============================================================================

df_model = df[

    [

        "obs_idx",

        "subj_idx",
        "agent_idx",
        "sequence_id",

        "trial_idx",
        "new_sequence",

        "participant_choice",
        "opponent_choice",

        "state_self",

        "current_energy_participant",
        "current_energy_agent",

        "weather_type",
        "day_idx",

        "R",
        "S",
        "Tpay",
        "P"

    ]

].copy()

# =============================================================================
# SUMMARY
# =============================================================================

print("\n==========================")
print("MODEL DATA PREP COMPLETE")
print("==========================")

print("Observations :", len(df_model))
print("Subjects     :", df_model["subj_idx"].nunique())
print("Agents       :", df_model["agent_idx"].nunique())
print("Sequences    :", df_model["sequence_id"].nunique())

print("\nMapped payoffs:")
print(df_model[["R","S","Tpay","P"]].describe())

# =============================================================================
# SANITY CHECKS
# =============================================================================

print("\n==============================")
print("MIXTURE MODEL PREPROCESSING")
print("==============================")

print("Subjects:", df_model["subj_idx"].nunique())
print("Agents:", df_model["agent_idx"].nunique())
print("Sequences:", df_model["sequence_id"].nunique())
print("Trials:", len(df_model))

print("\nTrial counts per agent:")
print(
    df_model
    .groupby("agent_idx")
    .size()
)

print("\nMissing values:")
print(
    df_model.isna().sum()
)

print("\nPreview:")
print(df_model.head())

# =============================================================================
# VERIFY BELIEF RESET STRUCTURE
# =============================================================================

print("\nTrial index minima per sequence:")
print(
    df_model
    .groupby("sequence_id")
    ["trial_idx"]
    .min()
    .value_counts()
)

print("\nTrial index maxima per sequence:")
print(
    df_model
    .groupby("sequence_id")
    ["trial_idx"]
    .max()
    .describe()
)

# =============================================================================
# ARRAYS FOR PYMC
# =============================================================================

# Choice data
y = (
    df_model["participant_choice"]
    .values
    .astype("int8")
)

opp_choice = (
    df_model["opponent_choice"]
    .values
    .astype("int8")
)

# Hierarchical indices
subj_idx = (
    df_model["subj_idx"]
    .values
    .astype("int32")
)

agent_idx = (
    df_model["agent_idx"]
    .values
    .astype("int32")
)

sequence_id = (
    df_model["sequence_id"]
    .values
    .astype("int32")
)

# Trial structure
trial_idx = (
    df_model["trial_idx"]
    .values
    .astype("int32")
)

new_sequence = (
    df_model["new_sequence"]
    .values
    .astype("int8")
)

obs_idx = (
    df_model["obs_idx"]
    .values
    .astype("int32")
)

# MDP state-action values
R = (
    df_model["R"]
    .values
    .astype("float32")
)

S = (
    df_model["S"]
    .values
    .astype("float32")
)

Tpay = (
    df_model["Tpay"]
    .values
    .astype("float32")
)

P = (
    df_model["P"]
    .values
    .astype("float32")
)

# =============================================================================
# SEQUENCE INFORMATION
# =============================================================================

seq_lengths = (
    df_model
    .groupby("sequence_id")
    .size()
    .values
    .astype("int32")
)

# =============================================================================
# DIMENSIONS
# =============================================================================

n_subj = len(np.unique(subj_idx))
n_agents = len(np.unique(agent_idx))
n_sequences = len(np.unique(sequence_id))
n_trials = len(y)

# =============================================================================
# MDP MAPPING DIAGNOSTIC
# =============================================================================

# Simple diagnostic to verify mapped values vary
deltaQ_test = (
    (R + S) / 2.0
    -
    (Tpay + P) / 2.0
)

print("\n===================================")
print("STATE-ACTION VALUE DIAGNOSTICS")
print("===================================")

print("R range    :", np.min(R), np.max(R))
print("S range    :", np.min(S), np.max(S))
print("T range    :", np.min(Tpay), np.max(Tpay))
print("P range    :", np.min(P), np.max(P))

print("\nApproximate ΔQ range:")
print("min :", np.min(deltaQ_test))
print("max :", np.max(deltaQ_test))
print("mean:", np.mean(deltaQ_test))
print("sd  :", np.std(deltaQ_test))

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n===================================")
print("READY FOR PYMC MIXTURE MODEL")
print("===================================")

print(f"Subjects   : {n_subj}")
print(f"Agents     : {n_agents}")
print(f"Sequences  : {n_sequences}")
print(f"Trials     : {n_trials}")

print("\nArray shapes:")
print("y            :", y.shape)
print("opp_choice   :", opp_choice.shape)
print("subj_idx     :", subj_idx.shape)
print("agent_idx    :", agent_idx.shape)
print("sequence_id  :", sequence_id.shape)
print("trial_idx    :", trial_idx.shape)
print("R            :", R.shape)
print("S            :", S.shape)
print("Tpay         :", Tpay.shape)
print("P            :", P.shape)

print("\n✓ Ready for PyMC model.")

# %% Check if MDP values correct
# =============================================================================
# VALIDATE MDP MAPPING AGAINST ORIGINAL OP_V
# =============================================================================

df_check = df.copy()

# only Random opponent
df_check = df_check[df_check["agent_type"] == "rand"].copy()

# reconstructed ΔQ from mapped state-action values
df_check["deltaQ_test"] = (
    (0.5 * df_check["R"] + 0.5 * df_check["S"]) / 2.0
    -
    (0.5 * df_check["Tpay"] + 0.5 * df_check["P"]) / 2.0
)

# difference from original OP_V
df_check["diff"] = (
    df_check["deltaQ_test"]
    -
    df_check["OP_V"]
)

print("\n===================================")
print("OP_V VALIDATION")
print("===================================")

print("N =", len(df_check))

print("\nDifference summary:")
print(df_check["diff"].describe())

print("\nMaximum absolute difference:")
print(np.abs(df_check["diff"]).max())

print("\nCorrelation:")
print(
    np.corrcoef(
        df_check["deltaQ_test"],
        df_check["OP_V"]
    )[0,1]
)

print("\nUnique differences:")
print(
    np.unique(
        np.round(
            df_check["diff"],
            10
        )
    )[:20]
)

# %%
# -------- CHECK NORMATIVE FEATURE IMPORTANCE --------
# ====================================================
# %% ANALYSIS 1A: NORMATIVE VALUE GEOMETRY
# =============================================================================
#
# Goal:
# Quantify how the importance of Weather, Energy Self,
# Energy Other, and Day changes as a function of belief.
#
# This analysis is purely normative.
# No participant data are used.
#
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# RECONSTRUCT FULL FEATURE SPACE
# =============================================================================

Y = mdp_q_table

# mdp_q_table shape:
# (state=9, weather=2, day=4, payoff=4)

days = [0, 1, 2]

# states:
#
# participant energy:
# 1,2
#
# agent energy:
# 1,2
#
# state mapping:
#
# 4=(1,1)
# 5=(1,2)
# 7=(2,1)
# 8=(2,2)

state_idx = [4, 5, 7, 8]

Q = np.take(
    Y,
    state_idx,
    axis=0
)

Q = np.take(
    Q,
    days,
    axis=2
)

# reshape:

Q = Q.reshape(
    2,  # energy self
    2,  # energy other
    2,  # weather
    3,  # day
    4   # payoff
)

# =============================================================================
# PAYOFF TABLES
# =============================================================================

iR, iS, iT, iP = 0, 1, 2, 3

Q_R = Q[..., iR]
Q_S = Q[..., iS]
Q_T = Q[..., iT]
Q_P = Q[..., iP]

# =============================================================================
# IMPORTANCE FUNCTION
# =============================================================================

def axis_importance(arr):

    arr = np.asarray(arr)

    total_var = np.var(arr)

    if total_var <= 0:

        return dict(

            energy_self=np.nan,

            energy_other=np.nan,

            weather=np.nan,

            day=np.nan,

            total_var=np.nan

        )

    es_means = arr.mean(axis=(1,2,3))
    eo_means = arr.mean(axis=(0,2,3))
    w_means  = arr.mean(axis=(0,1,3))
    d_means  = arr.mean(axis=(0,1,2))

    return dict(

        energy_self=
            np.var(es_means)
            /
            total_var,

        energy_other=
            np.var(eo_means)
            /
            total_var,

        weather=
            np.var(w_means)
            /
            total_var,

        day=
            np.var(d_means)
            /
            total_var,

        total_var=
            total_var

    )

# =============================================================================
# BELIEF LINSPACE
# =============================================================================

belief_grid = np.linspace(
    0,
    1,
    201
)

rows = []

for belief in belief_grid:

    q_coop = (

        belief * Q_R

        +

        (1 - belief) * Q_S

    )

    q_defect = (

        belief * Q_T

        +

        (1 - belief) * Q_P

    )

    delta_q = (

        q_coop
        -
        q_defect

    )

    imp = axis_importance(
        delta_q
    )

    rows.append(

        dict(
            belief=belief,
            **imp
        )

    )

normative_df = pd.DataFrame(rows)

# =============================================================================
# NORMALIZED IMPORTANCE
# =============================================================================

feature_cols = [

    "energy_self",
    "energy_other",
    "weather",
    "day"

]

normative_df[
    feature_cols
] = (

    normative_df[
        feature_cols
    ]

    .div(

        normative_df[
            feature_cols
        ].sum(axis=1),

        axis=0

    )

)

# =============================================================================
# DOMINANT FEATURE
# =============================================================================

normative_df["dominant_feature"] = (

    normative_df[
        feature_cols
    ]

    .idxmax(axis=1)

)

# =============================================================================
# REPORT TRANSITIONS
# =============================================================================

transitions = (

    normative_df["dominant_feature"]

    !=

    normative_df["dominant_feature"].shift()

)

transition_df = normative_df.loc[
    transitions,
    [
        "belief",
        "dominant_feature"
    ]
]

print("\n===================================")
print("NORMATIVE POLICY GEOMETRY")
print("===================================")

print(
    transition_df
)

# =============================================================================
# PLOT 1
# IMPORTANCE TRAJECTORIES
# =============================================================================

fig, ax = plt.subplots(
    figsize=(8,6)
)

for feature in feature_cols:

    ax.plot(

        normative_df["belief"],

        normative_df[feature],

        linewidth=4,

        label=feature.replace(
            "_",
            " "
        ).title()

    )

ax.set_xlabel(
    "Belief",
    fontsize=18,

)

ax.set_ylabel(
    "Relative Importance",
    fontsize=18,

)

ax.set_title(
    "Normative Feature Importance Across Beliefs",
    fontsize=20,

)

ax.legend(
    frameon=False
)

ax.grid(
    alpha=.3
)

plt.tight_layout()
plt.show()

# =============================================================================
# PLOT 2
# DOMINANT FEATURE PHASE DIAGRAM
# =============================================================================

feature_map = {

    "weather":0,

    "energy_self":1,

    "energy_other":2,

    "day":3

}

winner = (

    normative_df[
        "dominant_feature"
    ]

    .map(feature_map)

)

fig, ax = plt.subplots(
    figsize=(8,2)
)

ax.scatter(

    normative_df["belief"],

    winner,

    s=25

)

ax.set_yticks(
    [0,1,2,3]
)

ax.set_yticklabels(

    [
        "Weather",
        "Energy Self",
        "Energy Other",
        "Day"
    ]

)

ax.set_xlabel(
    "Belief",
    fontsize=16,

)

ax.set_title(
    "Dominant Normative Feature",
    fontsize=18,

)

plt.tight_layout()
plt.show()

# =============================================================================
# SAVE FOR LATER ANALYSES
# =============================================================================

normative_importance = normative_df.copy()

# %% ANALYSIS 1B: CERTAINTY-PROJECTED NORMATIVE FEATURE IMPORTANCE
# =============================================================================
#
# Goal:
# Quantify how normative feature importance changes as a function of
# belief certainty.
#
# Certainty is defined on a normalized [0, 1] scale:
#
#     certainty = 2 * |belief - 0.5|
#
# Thus:
#
#     certainty = 0  -> maximal uncertainty (belief = 0.5)
#     certainty = 1  -> maximal certainty   (belief = 0 or 1)
#
# For each certainty value c:
#
#     b_low  = 0.5 - c/2
#     b_high = 0.5 + c/2
#
# and then averaged:
#
#     FI(c) = 0.5 * FI(b_low) + 0.5 * FI(b_high)
#
# This produces an unsigned, certainty-projected feature-importance profile.
#
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# RECONSTRUCT FULL FEATURE SPACE
# =============================================================================

Y = mdp_q_table

# mdp_q_table shape:
# (state=9, weather=2, day=4, payoff=4)

days = [0, 1, 2]

# Alive states only:
#
# 4 = (self energy 1, other energy 1)
# 5 = (self energy 1, other energy 2)
# 7 = (self energy 2, other energy 1)
# 8 = (self energy 2, other energy 2)

state_idx = [4, 5, 7, 8]

Q = np.take(
    Y,
    state_idx,
    axis=0
)

Q = np.take(
    Q,
    days,
    axis=2
)

Q = Q.reshape(
    2,  # energy self
    2,  # energy other
    2,  # weather
    3,  # day
    4   # payoff
)

# =============================================================================
# PAYOFF TABLES
# =============================================================================

iR, iS, iT, iP = 0, 1, 2, 3

Q_R = Q[..., iR]
Q_S = Q[..., iS]
Q_T = Q[..., iT]
Q_P = Q[..., iP]

# =============================================================================
# IMPORTANCE FUNCTION
# =============================================================================

def axis_importance(arr):

    arr = np.asarray(arr)

    total_var = np.var(arr)

    if total_var <= 0:

        return dict(

            energy_self=np.nan,
            energy_other=np.nan,
            weather=np.nan,
            day=np.nan,
            total_var=np.nan

        )

    es_means = arr.mean(axis=(1, 2, 3))
    eo_means = arr.mean(axis=(0, 2, 3))
    w_means  = arr.mean(axis=(0, 1, 3))
    d_means  = arr.mean(axis=(0, 1, 2))

    return dict(

        energy_self=
            np.var(es_means)
            /
            total_var,

        energy_other=
            np.var(eo_means)
            /
            total_var,

        weather=
            np.var(w_means)
            /
            total_var,

        day=
            np.var(d_means)
            /
            total_var,

        total_var=
            total_var

    )

# =============================================================================
# HELPER: FEATURE IMPORTANCE AT ONE BELIEF VALUE
# =============================================================================

def compute_importance_at_belief(belief):

    q_coop = (
        belief * Q_R
        +
        (1.0 - belief) * Q_S
    )

    q_defect = (
        belief * Q_T
        +
        (1.0 - belief) * Q_P
    )

    delta_q = (
        q_coop
        -
        q_defect
    )

    return axis_importance(delta_q)

# =============================================================================
# CERTAINTY LINSPACE
# =============================================================================

certainty_grid = np.linspace(
    0,
    1.0,
    101
)

rows = []

feature_cols = [
    "energy_self",
    "energy_other",
    "weather",
    "day"
]

for certainty in certainty_grid:

    belief_distance = certainty / 2.0

    belief_low = 0.5 - belief_distance
    belief_high = 0.5 + belief_distance

    imp_low = compute_importance_at_belief(
        belief_low
    )

    imp_high = compute_importance_at_belief(
        belief_high
    )

    # -----------------------------------------------------------------
    # Average the two symmetric belief states around 0.5.
    # This removes belief direction and preserves certainty magnitude.
    # -----------------------------------------------------------------

    row = {
        "certainty": certainty,
        "belief_distance": belief_distance,
        "belief_low": belief_low,
        "belief_high": belief_high
    }

    for feature in feature_cols:

        row[feature] = 0.5 * (
            imp_low[feature]
            +
            imp_high[feature]
        )

    row["total_var_low"] = imp_low["total_var"]
    row["total_var_high"] = imp_high["total_var"]
    row["total_var_mean"] = 0.5 * (
        imp_low["total_var"]
        +
        imp_high["total_var"]
    )

    rows.append(row)

certainty_df = pd.DataFrame(rows)

# =============================================================================
# NORMALIZED IMPORTANCE
# =============================================================================

certainty_df[
    feature_cols
] = (

    certainty_df[
        feature_cols
    ]

    .div(

        certainty_df[
            feature_cols
        ].sum(axis=1),

        axis=0

    )

)

# =============================================================================
# DOMINANT FEATURE
# =============================================================================

certainty_df["dominant_feature"] = (

    certainty_df[
        feature_cols
    ]

    .idxmax(axis=1)

)

# =============================================================================
# REPORT TRANSITIONS
# =============================================================================

transitions = (

    certainty_df["dominant_feature"]

    !=

    certainty_df["dominant_feature"].shift()

)

certainty_transition_df = certainty_df.loc[
    transitions,
    [
        "certainty",
        "belief_low",
        "belief_high",
        "dominant_feature"
    ]
]

print("\n===============================================")
print("CERTAINTY-PROJECTED NORMATIVE FEATURE GEOMETRY")
print("===============================================")

print(
    certainty_transition_df
)

# =============================================================================
# PLOT 1
# CERTAINTY-PROJECTED IMPORTANCE TRAJECTORIES
# =============================================================================

fig, ax = plt.subplots(
    figsize=(8, 6)
)

plot_order = [
    "energy_self",
    "energy_other",
    "weather",
    "day"
]

label_map = {
    "energy_self": "Energy Self",
    "energy_other": "Energy Other",
    "weather": "Weather",
    "day": "Day"
}

for feature in plot_order:

    ax.plot(

        certainty_df["certainty"],

        certainty_df[feature],

        linewidth=4,

        label=label_map[feature]

    )

ax.set_xlabel(
    "Belief certainty 2|b − 0.5|",
    fontsize=18,

)

ax.set_ylabel(
    "Relative Importance",
    fontsize=18,

)

ax.set_title(
    "Normative Feature Importance Across Belief Certainty",
    fontsize=20,

)

ax.set_xlim(
    0,
    1.0
)

# ax.set_xticks(
#     [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
# )

# ax.set_xticklabels(
#     [
#         "0.0\nmax uncertainty",
#         "0.1",
#         "0.2",
#         "0.3",
#         "0.4",
#         "0.5\nmax certainty"
#     ],
#     fontsize=12
# )

ax.tick_params(
    axis="y",
    labelsize=14
)

ax.legend(
    frameon=False,
    # fontsize=13
)

ax.grid(
    alpha=0.3
)

plt.tight_layout()
plt.show()

# =============================================================================
# PLOT 2
# DOMINANT FEATURE PHASE DIAGRAM ACROSS CERTAINTY
# =============================================================================

feature_map = {
    "weather": 0,
    "energy_self": 1,
    "energy_other": 2,
    "day": 3
}

winner = (
    certainty_df["dominant_feature"]
    .map(feature_map)
)

fig, ax = plt.subplots(
    figsize=(8, 2.5)
)

ax.scatter(
    certainty_df["certainty"],
    winner,
    s=25
)

ax.set_yticks(
    [0, 1, 2, 3]
)

ax.set_yticklabels(
    [
        "Weather",
        "Energy Self",
        "Energy Other",
        "Day"
    ],
    fontsize=12
)

ax.set_xlabel(
    "Belief certainty 2|b − 0.5|",
    fontsize=16
)

ax.set_xlim(
    0,
    1.0
)

ax.set_xticks(
    [0.0, 0.25, 0.5, 0.75, 1.0]
)

ax.set_xticklabels(
    [
        "0.0\nmax uncertainty",
        "0.25",
        "0.50",
        "0.75",
        "1.0\nmax certainty"
    ],
    fontsize=12
)

ax.set_title(
    "Dominant Normative Feature Across Belief Certainty",
    fontsize=18
)

ax.grid(
    alpha=0.25
)

plt.tight_layout()
plt.show()

# =============================================================================
# SAVE FOR LATER ANALYSES
# =============================================================================

certainty_projected_importance = certainty_df.copy()

# %% ANALYSIS 1C: NORMATIVE POLICY GEOMETRY
# =============================================================================
#
# Transform ΔQ into choice policy:
#
# P(cooperate) = sigmoid(beta * ΔQ)
#
# Then compute feature importance trajectories in POLICY space.
#
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# POLICY TRANSFORM
# =============================================================================

def sigmoid(x):

    return 1.0 / (
        1.0
        +
        np.exp(
            -np.clip(
                x,
                -500,
                500
            )
        )
    )

# =============================================================================
# POLICY TEMPERATURE
# =============================================================================

beta_policy = 20.0

# =============================================================================
# BELIEF GRID
# =============================================================================

belief_grid = np.linspace(
    0,
    1,
    201
)

rows = []

for belief in belief_grid:

    # ---------------------------------------------------------
    # BELIEF-WEIGHTED VALUES
    # ---------------------------------------------------------

    q_coop = (

        belief * Q_R

        +

        (1 - belief) * Q_S

    )

    q_defect = (

        belief * Q_T

        +

        (1 - belief) * Q_P

    )

    delta_q = (

        q_coop
        -
        q_defect

    )

    # ---------------------------------------------------------
    # POLICY SURFACE
    # ---------------------------------------------------------

    policy = sigmoid(
        beta_policy
        *
        delta_q
    )

    # ---------------------------------------------------------
    # FEATURE IMPORTANCE
    # ---------------------------------------------------------

    imp = axis_importance(
        policy
    )

    rows.append(

        dict(
            belief=belief,
            **imp
        )

    )

policy_df = pd.DataFrame(rows)

# =============================================================================
# NORMALIZE
# =============================================================================

feature_cols = [

    "energy_self",
    "energy_other",
    "weather",
    "day"

]

policy_df[
    feature_cols
] = (

    policy_df[
        feature_cols
    ]

    .div(

        policy_df[
            feature_cols
        ].sum(axis=1),

        axis=0

    )

)

# =============================================================================
# DOMINANT FEATURE
# =============================================================================

policy_df["dominant_feature"] = (

    policy_df[
        feature_cols
    ]

    .idxmax(axis=1)

)

# =============================================================================
# TRANSITIONS
# =============================================================================

transitions = (

    policy_df["dominant_feature"]

    !=

    policy_df["dominant_feature"].shift()

)

transition_df = policy_df.loc[
    transitions,
    [
        "belief",
        "dominant_feature"
    ]
]

print("\n===================================")
print("POLICY GEOMETRY")
print("===================================")

print(
    transition_df
)

# =============================================================================
# PLOT 1
# POLICY FEATURE TRAJECTORIES
# =============================================================================

fig, ax = plt.subplots(
    figsize=(8,6)
)

for feature in feature_cols:

    ax.plot(

        policy_df["belief"],

        policy_df[feature],

        linewidth=4,

        label=feature.replace(
            "_",
            " "
        ).title()

    )

ax.set_xlabel(
    "Belief",
    fontsize=18,

)

ax.set_ylabel(
    "Relative Importance",
    fontsize=18,

)

ax.set_title(
    "Policy Feature Importance Across Beliefs",
    fontsize=20,

)

ax.legend(
    frameon=False
)

ax.grid(
    alpha=.3
)

plt.tight_layout()
plt.show()

# =============================================================================
# PLOT 2
# DOMINANT POLICY FEATURE
# =============================================================================

feature_map = {

    "weather":0,

    "energy_self":1,

    "energy_other":2,

    "day":3

}

winner = (

    policy_df[
        "dominant_feature"
    ]

    .map(feature_map)

)

fig, ax = plt.subplots(
    figsize=(8,2)
)

ax.scatter(

    policy_df["belief"],

    winner,

    s=25

)

ax.set_yticks(
    [0,1,2,3]
)

ax.set_yticklabels(

    [
        "Weather",
        "Energy Self",
        "Energy Other",
        "Day"
    ]

)

ax.set_xlabel(
    "Belief",
    fontsize=16,

)

ax.set_title(
    "Dominant Policy Feature",
    fontsize=18,

)

plt.tight_layout()
plt.show()

# =============================================================================
# SAVE FOR LATER COMPARISON
# =============================================================================

policy_importance = policy_df.copy()

# %%
# -------- RUN LEARNING MODELS --------
# =====================================
# %% ANALYSIS 2: MDP-BASED LEARNING MODEL
# ======================================================================
# Goal:
#
# 1. Learn opponent cooperation beliefs
# 2. Propagate beliefs through MDP
# 3. Test whether ΔQ influence increases over experience
#
# Choice_t ~ ΔQ_t + ΔQ_t × Learning_t
#
# ======================================================================

import pymc as pm
import pytensor
import pytensor.tensor as pt
import numpy as np
import arviz as az

pytensor.config.floatX = "float32"

# ======================================================================
# INDICES
# ======================================================================

pair_idx = (
    subj_idx * n_agents
    + agent_idx
).astype("int32")

n_pairs = len(np.unique(pair_idx))

# ======================================================================
# TRIAL SCALING
# ======================================================================

trial_scaled = np.log1p(
    trial_idx.astype("float32")
)

trial_scaled = (
    trial_scaled
    /
    np.max(trial_scaled)
)

# ======================================================================
# ARRAYS
# ======================================================================

y_arr = y.astype("int8")

opp_arr = (
    opp_choice
    .astype("float32")
)

reset_arr = (
    new_sequence
    .astype("int8")
)

R_arr = R.astype("float32")
S_arr = S.astype("float32")
T_arr = Tpay.astype("float32")
P_arr = P.astype("float32")

agent_arr = (
    agent_idx
    .astype("int32")
)

# ======================================================================
# PAIR LOOKUP CACHE
# ======================================================================

pair_first_idx = np.unique(
    pair_idx,
    return_index=True
)[1]

pair_agent = (
    agent_arr[pair_first_idx]
    .astype("int32")
)

# ======================================================================
# MODEL
# ======================================================================

with pm.Model() as model:

    # ===============================================================
    # DATA
    # ===============================================================

    pair_data = pm.Data(
        "pair_data",
        pair_idx
    )

    agent_data = pm.Data(
        "agent_data",
        agent_arr
    )

    y_data = pm.Data(
        "y_data",
        y_arr
    )

    opp_data = pm.Data(
        "opp_data",
        opp_arr
    )

    reset_data = pm.Data(
        "reset_data",
        reset_arr
    )

    trial_data = pm.Data(
        "trial_data",
        trial_scaled
    )

    R_data = pm.Data(
        "R_data",
        R_arr
    )

    S_data = pm.Data(
        "S_data",
        S_arr
    )

    T_data = pm.Data(
        "T_data",
        T_arr
    )

    P_data = pm.Data(
        "P_data",
        P_arr
    )

    # ===============================================================
    # LEARNING RATE
    # α_subject-agent
    # ===============================================================

    mu_alpha_agent = pm.Normal(
        "mu_alpha_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_alpha_pair = pm.HalfNormal(
        "sigma_alpha_pair",
        1
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0,
        1,
        shape=n_pairs
    )

    alpha_raw = (
        mu_alpha_agent[
            pair_agent
        ]
        +
        sigma_alpha_pair
        * z_alpha
    )

    alpha = pm.Deterministic(
        "alpha",
        pm.math.sigmoid(alpha_raw)
    )

    # ===============================================================
    # INTERCEPT
    # ===============================================================

    mu_intercept_agent = pm.Normal(
        "mu_intercept_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_intercept_pair = pm.HalfNormal(
        "sigma_intercept_pair",
        1
    )

    z_intercept = pm.Normal(
        "z_intercept",
        0,
        1,
        shape=n_pairs
    )

    intercept = pm.Deterministic(
        "intercept",
        mu_intercept_agent[
            pair_agent
        ]
        +
        sigma_intercept_pair
        * z_intercept
    )

    # ===============================================================
    # ΔQ SENSITIVITY
    # ===============================================================

    mu_beta_agent = pm.Normal(
        "mu_beta_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_beta_pair = pm.HalfNormal(
        "sigma_beta_pair",
        1
    )

    z_beta = pm.Normal(
        "z_beta",
        0,
        1,
        shape=n_pairs
    )

    beta_q = pm.Deterministic(
        "beta_q",
        mu_beta_agent[
            pair_agent
        ]
        +
        sigma_beta_pair
        * z_beta
    )

    # ===============================================================
    # LEARNING MODULATION
    #
    # ΔQ × Trial
    # ===============================================================

    mu_beta_learn = pm.Normal(
        "mu_beta_learn",
        0,
        1
    )

    # ===============================================================
    # BELIEF RECURSION
    # ===============================================================

    def belief_step(
        outcome_t,
        reset_t,
        pair_t,
        belief_prev,
        alpha_vec
    ):

        belief_before = pt.switch(
            pt.eq(reset_t, 1),
            np.float32(0.5),
            belief_prev
        )

        belief_after = (
            belief_before
            +
            alpha_vec[pair_t]
            *
            (
                outcome_t
                -
                belief_before
            )
        )

        return belief_after

    beliefs, _ = pytensor.scan(

        fn=belief_step,

        sequences=[
            opp_data,
            reset_data,
            pair_data
        ],

        outputs_info=[
            pt.as_tensor_variable(
                np.float32(0.5)
            )
        ],

        non_sequences=[
            alpha
        ]
    )

    belief_t = pt.concatenate(

        [

            pt.as_tensor_variable(
                np.array(
                    [0.5],
                    dtype=np.float32
                )
            ),

            beliefs[:-1]

        ]

    )

    pm.Deterministic(
        "belief_t",
        belief_t
    )

    # ===============================================================
    # BELIEF-BASED ΔQ
    # ===============================================================

    q_coop = (
        belief_t * R_data
        +
        (1.0 - belief_t) * S_data
    )

    q_defect = (
        belief_t * T_data
        +
        (1.0 - belief_t) * P_data
    )

    delta_q = (
        q_coop
        -
        q_defect
    )

    # ===============================================================
    # CHOICE MODEL
    # ===============================================================

    dq_effect = (

        beta_q[pair_data]
        *
        delta_q

    )

    learning_effect = (

        mu_beta_learn
        *
        delta_q
        *
        trial_data

    )

    eta = (

        intercept[pair_data]

        +

        dq_effect

        +

        learning_effect

    )

    p_choice = pm.math.sigmoid(
        eta
    )

    pm.Bernoulli(
        "choice",
        p=p_choice,
        observed=y_data
    )

# ======================================================================
# %% SAMPLE
# ======================================================================

with model:

    idata = pm.sample(

        draws=1000,
        tune=1000,

        chains=4,
        cores=4,

        target_accept=0.95,

        init="jitter+adapt_diag",

        Random_seed=42,

        return_inferencedata=True
    )

# ======================================================================
# SAVE MODEL OUTPUT IMMEDIATELY
# ======================================================================

import arviz as az
from datetime import datetime

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

# --------------------------------------------------
# Save full posterior
# --------------------------------------------------

save_file = (
    f"deltaq_model_{timestamp}.nc"
)

az.to_netcdf(
    idata,
    save_file
)

print(
    f"\nModel saved to:\n{save_file}"
)

# --------------------------------------------------
# Save summary table
# --------------------------------------------------

summary = az.summary(

    idata,

    var_names=[

        "mu_beta_learn",

        "sigma_alpha_pair",

        "sigma_intercept_pair",

        "sigma_beta_pair",

        "mu_alpha_agent",

        "mu_beta_agent"

    ]

)

# summary.to_csv(
#     f"deltaq_summary_{timestamp}.csv"
# )

# print(
#     f"Summary saved to:\n"
#     f"deltaq_summary_{timestamp}.csv"
# )

print(summary)

# ======================================================================
# TEST OF LEARNING HYPOTHESIS
# ======================================================================

print(
    az.summary(
        idata,
        var_names=["mu_beta_learn"]
    )
)

# positive posterior for mu_beta_learn:
#
# => alignment with belief-based ΔQ
#    increases across trials

# %% ANALYSIS 3: FEATURE-BASED LEARNING MODEL
# ======================================================================

import pymc as pm
import pytensor
import pytensor.tensor as pt
import numpy as np
import arviz as az

pytensor.config.floatX = "float32"

# ======================================================================
# INDICES
# ======================================================================

pair_idx = (
    subj_idx * n_agents
    + agent_idx
).astype("int32")

n_pairs = len(np.unique(pair_idx))

# ======================================================================
# TRIAL SCALING
# ======================================================================

trial_scaled = np.log1p(
    trial_idx.astype("float32")
)

trial_scaled = (
    trial_scaled
    /
    np.max(trial_scaled)
)

# ======================================================================
# ARRAYS
# ======================================================================

y_arr = y.astype("int8")

opp_arr = (
    opp_choice
    .astype("float32")
)

reset_arr = (
    new_sequence
    .astype("int8")
)

weather_arr = (
    df_model["weather_type"]
    .to_numpy()
    .astype("float32")
)

energy_self_arr = (
    df_model["current_energy_participant"]
    .to_numpy()
    .astype("float32")
)

energy_self_arr = (
    energy_self_arr
    - energy_self_arr.mean()
) / energy_self_arr.std()

agent_arr = (
    agent_idx
    .astype("int32")
)

# ======================================================================
# PAIR LOOKUP CACHE
# ======================================================================

pair_first_idx = np.unique(
    pair_idx,
    return_index=True
)[1]

pair_agent = (
    agent_arr[pair_first_idx]
    .astype("int32")
)

# ======================================================================
# MODEL
# ======================================================================

with pm.Model() as feature_model:

    # ----------------------------------------------------------
    # DATA
    # ----------------------------------------------------------

    pair_data = pm.Data("pair_data", pair_idx)

    agent_data = pm.Data("agent_data", agent_arr)

    y_data = pm.Data("y_data", y_arr)

    opp_data = pm.Data("opp_data", opp_arr)

    reset_data = pm.Data("reset_data", reset_arr)

    trial_data = pm.Data("trial_data", trial_scaled)

    weather_data = pm.Data(
        "weather_data",
        weather_arr
    )

    energy_self_data = pm.Data(
        "energy_self_data",
        energy_self_arr
    )

    # ----------------------------------------------------------
    # LEARNING RATE
    # ----------------------------------------------------------

    mu_alpha_agent = pm.Normal(
        "mu_alpha_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_alpha_pair = pm.HalfNormal(
        "sigma_alpha_pair",
        1
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0,
        1,
        shape=n_pairs
    )

    alpha_raw = (

        mu_alpha_agent[
            pair_agent
        ]

        +

        sigma_alpha_pair
        *
        z_alpha

    )

    alpha = pm.Deterministic(
        "alpha",
        pm.math.sigmoid(alpha_raw)
    )

    # ----------------------------------------------------------
    # INTERCEPT
    # ----------------------------------------------------------

    mu_intercept_agent = pm.Normal(
        "mu_intercept_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_intercept_pair = pm.HalfNormal(
        "sigma_intercept_pair",
        1
    )

    z_intercept = pm.Normal(
        "z_intercept",
        0,
        1,
        shape=n_pairs
    )

    intercept = pm.Deterministic(

        "intercept",

        mu_intercept_agent[
            pair_agent
        ]

        +

        sigma_intercept_pair
        *
        z_intercept

    )

    # ----------------------------------------------------------
    # BW COEFFICIENT
    # ----------------------------------------------------------

    mu_beta_bw_agent = pm.Normal(
        "mu_beta_bw_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_beta_bw_pair = pm.HalfNormal(
        "sigma_beta_bw_pair",
        1
    )

    z_beta_bw = pm.Normal(
        "z_beta_bw",
        0,
        1,
        shape=n_pairs
    )

    beta_bw = pm.Deterministic(

        "beta_bw",

        mu_beta_bw_agent[
            pair_agent
        ]

        +

        sigma_beta_bw_pair
        *
        z_beta_bw

    )

    # ----------------------------------------------------------
    # CE COEFFICIENT
    # ----------------------------------------------------------

    mu_beta_ce_agent = pm.Normal(
        "mu_beta_ce_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_beta_ce_pair = pm.HalfNormal(
        "sigma_beta_ce_pair",
        1
    )

    z_beta_ce = pm.Normal(
        "z_beta_ce",
        0,
        1,
        shape=n_pairs
    )

    beta_ce = pm.Deterministic(

        "beta_ce",

        mu_beta_ce_agent[
            pair_agent
        ]

        +

        sigma_beta_ce_pair
        *
        z_beta_ce

    )

    # ----------------------------------------------------------
    # WEATHER LEARNING
    # ----------------------------------------------------------

    mu_beta_weather_learn = pm.Normal(
        "mu_beta_weather_learn",
        0,
        1
    )

    # ----------------------------------------------------------
    # ENERGY LEARNING
    # ----------------------------------------------------------

    mu_beta_energy_learn = pm.Normal(
        "mu_beta_energy_learn",
        0,
        1
    )

    # ----------------------------------------------------------
    # BELIEF RECURSION
    # ----------------------------------------------------------

    def belief_step(
        outcome_t,
        reset_t,
        pair_t,
        belief_prev,
        alpha_vec
    ):

        belief_before = pt.switch(
            pt.eq(reset_t, 1),
            np.float32(0.5),
            belief_prev
        )

        return (
            belief_before
            +
            alpha_vec[pair_t]
            *
            (
                outcome_t
                -
                belief_before
            )
        )

    beliefs, _ = pytensor.scan(

        fn=belief_step,

        sequences=[
            opp_data,
            reset_data,
            pair_data
        ],

        outputs_info=[
            pt.as_tensor_variable(
                np.float32(0.5)
            )
        ],

        non_sequences=[
            alpha
        ]
    )

    belief_t = pt.concatenate([
        pt.as_tensor_variable(
            np.array([0.5],
                     dtype=np.float32)
        ),
        beliefs[:-1]
    ])

    certainty_t = (
        2.0
        *
        pt.abs(
            belief_t
            -
            0.5
        )
    )

    # ----------------------------------------------------------
    # FEATURES
    # ----------------------------------------------------------

    bw_feature = (
        belief_t
        *
        weather_data
    )

    ce_feature = (
        certainty_t
        *
        energy_self_data
    )

    # ----------------------------------------------------------
    # CHOICE MODEL
    # ----------------------------------------------------------

    eta = (

        intercept[pair_data]

        +

        beta_bw[pair_data]
        *
        bw_feature

        +

        beta_ce[pair_data]
        *
        ce_feature

        +

        mu_beta_weather_learn
        *
        weather_data
        *
        trial_data

        +

        mu_beta_energy_learn
        *
        energy_self_data
        *
        trial_data

    )

    p_choice = pm.math.sigmoid(
        eta
    )

    pm.Bernoulli(
        "choice",
        p=p_choice,
        observed=y_data
    )

# ======================================================================
# %% SAMPLE
# ======================================================================

with feature_model:

    idata_feature = pm.sample(

        draws=1000,
        tune=1000,

        chains=4,
        cores=4,

        target_accept=0.95,

        init="jitter+adapt_diag",

        Random_seed=42,

        return_inferencedata=True
    )

# ======================================================================
# SAVE MODEL OUTPUT IMMEDIATELY
# ======================================================================

from datetime import datetime

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

save_file = (
    f"feature_model_{timestamp}.nc"
)

az.to_netcdf(
    idata_feature,
    save_file
)

print(
    f"\nModel saved to:\n{save_file}"
)

# ======================================================================
# SUMMARY
# ======================================================================

az.summary(
    idata_feature,
    var_names=[
        "mu_alpha_agent",
        "mu_beta_energy_learn",
        "mu_beta_weather_learn",
        "sigma_alpha_pair",
        "mu_beta_bw_agent",
        "sigma_beta_bw_pair",
        "mu_beta_ce_agent",
        "sigma_beta_ce_pair",
        "mu_beta_weather_learn",
        "mu_beta_energy_learn"
    ]
)

summary = az.summary(idata_feature)

# summary.to_csv(
#     f"feature_model_summary_{timestamp}.csv"
# )

# az.plot_trace(idata_feature)
# plt.savefig(
#     f"feature_model_trace_{timestamp}.png",
#     dpi=300,
#     bbox_inches="tight"
# )

print(summary)

# %%
# -------- ANALYZE LEARNING MODELS --------
# =========================================
# %% MODEL COMPARISON
# ======================================================================

import arviz as az

# ======================================================================
# Compare deltaQ-learner to feature-based (compressed) learner
# ======================================================================

# # Load models
# idata = az.from_netcdf(
#     "deltaq_model_20260613_220522.nc"
# )

# idata_feature = az.from_netcdf(
#     "feature_model_20260614_030136.nc"
# )

# Recover loglikelihood for deltaQ model
with model:
    
    idata = pm.compute_log_likelihood(
        idata,
    extend_inferencedata=True
    )

# Recover loglikelihood for feature model
with feature_model:
    
    idata_feature = pm.compute_log_likelihood(
        idata_feature,
    extend_inferencedata=True
    )

cmp = az.compare(
    {
        "$ΔQ$ learner": idata,
        "Compressed feature": idata_feature
    },
    ic="loo",
    method="stacking"
)

print(cmp)

# ======================================================================
# MODEL COMPARISON FIGURE
# ======================================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

cmp_plot = (
    cmp
    .sort_values(
        "elpd_loo",
        ascending=True
    )
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

colors = [

    "#4c72b0"
    if m == cmp.index[0]
    else "#bdbdbd"

    for m in cmp_plot.index

]

ax.barh(

    cmp_plot.index,

    cmp_plot["elpd_diff"],

    color=colors,

    edgecolor="black",

    linewidth=1.5

)

ax.errorbar(

    cmp_plot["elpd_diff"],

    range(len(cmp_plot)),

    xerr=cmp_plot["dse"],

    fmt="none",

    color="black",

    linewidth=2,

    capsize=5

)

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=2
)

ax.set_xlabel(
    "Δ ELPD relative to best model",
    fontsize=20,

)

ax.tick_params(
    axis="both",
    labelsize=18
)

ax.set_title(
    "Feature-based learning vs ΔQ learning",
    fontsize=22,
    pad=20
)

sns.despine()

plt.tight_layout()

# plt.savefig(
#     "feature_vs_deltaq_learning.png",
#     dpi=600,
#     bbox_inches="tight"
# )

plt.show()

# %% "MODEL-AGNOSTIC" TEST: Q VS Q-LEARNING
# ======================================================================
# Compare deltaQ-learner to deltaQ pure (no learning) as 
# model agnostic test of learning effect
# ======================================================================

import pymc as pm
import arviz as az
import numpy as np

# ----------------------------------------------------------
# DATA
# ----------------------------------------------------------

df_model["OP_V"] = df['OP_V'].values

delta_q_arr = (
    df_model["OP_V"]
    .to_numpy()
    .astype("float32")
)

delta_q_arr = (
    delta_q_arr
    - delta_q_arr.mean()
) / delta_q_arr.std()

y_arr = y.astype("int8")

# ----------------------------------------------------------
# MODEL
# ----------------------------------------------------------

with pm.Model() as pure_deltaq_model:

    pair_data = pm.Data(
        "pair_data",
        pair_idx
    )

    dq_data = pm.Data(
        "dq_data",
        delta_q_arr
    )

    y_data = pm.Data(
        "y_data",
        y_arr
    )

    # ======================================================
    # INTERCEPT
    # ======================================================

    mu_intercept_agent = pm.Normal(
        "mu_intercept_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_intercept_pair = pm.HalfNormal(
        "sigma_intercept_pair",
        1
    )

    z_intercept = pm.Normal(
        "z_intercept",
        0,
        1,
        shape=n_pairs
    )

    intercept = (

        mu_intercept_agent[
            pair_agent
        ]

        +

        sigma_intercept_pair
        *
        z_intercept

    )

    # ======================================================
    # DELTA-Q SLOPE
    # ======================================================

    mu_beta_q_agent = pm.Normal(
        "mu_beta_q_agent",
        0,
        1,
        shape=n_agents
    )

    sigma_beta_q_pair = pm.HalfNormal(
        "sigma_beta_q_pair",
        1
    )

    z_beta_q = pm.Normal(
        "z_beta_q",
        0,
        1,
        shape=n_pairs
    )

    beta_q = (

        mu_beta_q_agent[
            pair_agent
        ]

        +

        sigma_beta_q_pair
        *
        z_beta_q

    )

    # ======================================================
    # CHOICE MODEL
    # ======================================================

    eta = (

        intercept[pair_data]

        +

        beta_q[pair_data]
        *
        dq_data

    )

    p_choice = pm.math.sigmoid(
        eta
    )

    pm.Bernoulli(
        "choice",
        p=p_choice,
        observed=y_data
    )

# ======================================================================
# SAMPLE
# ======================================================================

with pure_deltaq_model:

    idata_pure_deltaq = pm.sample(

        draws=1000,
        tune=1000,

        chains=4,
        cores=4,

        target_accept=0.95,

        return_inferencedata=True,

        idata_kwargs={
            "log_likelihood": True
        }

    )

# ======================================================================
# DELTA-Q MODEL COMPARISON
# ======================================================================

import arviz as az

cmp_deltaq = az.compare(

    {

        "Pure ΔQ": idata_pure_deltaq,

        "ΔQ Learner": idata

    },

    ic="loo",
    method="stacking"

)

print(cmp_deltaq)

# ======================================================================
# DELTA-Q COMPARISON FIGURE
# ======================================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

cmp_plot = (
    cmp_deltaq
    .sort_values(
        "elpd_loo",
        ascending=True
    )
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

colors = [

    "#4c72b0"
    if m == cmp_deltaq.index[0]
    else "#bdbdbd"

    for m in cmp_plot.index

]

ax.barh(

    cmp_plot.index,

    cmp_plot["elpd_diff"],

    color=colors,

    edgecolor="black",

    linewidth=1.5

)

ax.errorbar(

    cmp_plot["elpd_diff"],

    range(len(cmp_plot)),

    xerr=cmp_plot["dse"],

    fmt="none",

    color="black",

    linewidth=2,

    capsize=5

)

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=2
)

ax.set_xlabel(
    "Δ ELPD relative to best model",
    fontsize=20,

)

ax.tick_params(
    axis="both",
    labelsize=18
)

ax.set_title(
    "Learning improves alignment with ΔQ",
    fontsize=22,
    pad=20
)

sns.despine()

plt.tight_layout()

# plt.savefig(
#     "deltaq_learning_comparison.png",
#     dpi=600,
#     bbox_inches="tight"
# )

plt.show()

# %% THREE-MODEL COMPARISON: PURE ΔQ VS ΔQ LEARNER VS FEATURE MODEL
# ======================================================================
# Goal:
# Compare all three models in one common PSIS-LOO comparison.
#
# Models:
#   1. Pure ΔQ              : static normative ΔQ predictor
#   2. ΔQ learner           : belief-based ΔQ learning model
#   3. Compressed feature   : feature-based compressed learner
# ======================================================================

import arviz as az
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(
    style="whitegrid",
    context="talk"
)

# ======================================================================
# CHECK / RECOVER LOG LIKELIHOODS
# ======================================================================
# This assumes:
#   - idata_pure_deltaq already exists from pure_deltaq_model
#   - idata already exists from deltaQ learner model
#   - idata_feature already exists from feature_model
#
# If log_likelihood is already present, these blocks do nothing.
# If not, they recover it using the corresponding PyMC model context.
# ======================================================================

if "log_likelihood" not in idata_pure_deltaq.groups():

    with pure_deltaq_model:

        idata_pure_deltaq = pm.compute_log_likelihood(
            idata_pure_deltaq,
        extend_inferencedata=True
        )


if "log_likelihood" not in idata.groups():

    with model:

        idata = pm.compute_log_likelihood(
            idata,
        extend_inferencedata=True
        )


if "log_likelihood" not in idata_feature.groups():

    with feature_model:

        idata_feature = pm.compute_log_likelihood(
            idata_feature,
            extend_inferencedata=True
        )

# ======================================================================
# RUN COMMON MODEL COMPARISON
# ======================================================================

cmp_three = az.compare(

    {

        "$ΔQ$ pure": idata_pure_deltaq,

        "$ΔQ$ learner": idata,

        "Compressed feature": idata_feature

    },

    ic="loo",

    method="stacking",

    scale="log"

)

print(
    "\n" + "=" * 80
)

print(
    "THREE-MODEL PSIS-LOO COMPARISON"
)

print(
    "=" * 80
)

print(
    cmp_three
)

# # ======================================================================
# # SAVE COMPARISON TABLE
# # ======================================================================

# cmp_three.to_csv(
#     "three_model_loo_comparison.csv"
# )

# ======================================================================
# PUBLICATION-READY MODEL COMPARISON FIGURE
# ======================================================================

cmp_plot = (
    cmp_three
    .sort_values(
        "elpd_loo",
        ascending=True
    )
)

best_model = cmp_three.index[0]

colors = [

    "#4c72b0"
    if model_name == best_model
    else "#bdbdbd"

    for model_name in cmp_plot.index

]

fig, ax = plt.subplots(
    figsize=(12, 7)
)

y_pos = np.arange(
    len(cmp_plot)
)

# ----------------------------------------------------------
# BARS
# ----------------------------------------------------------

ax.barh(

    y_pos,

    cmp_plot["elpd_diff"],

    color=colors,

    edgecolor="black",

    linewidth=1.8,

    height=0.65

)

# ----------------------------------------------------------
# STANDARD ERROR BARS
# ----------------------------------------------------------

ax.errorbar(

    cmp_plot["elpd_diff"],

    y_pos,

    xerr=cmp_plot["dse"],

    fmt="none",

    color="black",

    linewidth=2.2,

    capsize=6,

    capthick=2.2

)

# ----------------------------------------------------------
# REFERENCE LINE
# ----------------------------------------------------------

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=2.2
)

# ======================================================================
# FORMATTING
# ======================================================================

ax.set_yticks(
    y_pos
)

ax.set_yticklabels(
    cmp_plot.index,
    fontsize=22,

)

ax.set_xlabel(
    "ΔELPD relative to best model",
    fontsize=26,
    labelpad=18
)

ax.set_title(
    "Model Comparison",
    fontsize=27,
    pad=24
)

ax.tick_params(
    axis="x",
    labelsize=22,
    pad=8,
    width=2,
    length=7
)

ax.tick_params(
    axis="y",
    labelsize=22,
    pad=10,
    width=2,
    length=0
)

# ----------------------------------------------------------
# ANNOTATE STACKING WEIGHTS
# ----------------------------------------------------------

for i, model_name in enumerate(cmp_plot.index):

    weight = cmp_plot.loc[
        model_name,
        "weight"
    ]

    elpd_diff = cmp_plot.loc[
        model_name,
        "elpd_diff"
    ]

    dse = cmp_plot.loc[
        model_name,
        "dse"
    ]

    x_text = (
        elpd_diff
        + dse
        + 2.0
    )

    ax.text(

        x_text,

        i,

        f"w = {weight:.2f}",

        va="center",

        ha="left",

        fontsize=18,

    

    )

# ----------------------------------------------------------
# AXIS PADDING
# ----------------------------------------------------------

x_min = (
    cmp_plot["elpd_diff"]
    .min()
    -
    cmp_plot["dse"]
    .max()
    -
    5
)

x_max = (
    cmp_plot["elpd_diff"]
    .max()
    +
    cmp_plot["dse"]
    .max()
    +
    15
)

ax.set_xlim(
    x_min,
    x_max
)

# ----------------------------------------------------------
# GRID / SPINES
# ----------------------------------------------------------

ax.grid(
    True,
    axis="x",
    linewidth=1.2,
    alpha=0.45
)

ax.grid(
    False,
    axis="y"
)

sns.despine(
    ax=ax,
    top=True,
    right=True,
    left=True
)

ax.spines["bottom"].set_linewidth(
    2
)

plt.tight_layout()

# plt.savefig(
#     "three_model_loo_comparison.png",
#     dpi=600,
#     bbox_inches="tight"
# )

# plt.savefig(
#     "three_model_loo_comparison.pdf",
#     bbox_inches="tight"
# )

plt.show()

# %% SAMPLE PPC
# ======================================================================

import pymc as pm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# # Load learning models
# idata = az.from_netcdf(
#     "deltaq_model_20260613_220522.nc"
# )

# idata_feature = az.from_netcdf(
#     "feature_model_20260614_030136.nc"
# )

# ----------------------------------------------------------
# Sample DELTAQ
# ----------------------------------------------------------

with model:
    ppc_deltaq = pm.sample_posterior_predictive(
        idata,
        var_names=["choice"],
        extend_inferencedata=True,
        random_seed=42
    )

# ----------------------------------------------------------
# Sample FEATURE
# ----------------------------------------------------------

with feature_model:
    ppc_feature = pm.sample_posterior_predictive(
        idata_feature,
        var_names=["choice"],
        extend_inferencedata=True,
        random_seed=42
    )

obs_rate = y_arr.mean()

# extract numpy arrays

deltaq_rate = (
    ppc_deltaq
    .posterior_predictive["choice"]
    .values
)

feature_rate = (
    ppc_feature
    .posterior_predictive["choice"]
    .values
)

# print(deltaq_rate.shape)
# print(feature_rate.shape)

# deltaq_rates = (
#     deltaq_rate
#     .mean(axis=2)
#     .ravel()
# )

# feature_rates = (
#     feature_rate
#     .mean(axis=2)
#     .ravel()
# )

# # print(deltaq_rates.shape)
# # print(feature_rates.shape)

# fig, ax = plt.subplots(
#     figsize=(8,6)
# )

# ax.hist(
#     deltaq_rate.mean(axis=0),
#     bins=30,
#     alpha=.6,
#     label="ΔQ learner"
# )

# ax.hist(
#     feature_rate.mean(axis=0),
#     bins=30,
#     alpha=.6,
#     label="Feature learner"
# )

# ax.axvline(
#     obs_rate,
#     color="black",
#     linewidth=4,
#     label="Observed"
# )

# ax.set_xlabel(
#     "Cooperation rate",
#     fontsize=20,
# 
# )

# ax.set_ylabel(
#     "Frequency",
#     fontsize=20,
# 
# )

# ax.tick_params(
#     labelsize=18
# )

# ax.legend(
#     fontsize=16
# )

# plt.tight_layout()
# plt.show()

# # ======================================================================
# # AGENT-SPECIFIC POSTERIOR PREDICTIVE CHECK
# # ======================================================================

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

# sns.set_style("whitegrid")

# # ----------------------------------------------------------------------
# # EXTRACT PPC ARRAYS
# # ----------------------------------------------------------------------

# deltaq_ppc = (
#     ppc_deltaq
#     .posterior_predictive["choice"]
#     .values
# )

# feature_ppc = (
#     ppc_feature
#     .posterior_predictive["choice"]
#     .values
# )

# print("Original shapes:")
# print(deltaq_ppc.shape)
# print(feature_ppc.shape)

# # ----------------------------------------------------------------------
# # FLATTEN CHAIN + DRAW DIMENSIONS
# # ----------------------------------------------------------------------

# deltaq_ppc = deltaq_ppc.reshape(
#     -1,
#     deltaq_ppc.shape[-1]
# )

# feature_ppc = feature_ppc.reshape(
#     -1,
#     feature_ppc.shape[-1]
# )

# print("\nFlattened shapes:")
# print(deltaq_ppc.shape)
# print(feature_ppc.shape)

# # ----------------------------------------------------------------------
# # OBSERVED COOPERATION RATES
# # ----------------------------------------------------------------------

# obs_agent = (

#     pd.DataFrame({

#         "agent": agent_idx,
#         "choice": y_arr

#     })

#     .groupby("agent")
#     .choice
#     .mean()

# )

# agents = np.sort(
#     np.unique(agent_idx)
# )

# # ----------------------------------------------------------------------
# # DELTAQ POSTERIOR DISTRIBUTIONS
# # ----------------------------------------------------------------------

# deltaq_mean = []
# deltaq_low = []
# deltaq_high = []

# feature_mean = []
# feature_low = []
# feature_high = []

# for agent in agents:

#     mask = (
#         agent_idx
#         == agent
#     )

#     # --------------------------------------------------------------
#     # DELTAQ LEARNER
#     # --------------------------------------------------------------

#     draw_rates = (

#         deltaq_ppc[:, mask]
#         .mean(axis=1)

#     )

#     deltaq_mean.append(
#         np.mean(draw_rates)
#     )

#     deltaq_low.append(
#         np.percentile(
#             draw_rates,
#             2.5
#         )
#     )

#     deltaq_high.append(
#         np.percentile(
#             draw_rates,
#             97.5
#         )
#     )

#     # --------------------------------------------------------------
#     # FEATURE LEARNER
#     # --------------------------------------------------------------

#     draw_rates = (

#         feature_ppc[:, mask]
#         .mean(axis=1)

#     )

#     feature_mean.append(
#         np.mean(draw_rates)
#     )

#     feature_low.append(
#         np.percentile(
#             draw_rates,
#             2.5
#         )
#     )

#     feature_high.append(
#         np.percentile(
#             draw_rates,
#             97.5
#         )
#     )

# # ----------------------------------------------------------------------
# # CONVERT TO ARRAYS
# # ----------------------------------------------------------------------

# deltaq_mean = np.asarray(deltaq_mean)
# deltaq_low = np.asarray(deltaq_low)
# deltaq_high = np.asarray(deltaq_high)

# feature_mean = np.asarray(feature_mean)
# feature_low = np.asarray(feature_low)
# feature_high = np.asarray(feature_high)

# # ----------------------------------------------------------------------
# # FIGURE
# # ----------------------------------------------------------------------

# fig, ax = plt.subplots(
#     figsize=(12, 8)
# )

# # ==============================================================
# # OBSERVED
# # ==============================================================

# ax.scatter(

#     agents,

#     obs_agent.values,

#     s=250,

#     color="black",

#     zorder=10,

#     label="Observed"

# )

# # ==============================================================
# # DELTAQ LEARNER
# # ==============================================================

# ax.plot(

#     agents,

#     deltaq_mean,

#     linewidth=4,

#     marker="o",

#     markersize=10,

#     label="ΔQ learner"

# )

# ax.fill_between(

#     agents,

#     deltaq_low,

#     deltaq_high,

#     alpha=0.25

# )

# # ==============================================================
# # FEATURE LEARNER
# # ==============================================================

# ax.plot(

#     agents,

#     feature_mean,

#     linewidth=4,

#     marker="o",

#     markersize=10,

#     label="Feature learner"

# )

# ax.fill_between(

#     agents,

#     feature_low,

#     feature_high,

#     alpha=0.25

# )

# # ==============================================================
# # FORMATTING
# # ==============================================================

# ax.set_xlabel(
#     "Opponent",
#     fontsize=26,
# 
# )

# ax.set_ylabel(
#     "Cooperation rate",
#     fontsize=26,
# 
# )

# ax.tick_params(
#     axis="both",
#     labelsize=22
# )

# ax.legend(
#     fontsize=18,
#     frameon=True
# )

# sns.despine()

# plt.tight_layout()

# # plt.savefig(
# #     "agent_ppc_bayesian.png",
# #     dpi=600,
# #     bbox_inches="tight"
# # )

# plt.show()

# %% PSIS-LOO DIAGNOSTICS FOR THREE-MODEL COMPARISON
# =============================================================================
# Goal:
#   Diagnose whether the Pareto-k warning affects model comparison.
#
# What to check:
#   1. How many observations have high Pareto-k?
#   2. Are they only mildly high or extreme?
#   3. Do they belong to a specific subject/agent/state?
#   4. Is the model ranking robust if high-k observations are excluded?
# =============================================================================

import numpy as np
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt

# =============================================================================
# COMPUTE POINTWISE LOO
# =============================================================================

loo_feature = az.loo(
    idata_feature,
    pointwise=True,
    scale="log"
)

loo_dq = az.loo(
    idata,
    pointwise=True,
    scale="log"
)

loo_pure = az.loo(
    idata_pure_deltaq,
    pointwise=True,
    scale="log"
)

print("\n" + "=" * 80)
print("POINTWISE PSIS-LOO SUMMARY")
print("=" * 80)

print("\nCompressed feature:")
print(loo_feature)

print("\nΔQ learner:")
print(loo_dq)

print("\nΔQ pure:")
print(loo_pure)

# =============================================================================
# EXTRACT PARETO-K VALUES
# =============================================================================

k_feature = np.asarray(
    loo_feature.pareto_k
)

k_dq = np.asarray(
    loo_dq.pareto_k
)

k_pure = np.asarray(
    loo_pure.pareto_k
)

def summarize_k(k, model_name):
    
    print("\n" + "-" * 80)
    print(model_name)
    print("-" * 80)
    
    print(f"N observations:       {len(k)}")
    print(f"max Pareto-k:         {np.max(k):.3f}")
    print(f"mean Pareto-k:        {np.mean(k):.3f}")
    print(f"median Pareto-k:      {np.median(k):.3f}")
    print(f"N k > 0.5:            {np.sum(k > 0.5)}")
    print(f"N k > 0.7:            {np.sum(k > 0.7)}")
    print(f"N k > 1.0:            {np.sum(k > 1.0)}")
    print(f"Proportion k > 0.7:   {np.mean(k > 0.7):.4f}")
    print(f"Proportion k > 1.0:   {np.mean(k > 1.0):.4f}")

summarize_k(
    k_feature,
    "Compressed feature"
)

summarize_k(
    k_dq,
    "ΔQ learner"
)

summarize_k(
    k_pure,
    "ΔQ pure"
)

# =============================================================================
# PLOT PARETO-K DISTRIBUTION
# =============================================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.hist(
    k_feature,
    bins=40,
    alpha=0.8,
    edgecolor="black"
)

ax.axvline(
    0.7,
    linestyle="--",
    linewidth=2,
    label="k = 0.7"
)

ax.axvline(
    1.0,
    linestyle=":",
    linewidth=2,
    label="k = 1.0"
)

ax.set_xlabel(
    "Pareto-k",
    fontsize=14,

)

ax.set_ylabel(
    "Number of observations",
    fontsize=14,

)

ax.set_title(
    "Compressed feature model: PSIS-LOO Pareto-k diagnostics",
    fontsize=15,

)

ax.legend(
    frameon=False
)

plt.tight_layout()
plt.show()

# =============================================================================
# IDENTIFY HIGH-K OBSERVATIONS
# =============================================================================

high_k_threshold = 0.7

high_k_idx = np.where(
    k_feature > high_k_threshold
)[0]

print("\n" + "=" * 80)
print(f"HIGH-K OBSERVATIONS FOR COMPRESSED FEATURE MODEL: k > {high_k_threshold}")
print("=" * 80)

print(f"N high-k observations: {len(high_k_idx)}")

# Attach diagnostics to df_model.
# This assumes df_model row order matches the observed likelihood order.
diag_df = df_model.copy().reset_index(drop=True)

diag_df["pareto_k_feature"] = k_feature
diag_df["loo_i_feature"] = np.asarray(
    loo_feature.loo_i
)

diag_df["pareto_k_dq"] = k_dq
diag_df["loo_i_dq"] = np.asarray(
    loo_dq.loo_i
)

diag_df["pareto_k_pure"] = k_pure
diag_df["loo_i_pure"] = np.asarray(
    loo_pure.loo_i
)

high_k_df = (
    diag_df
    .loc[high_k_idx]
    .sort_values(
        "pareto_k_feature",
        ascending=False
    )
)

cols_to_show = [
    "obs_idx",
    "subj_idx",
    "agent_idx",
    "sequence_id",
    "trial_idx",
    "participant_choice",
    "opponent_choice",
    "weather_type",
    "current_energy_participant",
    "current_energy_agent",
    "day_idx",
    "pareto_k_feature",
    "loo_i_feature",
    "pareto_k_dq",
    "pareto_k_pure"
]

print(
    high_k_df[
        cols_to_show
    ]
)

# Optional: save for inspection
high_k_df.to_csv(
    "high_pareto_k_observations_compressed_feature.csv",
    index=False
)

print(
    "\nSaved high-k observations to: "
    "high_pareto_k_observations_compressed_feature.csv"
)

# =============================================================================
# CHECK WHETHER HIGH-K POINTS CLUSTER BY SUBJECT / AGENT / STATE
# =============================================================================

if len(high_k_df) > 0:

    print("\nHigh-k counts by agent:")
    print(
        high_k_df
        .groupby("agent_idx")
        .size()
    )

    print("\nHigh-k counts by subject:")
    print(
        high_k_df
        .groupby("subj_idx")
        .size()
        .sort_values(ascending=False)
        .head(20)
    )

    print("\nHigh-k counts by weather:")
    print(
        high_k_df
        .groupby("weather_type")
        .size()
    )

    print("\nHigh-k counts by participant energy:")
    print(
        high_k_df
        .groupby("current_energy_participant")
        .size()
    )

    print("\nHigh-k counts by day:")
    print(
        high_k_df
        .groupby("day_idx")
        .size()
    )

# =============================================================================
# ROBUSTNESS CHECK:
# MODEL COMPARISON AFTER REMOVING HIGH-K OBSERVATIONS
# =============================================================================
# This is not a replacement for LOO, but it tells you whether the whole
# model comparison is driven by the problematic observations.
# =============================================================================

valid_idx = np.ones(
    len(k_feature),
    dtype=bool
)

valid_idx[high_k_idx] = False

elpd_feature_drop = np.sum(
    np.asarray(loo_feature.loo_i)[valid_idx]
)

elpd_dq_drop = np.sum(
    np.asarray(loo_dq.loo_i)[valid_idx]
)

elpd_pure_drop = np.sum(
    np.asarray(loo_pure.loo_i)[valid_idx]
)

print("\n" + "=" * 80)
print("MODEL RANKING AFTER DROPPING HIGH-K OBSERVATIONS")
print("=" * 80)

drop_cmp = pd.DataFrame(
    {
        "model": [
            "Compressed feature",
            "ΔQ learner",
            "ΔQ pure"
        ],
        "elpd_without_high_k": [
            elpd_feature_drop,
            elpd_dq_drop,
            elpd_pure_drop
        ]
    }
)

drop_cmp["elpd_diff_from_best"] = (
    drop_cmp["elpd_without_high_k"].max()
    -
    drop_cmp["elpd_without_high_k"]
)

drop_cmp = drop_cmp.sort_values(
    "elpd_without_high_k",
    ascending=False
)

print(drop_cmp)

# =============================================================================
# POINTWISE ADVANTAGE OF FEATURE MODEL
# =============================================================================

diag_df["feature_minus_dq_loo_i"] = (
    diag_df["loo_i_feature"]
    -
    diag_df["loo_i_dq"]
)

diag_df["feature_minus_pure_loo_i"] = (
    diag_df["loo_i_feature"]
    -
    diag_df["loo_i_pure"]
)

print("\n" + "=" * 80)
print("POINTWISE ADVANTAGE OF COMPRESSED FEATURE MODEL")
print("=" * 80)

print("\nFeature minus ΔQ learner:")
print(
    diag_df["feature_minus_dq_loo_i"].describe()
)

print("\nFeature minus ΔQ pure:")
print(
    diag_df["feature_minus_pure_loo_i"].describe()
)

print("\nTotal pointwise ELPD advantage over ΔQ learner:")
print(
    diag_df["feature_minus_dq_loo_i"].sum()
)

print("\nTotal pointwise ELPD advantage over ΔQ pure:")
print(
    diag_df["feature_minus_pure_loo_i"].sum()
)

# Plot pointwise advantage
fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.hist(
    diag_df["feature_minus_dq_loo_i"],
    bins=50,
    edgecolor="black",
    alpha=0.8
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=2
)

ax.set_xlabel(
    "Pointwise ELPD: compressed feature − ΔQ learner",
    fontsize=13,

)

ax.set_ylabel(
    "Number of observations",
    fontsize=13,

)

ax.set_title(
    "Pointwise predictive advantage",
    fontsize=15,

)

plt.tight_layout()
plt.show()

# %% AGENT-SPECIFIC TRIAL-WISE POSTERIOR PREDICTIVE CHECK
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ======================================================================
# FLATTEN PPC ARRAYS
# ======================================================================

deltaq_ppc = (
    ppc_deltaq
    .posterior_predictive["choice"]
    .values
)

feature_ppc = (
    ppc_feature
    .posterior_predictive["choice"]
    .values
)

deltaq_ppc = deltaq_ppc.reshape(
    -1,
    deltaq_ppc.shape[-1]
)

feature_ppc = feature_ppc.reshape(
    -1,
    feature_ppc.shape[-1]
)

print("DeltaQ PPC shape:", deltaq_ppc.shape)
print("Feature PPC shape:", feature_ppc.shape)

# ======================================================================
# DETERMINE MINIMUM SEQUENCE LENGTH PER AGENT
# ======================================================================

seq_lengths = (

    pd.DataFrame({

        "subject": subj_idx,
        "agent": agent_idx,
        "trial": trial_idx

    })

    .groupby(
        ["subject", "agent"]
    )

    .trial

    .max()

    + 1

)

min_length_by_agent = (

    seq_lengths

    .reset_index()

    .groupby("agent")

    .trial

    .min()

)

print("\nMinimum length per agent:")
print(min_length_by_agent)

# ======================================================================
# OBSERVED CURVES
# ======================================================================

obs_df = pd.DataFrame({

    "subject": subj_idx,
    "agent": agent_idx,
    "trial": trial_idx,
    "choice": y_arr

})

obs_curves = {}

for agent in np.sort(
    np.unique(agent_idx)
):

    min_len = int(
        min_length_by_agent.loc[agent]
    )

    tmp = obs_df[

        (obs_df.agent == agent)

        &

        (obs_df.trial < min_len)

    ]

    obs_curves[agent] = (

        tmp

        .groupby("trial")

        .choice

        .mean()

    )

# ======================================================================
# DELTAQ PPC
# ======================================================================

deltaq_curves = {}

for agent in np.sort(
    np.unique(agent_idx)
):

    min_len = int(
        min_length_by_agent.loc[agent]
    )

    mean_curve = []
    low_curve = []
    high_curve = []

    for t in range(min_len):

        mask = (

            (agent_idx == agent)

            &

            (trial_idx == t)

        )

        draw_rates = (

            deltaq_ppc[:, mask]

            .mean(axis=1)

        )

        mean_curve.append(
            draw_rates.mean()
        )

        low_curve.append(
            np.percentile(
                draw_rates,
                2.5
            )
        )

        high_curve.append(
            np.percentile(
                draw_rates,
                97.5
            )
        )

    deltaq_curves[agent] = {

        "mean": np.asarray(
            mean_curve
        ),

        "low": np.asarray(
            low_curve
        ),

        "high": np.asarray(
            high_curve
        )

    }

# ======================================================================
# FEATURE PPC
# ======================================================================

feature_curves = {}

for agent in np.sort(
    np.unique(agent_idx)
):

    min_len = int(
        min_length_by_agent.loc[agent]
    )

    mean_curve = []
    low_curve = []
    high_curve = []

    for t in range(min_len):

        mask = (

            (agent_idx == agent)

            &

            (trial_idx == t)

        )

        draw_rates = (

            feature_ppc[:, mask]

            .mean(axis=1)

        )

        mean_curve.append(
            draw_rates.mean()
        )

        low_curve.append(
            np.percentile(
                draw_rates,
                2.5
            )
        )

        high_curve.append(
            np.percentile(
                draw_rates,
                97.5
            )
        )

    feature_curves[agent] = {

        "mean": np.asarray(
            mean_curve
        ),

        "low": np.asarray(
            low_curve
        ),

        "high": np.asarray(
            high_curve
        )

    }

# ======================================================================
# AGENT LABELS
# ======================================================================

agent_names = {

    0: "All Cooperate",

    1: "Random",

    2: "All Defect"

}

# ======================================================================
# FIGURE
# ======================================================================

fig, axes = plt.subplots(

    1,

    len(obs_curves),

    figsize=(22, 8),

    sharey=True

)

for ax, agent in zip(

    axes,

    sorted(obs_curves.keys())

):

    obs = obs_curves[agent]

    trials = np.arange(
        len(obs)
    )

    # ----------------------------------------------------------
    # OBSERVED
    # ----------------------------------------------------------

    ax.plot(

        trials,

        obs.values,

        color="black",

        linewidth=4,

        label="Observed"

    )

    # ----------------------------------------------------------
    # DELTAQ LEARNER
    # ----------------------------------------------------------

    ax.plot(

        trials,

        deltaq_curves[agent]["mean"],

        linewidth=3.5,

        label="ΔQ learner"

    )

    ax.fill_between(

        trials,

        deltaq_curves[agent]["low"],

        deltaq_curves[agent]["high"],

        alpha=.25

    )

    # ----------------------------------------------------------
    # FEATURE LEARNER
    # ----------------------------------------------------------

    ax.plot(

        trials,

        feature_curves[agent]["mean"],

        linewidth=3.5,

        label="Feature learner"

    )

    ax.fill_between(

        trials,

        feature_curves[agent]["low"],

        feature_curves[agent]["high"],

        alpha=.25

    )

    # ----------------------------------------------------------
    # FORMATTING
    # ----------------------------------------------------------

    ax.set_title(

        agent_names.get(
            agent,
            f"Agent {agent}"
        ),

        fontsize=24,

    

    )

    ax.set_xlabel(

        "Trial",

        fontsize=22,

    

    )

    ax.tick_params(

        axis="both",

        labelsize=18

    )

axes[0].set_ylabel(

    "Cooperation probability",

    fontsize=24,



)

axes[1].legend(

    fontsize=16,

    frameon=True

)

sns.despine()

plt.tight_layout()

# plt.savefig(

#     "agent_trialwise_ppc.png",

#     dpi=600,

#     bbox_inches="tight"

# )

plt.show()

# %% BELIEF-BASED POSTERIOR PREDICTIVE CHECK
# ======================================================================
# Publication-ready version:
# - larger text
# - figure title
# - more padding between x-ticks and x-label
# - tighter y-axis range
# - observed choices plotted first, model predictions plotted above
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FormatStrFormatter

# ======================================================================
# STYLE SETTINGS
# ======================================================================

sns.set_theme(
    style="whitegrid",
    context="talk"
)

plt.rcParams.update({

    "font.size": 22,
    "axes.titlesize": 36,
    "axes.labelsize": 32,
    "xtick.labelsize": 21,
    "ytick.labelsize": 25,
    "legend.fontsize": 22,

    "lines.linewidth": 5,
    "savefig.dpi": 600,
    "figure.dpi": 150,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

})

# ======================================================================
# EXTRACT POSTERIOR MEAN BELIEFS
# ======================================================================

belief_mean = (
    idata
    .posterior["belief_t"]
    .mean(
        dim=("chain", "draw")
    )
    .values
)

belief_mean = np.asarray(
    belief_mean
).ravel()

print(
    "Belief shape:",
    belief_mean.shape
)

# ======================================================================
# CREATE BELIEF QUANTILES
# ======================================================================

n_bins = 8

belief_bins = pd.qcut(
    belief_mean,
    q=n_bins,
    labels=False,
    duplicates="drop"
)

belief_bins = np.asarray(
    belief_bins
)

valid_bins = np.sort(
    pd.unique(
        belief_bins[~pd.isna(belief_bins)]
    )
)

n_bins_eff = len(
    valid_bins
)

# ======================================================================
# OBSERVED COOPERATION
# ======================================================================

obs_df = pd.DataFrame({

    "bin": belief_bins,
    "choice": np.asarray(y_arr).ravel()

})

obs_belief = (
    obs_df
    .groupby("bin")
    .choice
    .mean()
    .reindex(valid_bins)
)

# ======================================================================
# EXTRACT PPC ARRAYS
# ======================================================================

deltaq_ppc = (
    ppc_deltaq
    .posterior_predictive["choice"]
    .values
)

feature_ppc = (
    ppc_feature
    .posterior_predictive["choice"]
    .values
)

print(
    "Original PPC shapes:"
)

print(
    deltaq_ppc.shape
)

print(
    feature_ppc.shape
)

# ======================================================================
# FLATTEN CHAIN + DRAW DIMENSIONS
# ======================================================================

deltaq_ppc = deltaq_ppc.reshape(
    -1,
    deltaq_ppc.shape[-1]
)

feature_ppc = feature_ppc.reshape(
    -1,
    feature_ppc.shape[-1]
)

print(
    "\nFlattened PPC shapes:"
)

print(
    deltaq_ppc.shape
)

print(
    feature_ppc.shape
)

# ======================================================================
# COMPUTE BELIEF-BIN PPC
# ======================================================================

deltaq_mean = []
deltaq_low = []
deltaq_high = []

feature_mean = []
feature_low = []
feature_high = []

for b in valid_bins:

    mask = (
        belief_bins
        ==
        b
    )

    # ----------------------------------------------------------
    # DELTAQ LEARNER
    # ----------------------------------------------------------

    draw_rates_deltaq = (
        deltaq_ppc[:, mask]
        .mean(axis=1)
    )

    deltaq_mean.append(
        draw_rates_deltaq.mean()
    )

    deltaq_low.append(
        np.percentile(
            draw_rates_deltaq,
            2.5
        )
    )

    deltaq_high.append(
        np.percentile(
            draw_rates_deltaq,
            97.5
        )
    )

    # ----------------------------------------------------------
    # FEATURE LEARNER
    # ----------------------------------------------------------

    draw_rates_feature = (
        feature_ppc[:, mask]
        .mean(axis=1)
    )

    feature_mean.append(
        draw_rates_feature.mean()
    )

    feature_low.append(
        np.percentile(
            draw_rates_feature,
            2.5
        )
    )

    feature_high.append(
        np.percentile(
            draw_rates_feature,
            97.5
        )
    )

# ======================================================================
# CONVERT TO ARRAYS
# ======================================================================

deltaq_mean = np.asarray(deltaq_mean)
deltaq_low = np.asarray(deltaq_low)
deltaq_high = np.asarray(deltaq_high)

feature_mean = np.asarray(feature_mean)
feature_low = np.asarray(feature_low)
feature_high = np.asarray(feature_high)

obs_values = obs_belief.values

# ======================================================================
# X-AXIS LABELS
# ======================================================================

bin_labels = []

for b in valid_bins:

    vals = belief_mean[
        belief_bins == b
    ]

    bin_labels.append(
        f"{vals.min():.2f}–{vals.max():.2f}"
    )

# ======================================================================
# TIGHTER Y-AXIS RANGE
# ======================================================================
# This zooms into the relevant empirical/model range while preserving padding.

all_y_values = np.concatenate([

    obs_values,
    deltaq_low,
    deltaq_high,
    feature_low,
    feature_high

])

y_pad = 0.04

y_min = max(
    0.0,
    np.nanmin(all_y_values) - y_pad
)

y_max = min(
    1.0,
    np.nanmax(all_y_values) + y_pad
)

# ======================================================================
# FIGURE
# ======================================================================

fig, ax = plt.subplots(
    figsize=(15, 10)
)

x = np.arange(
    n_bins_eff
)

# ======================================================================
# PLOTTING ORDER
# ======================================================================
# Observed aggregated choices are plotted FIRST.
# Model PPC intervals and model predictions are plotted AFTER,
# so model predictions appear visually above the aggregated choices.
# ======================================================================

# ----------------------------------------------------------
# OBSERVED DATA
# ----------------------------------------------------------

ax.plot(
    x,
    obs_values,
    color="black",
    linewidth=5,
    marker="o",
    markersize=12,
    markeredgewidth=2,
    label="Observed",
    zorder=2
)

# ----------------------------------------------------------
# MODEL PREDICTIONS
# ----------------------------------------------------------

ax.plot(
    x,
    deltaq_mean,
    linewidth=5.5,
    marker="o",
    markersize=12,
    markeredgewidth=1.8,
    label="ΔQ learner",
    zorder=5
)

ax.plot(
    x,
    feature_mean,
    linewidth=5.5,
    marker="o",
    markersize=12,
    markeredgewidth=1.8,
    label="Feature learner",
    zorder=6
)

# ----------------------------------------------------------
# MODEL UNCERTAINTY BANDS
# ----------------------------------------------------------
# Important: no label here, so these do not enter the legend.

ax.fill_between(
    x,
    deltaq_low,
    deltaq_high,
    alpha=0.20,
    linewidth=0,
    zorder=3
)

ax.fill_between(
    x,
    feature_low,
    feature_high,
    alpha=0.20,
    linewidth=0,
    zorder=4
)

# ======================================================================
# FORMATTING
# ======================================================================

ax.set_title(
    "Belief-Based Posterior Predictive Check",
    fontsize=38,
    pad=32
)

ax.set_xlabel(
    "Posterior belief bin",
    fontsize=34,
    labelpad=44       # increased padding between x-ticks and x-label
)

ax.set_ylabel(
    "Cooperation probability",
    fontsize=34,
    labelpad=24
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    bin_labels,
    fontsize=21,
    rotation=0,
    ha="center"
)

ax.tick_params(
    axis="x",
    labelsize=21,
    pad=16,           # increased padding between axis and tick labels
    width=2,
    length=7
)

ax.tick_params(
    axis="y",
    labelsize=25,
    pad=10,
    width=2,
    length=7
)

ax.set_ylim(
    y_min,
    y_max
)

# Optional: use slightly denser y-ticks within the zoomed range
ax.set_yticks(
    np.linspace(
        y_min,
        y_max,
        6
    )
)

ax.yaxis.set_major_formatter(
    FormatStrFormatter("%.2f")
)

# ----------------------------------------------------------
# GRID / SPINES
# ----------------------------------------------------------

ax.grid(
    True,
    axis="y",
    linewidth=1.3,
    alpha=0.45
)

ax.grid(
    True,
    axis="x",
    linewidth=0.8,
    alpha=0.20
)

sns.despine(
    ax=ax,
    top=True,
    right=True
)

for spine in ["left", "bottom"]:

    ax.spines[spine].set_linewidth(
        2
    )

# ----------------------------------------------------------
# LEGEND
# ----------------------------------------------------------

legend = ax.legend(
    loc="upper left",
    bbox_to_anchor=(0.02, 0.98),
    fontsize=22,
    frameon=True,
    fancybox=True,
    framealpha=0.95,
    borderpad=0.8,
    labelspacing=0.7,
    handlelength=2.5
)

legend.get_frame().set_linewidth(
    1.3
)

# ----------------------------------------------------------
# SAMPLE SIZE PER BIN
# ----------------------------------------------------------

bin_counts = (
    pd.Series(belief_bins)
    .value_counts()
    .reindex(valid_bins)
    .values
)

for i, count in enumerate(bin_counts):

    ax.text(
        i,
        -0.125,
        f"n={int(count)}",
        ha="center",
        va="top",
        fontsize=17,
        transform=ax.get_xaxis_transform()
    )

# ----------------------------------------------------------
# LAYOUT
# ----------------------------------------------------------

plt.subplots_adjust(
    left=0.13,
    right=0.98,
    top=0.87,
    bottom=0.25     # increased bottom margin for extra x-label padding
)

# ======================================================================
# SAVE / SHOW
# ======================================================================

# plt.savefig(
#     "belief_based_ppc_publication.png",
#     dpi=600,
#     bbox_inches="tight"
# )

# plt.savefig(
#     "belief_based_ppc_publication.pdf",
#     bbox_inches="tight"
# )

plt.show()

# %% FEATURE MODEL DIAGNOSTICS
# ======================================================================

import arviz as az
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ======================================================================
# 1. LOO DIAGNOSTICS
# ======================================================================

print("\n" + "="*70)
print("LOO DIAGNOSTICS")
print("="*70)

loo_feature = az.loo(
    idata_feature,
    pointwise=True
)

print(loo_feature)

# ----------------------------------------------------------------------
# PARETO K
# ----------------------------------------------------------------------

pareto_k = loo_feature.pareto_k.values

print("\nPareto-k summary:")

print(
    pd.Series(pareto_k).describe()
)

print(
    f"\nk > 0.7: {(pareto_k > 0.7).sum()}"
)

print(
    f"k > 1.0: {(pareto_k > 1.0).sum()}"
)

fig, ax = plt.subplots(
    figsize=(8,6)
)

az.plot_khat(
    loo_feature,
    ax=ax
)

ax.set_title(
    "Pareto-k diagnostics",
    fontsize=18,

)

plt.tight_layout()
plt.show()

# ======================================================================
# 2. POSTERIOR SUMMARY
# ======================================================================

print("\n" + "="*70)
print("PARAMETER SUMMARY")
print("="*70)

summary = az.summary(

    idata_feature,

    var_names=[

        "mu_alpha_agent",

        "mu_beta_bw_agent",
        "mu_beta_ce_agent",

        "mu_beta_weather_learn",
        "mu_beta_energy_learn"

    ]

)

print(summary)

# ======================================================================
# 3. POSTERIOR DISTRIBUTIONS
# ======================================================================

fig = az.plot_posterior(

    idata_feature,

    var_names=[

        "mu_beta_bw_agent",
        "mu_beta_ce_agent",

        "mu_beta_weather_learn",
        "mu_beta_energy_learn"

    ],

    hdi_prob=0.95,

    figsize=(12,8)

)

plt.tight_layout()
plt.show()

# ======================================================================
# 4. TRACE PLOTS
# ======================================================================

az.plot_trace(

    idata_feature,

    var_names=[

        "mu_beta_bw_agent",
        "mu_beta_ce_agent",

        "mu_beta_weather_learn",
        "mu_beta_energy_learn"

    ]

)

plt.tight_layout()
plt.show()

# ======================================================================
# 5. Random EFFECT CORRELATION CHECK
# ======================================================================

print("\n" + "="*70)
print("BW vs CE CORRELATION")
print("="*70)

bw = (

    idata_feature
    .posterior["beta_bw"]
    .mean(
        dim=("chain","draw")
    )
    .values

)

ce = (

    idata_feature
    .posterior["beta_ce"]
    .mean(
        dim=("chain","draw")
    )
    .values

)

r = np.corrcoef(
    bw,
    ce
)[0,1]

print(
    f"Correlation(beta_bw, beta_ce) = {r:.3f}"
)

fig, ax = plt.subplots(
    figsize=(7,7)
)

ax.scatter(
    bw,
    ce,
    alpha=.7
)

ax.set_xlabel(
    "beta_bw",
    fontsize=16,

)

ax.set_ylabel(
    "beta_ce",
    fontsize=16,

)

ax.set_title(
    f"r = {r:.3f}",
    fontsize=18,

)

plt.tight_layout()
plt.show()

# ======================================================================
# 6. R-HAT CHECK
# ======================================================================

print("\n" + "="*70)
print("R-HAT CHECK")
print("="*70)

diag_vars = [

    "mu_alpha_agent",

    "mu_beta_bw_agent",
    "mu_beta_ce_agent",

    "mu_beta_weather_learn",
    "mu_beta_energy_learn"

]

rhat = az.rhat(

    idata_feature,

    var_names=diag_vars

)

max_rhat = max(

    np.nanmax(
        rhat[var].values
    )

    for var in rhat.data_vars

)

print(
    f"Maximum R-hat = {max_rhat:.4f}"
)

print("\nDetailed R-hat values:")
print(rhat)

# ======================================================================
# 7. ESS CHECK
# ======================================================================

print("\n" + "="*70)
print("ESS CHECK")
print("="*70)

ess = az.ess(

    idata_feature,

    var_names=diag_vars

)

min_ess = min(

    np.nanmin(
        ess[var].values
    )

    for var in ess.data_vars

)

print(
    f"Minimum ESS = {min_ess:.1f}"
)

print("\nDetailed ESS values:")
print(ess)

print("\nDiagnostics complete.")

# %% FOREST PLOT FEATURE MODEL
# ======================================================================

import arviz as az
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================================================
# STYLE SETTINGS
# ======================================================================

sns.set_style("whitegrid")

plt.rcParams.update({

    "font.size": 22,

    "axes.titlesize": 34,
    "axes.labelsize": 30,

    "xtick.labelsize": 24,
    "ytick.labelsize": 26,

    "axes.linewidth": 1.8,

    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8,

    "xtick.major.size": 7,
    "ytick.major.size": 7,

    "pdf.fonttype": 42,
    "ps.fonttype": 42

})

# ======================================================================
# EXTRACT POSTERIOR SUMMARY
# ======================================================================

summary = az.summary(

    idata_feature,

    var_names=[

        "mu_beta_bw_agent",
        "mu_beta_ce_agent",

        "mu_beta_weather_learn",
        "mu_beta_energy_learn"

    ],

    hdi_prob=0.95

)

# ======================================================================
# BUILD DATAFRAME
# ======================================================================

forest_df = pd.DataFrame({

    "Parameter": [

        "Weather × belief\nAll Cooperate",
        "Weather × belief\nRandom",
        "Weather × belief\nAll Defect",

        "Energy × certainty\nAll Cooperate",
        "Energy × certainty\nRandom",
        "Energy × certainty\nAll Defect",

        "Weather × trial",
        "Energy × trial"

    ],

    "Group": [

        "Belief-weighted weather",
        "Belief-weighted weather",
        "Belief-weighted weather",

        "Certainty-weighted energy",
        "Certainty-weighted energy",
        "Certainty-weighted energy",

        "Learning effects",
        "Learning effects"

    ],

    "Mean": summary["mean"].values,
    "Lower": summary["hdi_2.5%"].values,
    "Upper": summary["hdi_97.5%"].values

})

# Reverse for plotting
forest_df = forest_df.iloc[::-1].reset_index(drop=True)

# ======================================================================
# CREATE Y POSITIONS WITH EXTRA GROUP SPACING
# ======================================================================

base_spacing = 1.40
group_gap = 0.85

ypos = []
current_y = 0

for i in range(len(forest_df)):

    if i > 0 and forest_df.loc[i, "Group"] != forest_df.loc[i - 1, "Group"]:

        current_y += group_gap

    ypos.append(current_y)

    current_y += base_spacing

ypos = np.array(ypos)

# ======================================================================
# FIGURE
# ======================================================================

fig, ax = plt.subplots(

    figsize=(17, 11)

)

# ======================================================================
# HEADER WITH REAL TOP PADDING
# ======================================================================

fig.suptitle(

    "Feature-based choice model: group-level posterior estimates",

    fontsize=36,
    y=0.92

)

# fig.text(

#     0.5,
#     0.9,

#     "Points show posterior means; horizontal intervals show 95% highest-density intervals",

#     ha="center",
#     va="center",

#     fontsize=24

# )

# ======================================================================
# GROUP BACKGROUNDS
# ======================================================================

group_bounds = []

for group in forest_df["Group"].unique():

    idx = np.where(forest_df["Group"].values == group)[0]

    group_bounds.append((

        ypos[idx].min(),
        ypos[idx].max(),
        group

    ))

for i, (ymin, ymax, group) in enumerate(group_bounds):

    if i % 2 == 0:

        ax.axhspan(

            ymin - 0.60,
            ymax + 0.60,

            color="0.93",
            zorder=0

        )

# ======================================================================
# HDI INTERVALS
# ======================================================================

ax.hlines(

    ypos,
    forest_df["Lower"],
    forest_df["Upper"],

    color="black",
    linewidth=5.0,
    zorder=2

)

# ======================================================================
# POSTERIOR MEANS
# ======================================================================

ax.scatter(

    forest_df["Mean"],
    ypos,

    s=260,
    color="black",
    edgecolor="white",
    linewidth=1.7,
    zorder=3

)

# ======================================================================
# ZERO LINE
# ======================================================================

ax.axvline(

    0,

    color="firebrick",
    linestyle="--",
    linewidth=3.2,
    zorder=1

)

# ======================================================================
# NUMERIC LABELS IN A SEPARATE RIGHT-HAND COLUMN
# ======================================================================

x_min = forest_df["Lower"].min()
x_max = forest_df["Upper"].max()
x_range = x_max - x_min

estimate_column_x = x_max + 0.85 * x_range

for y, mean, lower, upper in zip(

    ypos,
    forest_df["Mean"],
    forest_df["Lower"],
    forest_df["Upper"]

):

    label = f"{mean:.2f} [{lower:.2f}, {upper:.2f}]"

    ax.text(

        estimate_column_x,
        y,

        label,

        va="center",
        ha="left",

        fontsize=21,
        color="black",

        clip_on=False

    )

# ======================================================================
# AXES AND LABELS
# ======================================================================

ax.set_yticks(ypos)

ax.set_yticklabels(

    forest_df["Parameter"],
    fontsize=26

)

ax.set_xlabel(

    "Posterior estimate with 95% HDI",

    fontsize=32,
    labelpad=22

)

ax.set_ylabel("")

# Add strong left/right padding
ax.set_xlim(

    x_min - 0.45 * x_range,
    x_max + 1.75 * x_range

)

# Add vertical padding
ax.set_ylim(

    ypos.min() - 1.10,
    ypos.max() + 1.10

)

# Put first row at the top
ax.invert_yaxis()

# ======================================================================
# GRID AND CLEANUP
# ======================================================================

ax.grid(

    axis="x",
    linewidth=1.4,
    alpha=0.45

)

ax.grid(

    axis="y",
    visible=False

)

sns.despine(

    ax=ax,
    left=True,
    bottom=False

)

ax.tick_params(

    axis="y",
    length=0,
    pad=18

)

ax.tick_params(

    axis="x",
    labelsize=24,
    pad=10

)

# Leave explicit space for title/subtitle and left labels
fig.subplots_adjust(

    left=0.25,
    right=0.97,
    top=0.86,
    bottom=0.13

)

# ======================================================================
# SAVE HIGH-RESOLUTION FIGURE
# ======================================================================

# plt.savefig(

#     "feature_model_forest_plot_publication.png",
#     dpi=600,
#     bbox_inches="tight"

# )

# plt.savefig(

#     "feature_model_forest_plot_publication.pdf",
#     bbox_inches="tight"

# )

plt.show()

# %% EMPIRICAL NORMATIVE VALUE LANDSCAPE
# OP_V ACROSS BELIEF AND ENERGY
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ----------------------------------------------------------------------
# BELIEF
# ----------------------------------------------------------------------

belief_mean = (

    idata
    .posterior["belief_t"]
    .mean(
        dim=("chain", "draw")
    )
    .values

)

# ----------------------------------------------------------------------
# DATAFRAME
# ----------------------------------------------------------------------

plot_df = pd.DataFrame({

    "belief": belief_mean,

    "energy": df_model[
        "current_energy_participant"
    ].values,

    "OP_V": df_model[
        "OP_V"
    ].values

})

# ----------------------------------------------------------------------
# BELIEF BINS
# ----------------------------------------------------------------------

plot_df["belief_bin"] = pd.qcut(

    plot_df["belief"],

    q=10,

    labels=False

)

# ----------------------------------------------------------------------
# AGGREGATE
# ----------------------------------------------------------------------

summary = (

    plot_df

    .groupby(
        ["belief_bin", "energy"]
    )

    .agg(

        belief=("belief", "mean"),

        OP_V=("OP_V", "mean")

    )

    .reset_index()

)

# ----------------------------------------------------------------------
# FIGURE
# ----------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10,7)
)

for energy in sorted(
    summary.energy.unique()
):

    tmp = summary[
        summary.energy == energy
    ]

    ax.plot(

        tmp["belief"],

        tmp["OP_V"],

        linewidth=4,

        marker="o",

        markersize=8,

        label=f"Energy {energy}"

    )

ax.axhline(

    0,

    color="black",

    linestyle="--",

    linewidth=2

)

ax.set_xlabel(

    "Belief",

    fontsize=22,



)

ax.set_ylabel(

    "Normative ΔQ (OP_V)",

    fontsize=22,



)

ax.tick_params(
    labelsize=18
)

ax.legend(
    fontsize=16
)

sns.despine()

plt.tight_layout()
plt.show()

# %% MARGIINAL EFFECTS

# ======================================================================
# POSTERIOR DRAWS
# ======================================================================

posterior = idata_feature.posterior

intercept = (
    posterior["mu_intercept_agent"]
    .stack(sample=("chain","draw"))
    .values
)

beta_bw = (
    posterior["mu_beta_bw_agent"]
    .stack(sample=("chain","draw"))
    .values
)

beta_ce = (
    posterior["mu_beta_ce_agent"]
    .stack(sample=("chain","draw"))
    .values
)

beta_weather_learn = (
    posterior["mu_beta_weather_learn"]
    .stack(sample=("chain","draw"))
    .values
)

beta_energy_learn = (
    posterior["mu_beta_energy_learn"]
    .stack(sample=("chain","draw"))
    .values
)

belief_grid = np.linspace(
    0,
    1,
    100
)

trial_mean = trial_scaled.mean()

# ======================================================================
# WEATHER EFFECT ACROSS BELIEF
# ΔP(good weather) - ΔP(bad weather)
# ======================================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

agent_names = [
    "All Cooperate",
    "Random",
    "All Defect"
]

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18,4),
    sharey=True
)

for a, ax in enumerate(axes):

    weather_effect_draws = []

    for belief in belief_grid:

        certainty = (
            2
            *
            np.abs(
                belief - 0.5
            )
        )

        # --------------------------------------------------
        # BAD WEATHER
        # --------------------------------------------------

        eta_bad = (

            intercept[a]

            +

            beta_ce[a]
            *
            certainty
            *
            energy_self_arr.mean()

            +

            beta_energy_learn
            *
            energy_self_arr.mean()
            *
            trial_mean

        )

        p_bad = (
            1
            /
            (
                1
                +
                np.exp(
                    -eta_bad
                )
            )
        )

        # --------------------------------------------------
        # GOOD WEATHER
        # --------------------------------------------------

        eta_good = (

            intercept[a]

            +

            beta_bw[a]
            *
            belief

            +

            beta_ce[a]
            *
            certainty
            *
            energy_self_arr.mean()

            +

            beta_weather_learn
            *
            trial_mean

            +

            beta_energy_learn
            *
            energy_self_arr.mean()
            *
            trial_mean

        )

        p_good = (
            1
            /
            (
                1
                +
                np.exp(
                    -eta_good
                )
            )
        )

        weather_effect_draws.append(
            p_good - p_bad
        )

    weather_effect_draws = np.asarray(
        weather_effect_draws
    )

    mean = weather_effect_draws.mean(
        axis=1
    )

    low = np.percentile(
        weather_effect_draws,
        2.5,
        axis=1
    )

    high = np.percentile(
        weather_effect_draws,
        97.5,
        axis=1
    )

    ax.plot(

        belief_grid,

        mean,

        linewidth=4,

        color="black"

    )

    ax.fill_between(

        belief_grid,

        low,

        high,

        alpha=.25,

        color="black"

    )

    ax.axhline(

        0,

        linestyle="--",

        linewidth=2,

        color="red"

    )

    ax.set_title(

        agent_names[a],

        fontsize=22,

    

    )

    ax.tick_params(
        labelsize=16
    )

axes[0].set_ylabel(

    "Weather effect\nP(good)-P(bad)",

    fontsize=22,



)

for ax in axes:

    ax.set_xlabel(

        "Belief",

        fontsize=22,

    

    )

sns.despine()

plt.tight_layout()

# plt.savefig(

#     "weather_effect_belief.png",

#     dpi=600,

#     bbox_inches="tight"

# )

plt.show()

# ======================================================================
# ENERGY EFFECT ACROSS CERTAINTY
# BY OPPONENT
# ======================================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ======================================================================
# CERTAINTY GRID
# ======================================================================

certainty_grid = np.linspace(
    0,
    1,
    100
)

# ======================================================================
# ENERGY LEVELS
# ======================================================================

energy_levels = [

    np.percentile(
        energy_self_arr,
        10
    ),

    np.percentile(
        energy_self_arr,
        90
    )

]

# ======================================================================
# OPPONENT LABELS
# ======================================================================

agent_names = [
    "All Cooperate",
    "Random",
    "All Defect"
]

# ======================================================================
# CONSTANTS
# ======================================================================

weather_mean = weather_arr.mean()

trial_mean = trial_scaled.mean()

belief_mean = 0.5

# ======================================================================
# FIGURE
# ======================================================================

fig, axes = plt.subplots(

    1,

    3,

    figsize=(18,4),

    sharey=True

)

# ======================================================================
# LOOP OVER OPPONENTS
# ======================================================================

for a, ax in enumerate(axes):

    # ----------------------------------------------------------
    # LOOP OVER ENERGY LEVELS
    # ----------------------------------------------------------

    for energy in energy_levels:

        curves = []

        # ------------------------------------------------------
        # LOOP OVER CERTAINTY GRID
        # ------------------------------------------------------

        for certainty in certainty_grid:

            eta = (

                intercept[a]

                +

                beta_bw[a]
                *
                belief_mean
                *
                weather_mean

                +

                beta_ce[a]
                *
                certainty
                *
                energy

                +

                beta_weather_learn
                *
                weather_mean
                *
                trial_mean

                +

                beta_energy_learn
                *
                energy
                *
                trial_mean

            )

            p = (
                1
                /
                (
                    1
                    +
                    np.exp(-eta)
                )
            )

            curves.append(
                p
            )

        curves = np.asarray(
            curves
        )

        e_mean = curves.mean(
            axis=1
        )

        low = np.percentile(

            curves,

            2.5,

            axis=1

        )

        high = np.percentile(

            curves,

            97.5,

            axis=1

        )

        label = (

            "Low energy"

            if energy == energy_levels[0]

            else

            "High energy"

        )

        ax.plot(

            certainty_grid,

            e_mean,

            linewidth=4,

            label=label

        )

        ax.fill_between(

            certainty_grid,

            low,

            high,

            alpha=.25

        )

    # ----------------------------------------------------------
    # PANEL FORMATTING
    # ----------------------------------------------------------

    ax.set_title(

        agent_names[a],

        fontsize=22,

    

    )

    ax.tick_params(

        labelsize=16

    )

# ======================================================================
# AXES
# ======================================================================

axes[0].set_ylabel(

    "Predicted cooperation\nprobability",

    fontsize=22,



)

for ax in axes:

    ax.set_xlabel(

        "Certainty",

        fontsize=22,

    

    )

axes[0].legend(

    fontsize=16

)

sns.despine()

plt.tight_layout()

# plt.savefig(

#     "energy_effect_certainty_by_opponent.png",

#     dpi=600,

#     bbox_inches="tight"

# )

plt.show()

# %%
# -------- VISUALIZE LEARNING EFFECTS FEATURE MODEL --------
# ==========================================================
# %% WEATHER LEARNING EFFECT
# EARLY vs MIDDLE vs LATE
# ======================================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

belief_grid = np.linspace(
    0,
    1,
    100
)

agent_names = [
    "All Cooperate",
    "Random",
    "All Defect"
]

# ----------------------------------------------------------
# TRIAL STAGES
# ----------------------------------------------------------

trial_levels = {

    "Early": 0.0,
    "Middle": 0.5,
    "Late": 1.0

}

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18,6),
    sharey=True
)

for a, ax in enumerate(axes):

    for label, trial_val in trial_levels.items():

        curves = []

        for belief in belief_grid:

            certainty = (
                2
                *
                np.abs(
                    belief - 0.5
                )
            )

            # --------------------------------------
            # BAD WEATHER
            # --------------------------------------

            eta_bad = (

                intercept[a]

                +

                beta_ce[a]
                *
                certainty
                *
                energy_self_arr.mean()

                +

                beta_energy_learn
                *
                energy_self_arr.mean()
                *
                trial_val

            )

            p_bad = (
                1
                /
                (
                    1
                    +
                    np.exp(
                        -eta_bad
                    )
                )
            )

            # --------------------------------------
            # GOOD WEATHER
            # --------------------------------------

            eta_good = (

                intercept[a]

                +

                beta_bw[a]
                *
                belief

                +

                beta_ce[a]
                *
                certainty
                *
                energy_self_arr.mean()

                +

                beta_weather_learn
                *
                trial_val

                +

                beta_energy_learn
                *
                energy_self_arr.mean()
                *
                trial_val

            )

            p_good = (
                1
                /
                (
                    1
                    +
                    np.exp(
                        -eta_good
                    )
                )
            )

            curves.append(
                p_good - p_bad
            )

        curves = np.asarray(
            curves
        )

        mean = curves.mean(
            axis=1
        )

        low = np.percentile(
            curves,
            2.5,
            axis=1
        )

        high = np.percentile(
            curves,
            97.5,
            axis=1
        )

        ax.plot(

            belief_grid,

            mean,

            linewidth=4,

            label=label

        )

        ax.fill_between(

            belief_grid,

            low,

            high,

            alpha=.20

        )

    ax.axhline(

        0,

        color="black",

        linestyle="--",

        linewidth=2

    )

    ax.set_title(

        agent_names[a],

        fontsize=22,

    

    )

    ax.tick_params(
        labelsize=16
    )

axes[0].set_ylabel(

    "Weather effect\nP(good)-P(bad)",

    fontsize=22,



)

for ax in axes:

    ax.set_xlabel(

        "Belief",

        fontsize=22,

    

    )

axes[0].legend(
    fontsize=16
)

sns.despine()

plt.tight_layout()

# plt.savefig(
#     "weather_learning_effect.png",
#     dpi=600,
#     bbox_inches="tight"
# )

plt.show()

# %% BELIEF LEARNING RATES LOGIT SCALE
# ======================================================================

import arviz as az
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

az.plot_forest(

    idata_feature,

    var_names=[
        "mu_alpha_agent"
    ],

    combined=True,

    hdi_prob=0.95,

    figsize=(8,4)

)

plt.title(
    "Posterior belief learning rates",
    fontsize=20,

)

plt.tight_layout()

plt.show()

# %% BELIEF LEARNING RATES PROBABILITY SCALE
# ======================================================================

import numpy as np
import matplotlib.pyplot as plt

# ======================================================================
# EXTRACT POSTERIOR
# ======================================================================

alpha_post = (
    idata_feature.posterior["alpha"]
    .values
)

n_draws = (
    alpha_post.shape[0]
    *
    alpha_post.shape[1]
)

alpha_post = alpha_post.reshape(
    n_draws,
    n_pairs
)

# ======================================================================
# AGENT-SPECIFIC POSTERIORS
# ======================================================================

agent_draws = []

for a in range(n_agents):

    mask = (
        pair_agent == a
    )

    alpha_agent = (
        alpha_post[:, mask]
        .mean(axis=1)
    )

    agent_draws.append(
        alpha_agent
    )

# ======================================================================
# HISTOGRAM DENSITIES
# ======================================================================

fig, ax = plt.subplots(
    figsize=(8,6)
)

for a in range(n_agents):

    ax.hist(

        agent_draws[a],

        bins=50,

        density=True,

        alpha=.4,

        label=agent_names[a]

    )

ax.set_title(
    "Posterior Distribution of Belief Learning Rates",
    fontsize=24,
    pad=18
)

ax.set_xlabel(
    "Learning rate α",
    fontsize=22,

)

ax.set_ylabel(
    "Posterior density",
    fontsize=22,

)

ax.tick_params(
    labelsize=16
)

ax.legend(
    fontsize=16
)

plt.tight_layout()

plt.show()

# %% BELIEF TRAJECTORIES BY OPPONENT FEATURE-BASED MODEL
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ======================================================================
# EXTRACT LEARNING RATE
# ======================================================================

alpha_post = (
    idata_feature.posterior["alpha"]
    .values
)

# chain × draw × pair

n_draws = (
    alpha_post.shape[0]
    *
    alpha_post.shape[1]
)

alpha_post = alpha_post.reshape(
    n_draws,
    n_pairs
)

# ======================================================================
# RECONSTRUCT BELIEF TRAJECTORIES
# ======================================================================

belief_post = np.zeros(
    (
        n_draws,
        len(opp_arr)
    ),
    dtype=np.float32
)

for d in range(n_draws):

    belief_prev = 0.5

    for t in range(len(opp_arr)):

        if reset_arr[t] == 1:

            belief_prev = 0.5

        belief_post[d, t] = belief_prev

        a = alpha_post[
            d,
            pair_idx[t]
        ]

        belief_prev = (

            belief_prev

            +

            a

            *
            (
                opp_arr[t]
                -
                belief_prev
            )

        )

# # ======================================================================
# # EXTRACT BELIEF POSTERIOR
# # ======================================================================

# belief_post = (
#     idata_feature.posterior["belief_t"]
#     .values
# )

# # shape:
# # chain x draw x observation

# n_draws = (
#     belief_post.shape[0]
#     *
#     belief_post.shape[1]
# )

# belief_post = belief_post.reshape(
#     n_draws,
#     belief_post.shape[-1]
# )

# ======================================================================
# FIND MINIMUM SEQUENCE LENGTH PER AGENT
# ======================================================================

min_lengths = {}

for agent in np.unique(agent_idx):

    tmp = df_model.copy()

    tmp = tmp[
        tmp["agent_idx"] == agent
    ]

    seq_lengths = (

        tmp
        .groupby(
            ["subj_idx", "sequence_id"]
        )
        .size()
    )

    min_lengths[agent] = (
        seq_lengths.min()
    )

print(min_lengths)

# ======================================================================
# FIGURE
# ======================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18,4),
    sharey=True
)

agent_names = [
    "All Cooperate",
    "Random",
    "All Defect"
]

# ======================================================================
# LOOP OVER AGENTS
# ======================================================================

for a, ax in enumerate(axes):

    min_len = min_lengths[a]

    belief_curves = []

    # --------------------------------------------------------------
    # LOOP OVER SUBJECT × SEQUENCE
    # --------------------------------------------------------------

    for (subj, seq), idxs in (

        df_model[
            df_model["agent_idx"] == a
        ]

        .groupby(
            ["subj_idx", "sequence_id"]
        )

        .groups.items()

    ):

        idxs = np.asarray(
            list(idxs)
        )

        idxs = idxs[
            np.argsort(
                trial_idx[idxs]
            )
        ]

        idxs = idxs[:min_len]

        curve = belief_post[
            :,
            idxs
        ]

        belief_curves.append(
            curve
        )

    # --------------------------------------------------------------
    # STACK
    # --------------------------------------------------------------

    belief_curves = np.stack(
        belief_curves,
        axis=1
    )

    # dimensions:
    #
    # draws
    # sequences
    # trials

    draw_means = (
        belief_curves
        .mean(axis=1)
    )

    mean = (
        draw_means
        .mean(axis=0)
    )

    low = np.percentile(
        draw_means,
        2.5,
        axis=0
    )

    high = np.percentile(
        draw_means,
        97.5,
        axis=0
    )

    trials = np.arange(
        min_len
    )

    ax.plot(

        trials,

        mean,

        linewidth=4

    )

    ax.fill_between(

        trials,

        low,

        high,

        alpha=.25

    )

    ax.set_title(

        agent_names[a],

        fontsize=22,

    

    )

    ax.tick_params(
        labelsize=16
    )

# ======================================================================
# FORMATTING
# ======================================================================

axes[0].set_ylabel(

    "Posterior belief",

    fontsize=22,



)

for ax in axes:

    ax.set_xlabel(

        "Trial",

        fontsize=22,

    

    )

    ax.set_ylim(
        0,
        1
    )

sns.despine()

plt.tight_layout()

# plt.savefig(
#     "belief_trajectories.png",
#     dpi=600,
#     bbox_inches="tight"
# )

plt.show()

# %%
# -------- VISUALIZE LEARNING EFFECTS ΔQ MODEL --------
# =====================================================
# %% ΔQ ALIGNMENT ACROSS LEARNING
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ======================================================================
# POSTERIOR BELIEFS
# ======================================================================

belief_post = (
    idata.posterior["belief_t"]
    .values
)

# chain x draw x observation

belief_post = belief_post.reshape(
    -1,
    belief_post.shape[-1]
)

# posterior mean belief

belief_mean = belief_post.mean(
    axis=0
)

# ======================================================================
# RECONSTRUCT ΔQ
# ======================================================================

q_coop = (

    belief_mean * R_arr

    +

    (1 - belief_mean) * S_arr

)

q_defect = (

    belief_mean * T_arr

    +

    (1 - belief_mean) * P_arr

)

delta_q = (
    q_coop
    -
    q_defect
)

# ======================================================================
# DATAFRAME
# ======================================================================

plot_df = pd.DataFrame({

    "agent": agent_idx,

    "trial": trial_idx,

    "choice": y_arr,

    "delta_q": delta_q

})

# ======================================================================
# AGENT-WISE TRIAL PHASES
# ======================================================================

plot_df["phase"] = np.nan

for a in np.unique(agent_idx):

    mask = (
        plot_df["agent"] == a
    )

    plot_df.loc[
        mask,
        "phase"
    ] = pd.qcut(

        plot_df.loc[
            mask,
            "trial"
        ],

        q=3,

        labels=[
            "Early",
            "Middle",
            "Late"
        ]

    )

# ======================================================================
# FIGURE
# ======================================================================

agent_names = [
    "All Cooperate",
    "Random",
    "All Defect"
]

fig, axes = plt.subplots(

    1,
    3,

    figsize=(18,6),

    sharey=True

)

# ======================================================================
# LOOP AGENTS
# ======================================================================

for a, ax in enumerate(axes):

    df_agent = plot_df[
        plot_df["agent"] == a
    ]

    for phase in [

        "Early",
        "Middle",
        "Late"

    ]:

        tmp = df_agent[
            df_agent["phase"] == phase
        ]

        # ----------------------------------------------------------
        # ΔQ bins
        # ----------------------------------------------------------

        tmp = tmp.copy()

        tmp["dq_bin"] = pd.qcut(

            tmp["delta_q"],

            q=10,

            duplicates="drop"

        )

        curve = (

            tmp

            .groupby(
                "dq_bin"
            )

            .agg(

                delta_q=(
                    "delta_q",
                    "mean"
                ),

                coop=(
                    "choice",
                    "mean"
                )

            )

            .reset_index()

        )

        ax.plot(

            curve["delta_q"],

            curve["coop"],

            marker="o",

            linewidth=4,

            markersize=8,

            label=phase

        )

    ax.set_title(

        agent_names[a],

        fontsize=22,

    

    )

    ax.tick_params(
        labelsize=16
    )

# ======================================================================
# FORMATTING
# ======================================================================

axes[0].set_ylabel(

    "Cooperation probability",

    fontsize=22,



)

for ax in axes:

    ax.set_xlabel(

        "Belief-based ΔQ",

        fontsize=22,

    

    )

axes[0].legend(
    fontsize=16
)

sns.despine()

plt.tight_layout()

# plt.savefig(

#     "deltaq_alignment_across_learning.png",

#     dpi=600,

#     bbox_inches="tight"

# )

plt.show()

# %% EARLY / MIDDLE / LATE ΔQ POLICY CURVES
# ======================================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ======================================================================
# POSTERIOR DRAWS
# ======================================================================

beta_q = (

    idata.posterior["mu_beta_agent"]
    .values

)

# chain x draw x agent

beta_q = beta_q.reshape(
    -1,
    3
)

beta_learn = (

    idata.posterior["mu_beta_learn"]
    .values
    .ravel()

)

# ======================================================================
# TRIAL PHASES
# ======================================================================

trial_phases = {

    "Early" : 0.0,

    "Middle": 0.5,

    "Late"  : 1.0

}

# ======================================================================
# ΔQ GRID
# ======================================================================

dq_grid = np.linspace(

    np.percentile(
        delta_q,
        1
    ),

    np.percentile(
        delta_q,
        99
    ),

    100

)

# ======================================================================
# FIGURE
# ======================================================================

agent_names = [

    "All Cooperate",

    "Random",

    "All Defect"

]

fig, axes = plt.subplots(

    1,
    3,

    figsize=(18,6),

    sharey=True

)

# ======================================================================
# LOOP AGENTS
# ======================================================================

for a, ax in enumerate(axes):

    for phase_name, trial_value in trial_phases.items():

        curves = []

        # ----------------------------------------------------------
        # posterior predictive policy
        # ----------------------------------------------------------

        for d in range(len(beta_learn)):

            beta_eff = (

                beta_q[d, a]

                +

                beta_learn[d]
                *
                trial_value

            )

            p = 1 / (

                1

                +

                np.exp(

                    -beta_eff
                    *
                    dq_grid

                )

            )

            curves.append(
                p
            )

        curves = np.asarray(
            curves
        )

        mean = curves.mean(
            axis=0
        )

        low = np.percentile(
            curves,
            2.5,
            axis=0
        )

        high = np.percentile(
            curves,
            97.5,
            axis=0
        )

        ax.plot(

            dq_grid,

            mean,

            linewidth=4,

            label=phase_name

        )

        ax.fill_between(

            dq_grid,

            low,

            high,

            alpha=.20

        )

    ax.axvline(

        0,

        color="black",

        linestyle="--",

        linewidth=2

    )

    ax.set_title(

        agent_names[a],

        fontsize=22,

    

    )

    ax.tick_params(
        labelsize=16
    )

# ======================================================================
# FORMATTING
# ======================================================================

axes[0].set_ylabel(

    "Predicted cooperation probability",

    fontsize=22,



)

for ax in axes:

    ax.set_xlabel(

        "Belief-based ΔQ",

        fontsize=22,

    

    )

axes[0].legend(
    fontsize=16
)

sns.despine()

plt.tight_layout()

# plt.savefig(

#     "deltaq_learning_policy_curves.png",

#     dpi=600,

#     bbox_inches="tight"

# )

plt.show()

# %% EFFECTIVE ΔQ WEIGHT ACROSS EXPERIENCE
# ======================================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

agent_names = [
    "All Cooperate",
    "Random",
    "All Defect"
]

# ------------------------------------------------------------------
# posterior draws
# ------------------------------------------------------------------

beta_q = (
    idata.posterior["mu_beta_agent"]
    .values
)

# chains × draws × agent
beta_q = beta_q.reshape(
    -1,
    3
)

beta_learn = (
    idata.posterior["mu_beta_learn"]
    .values
    .ravel()
)

# ------------------------------------------------------------------
# trial grid
# ------------------------------------------------------------------

trial_grid = np.linspace(
    0,
    1,
    100
)

# ------------------------------------------------------------------
# figure
# ------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10,7)
)

for a in range(3):

    mean_curve = []
    low_curve = []
    high_curve = []

    for t in trial_grid:

        eff = (
            beta_q[:, a]
            +
            beta_learn * t
        )

        mean_curve.append(
            eff.mean()
        )

        low_curve.append(
            np.percentile(
                eff,
                2.5
            )
        )

        high_curve.append(
            np.percentile(
                eff,
                97.5
            )
        )

    mean_curve = np.asarray(mean_curve)
    low_curve = np.asarray(low_curve)
    high_curve = np.asarray(high_curve)

    ax.plot(
        trial_grid,
        mean_curve,
        linewidth=4,
        label=agent_names[a]
    )

    ax.fill_between(
        trial_grid,
        low_curve,
        high_curve,
        alpha=.25
    )

ax.set_xlabel(
    "Normalized trial",
    fontsize=24,

)

ax.set_ylabel(
    "Effective ΔQ sensitivity",
    fontsize=24,

)

ax.tick_params(
    labelsize=18
)

ax.legend(
    fontsize=16
)

sns.despine()

plt.tight_layout()

# plt.savefig(
#     "deltaq_learning_effect.png",
#     dpi=600,
#     bbox_inches="tight"
# )

plt.show()

# %%