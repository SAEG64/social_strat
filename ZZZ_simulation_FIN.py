# %% 
# Simulation Analysis to Recover Behavior Qualitativey
# =============================================================================
# %% DEFINE ENVIRONMENT

# =============================================================================
# GAME DYNAMICS - TRANSITION MATRIX
# =============================================================================

import numpy as np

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
        # RANDOM-AGENT VALUE FUNCTION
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

    return q_table_pure

# %% REPRESENTATIONAL LEARNING AGENT

# =============================================================================
# REPRESENTATIONAL POLICY AGENT
# =============================================================================

import numpy as np
import pandas as pd
import arviz as az
from scipy.special import expit

# ---------------------------------------------------------------------
# LOAD AND CHECK PAIR ORDER STORED IN EMPIRICAL IDATA
# ---------------------------------------------------------------------

idata_emp = az.from_netcdf(
    "feature_model_20260614_030136.nc"
)

print("\nInferenceData groups:")
print(idata_emp.groups())

print("\nPosterior alpha shape:")
print(idata_emp.posterior["alpha"].shape)

if "constant_data" in idata_emp.groups():

    print("\nconstant_data variables:")
    print(list(idata_emp.constant_data.data_vars))

else:

    print("\nNo constant_data group found.")

pair_data = idata_emp.constant_data["pair_data"].values.astype(int)
agent_data = idata_emp.constant_data["agent_data"].values.astype(int)

pair_first_idx = np.unique(
    pair_data,
    return_index=True
)[1]

pair_agent_from_idata = agent_data[pair_first_idx]

pair_order_table = pd.DataFrame({

    "pair_idx": np.arange(len(pair_agent_from_idata)),
    "agent_idx": pair_agent_from_idata

})

agent_label_map = {
    0: "allC",
    1: "random",
    2: "allD"
}

pair_order_table["agent"] = (
    pair_order_table["agent_idx"]
    .map(agent_label_map)
)

print("\nFirst 20 pair indices in saved empirical model:")
print(pair_order_table.head(20))

print("\nPair indices by agent in saved empirical model:")

for agent in ["allC", "allD", "random"]:

    idx = pair_order_table.loc[
        pair_order_table["agent"] == agent,
        "pair_idx"
    ].values

    print(
        f"{agent:>8}:",
        idx[:20],
        "... n =",
        len(idx)
    )

alpha_samples = (
    idata_emp.posterior["alpha"]
    .values
)

# (chain, draw, pair)
# -> (posterior_draw, pair)

# =============================================================================
# EMPIRICAL LEARNING RATE DISTRIBUTION
# =============================================================================

alpha_samples = alpha_samples.reshape(

    alpha_samples.shape[0]
    *
    alpha_samples.shape[1],

    alpha_samples.shape[2]

)

n_posterior_draws = (
    alpha_samples.shape[0]
)

n_pairs = (
    alpha_samples.shape[1]
)

# print(
#     f"{n_posterior_draws} posterior draws"
# )

# print(
#     f"{n_pairs} empirical pairs"
# )

# =============================================================================
# EMPIRICAL INTERCEPT POSTERIOR SAMPLES
# =============================================================================
# Goal:
# Create intercept_samples with shape:
#
#     posterior_draw × pair
#
# so that intercept sampling is equivalent to alpha sampling.
# =============================================================================

posterior_vars = list(idata_emp.posterior.data_vars)

print("\nPosterior variables:")
print(posterior_vars)

if "intercept" in posterior_vars:

    print("\nUsing existing pair-level intercept posterior: intercept")

    intercept_samples = (
        idata_emp
        .posterior["intercept"]
        .values
    )

    # chain, draw, pair -> posterior_draw, pair
    intercept_samples = intercept_samples.reshape(
        intercept_samples.shape[0] * intercept_samples.shape[1],
        intercept_samples.shape[2]
    )

    INTERCEPT_LEVEL = "pair"

elif (
    "mu_intercept_agent" in posterior_vars
    and
    "z_intercept" in posterior_vars
    and
    "sigma_intercept" in posterior_vars
):

    print("\nReconstructing pair-level intercept from mu_intercept_agent, z_intercept, sigma_intercept")

    mu_intercept_agent = (
        idata_emp
        .posterior["mu_intercept_agent"]
        .values
    )

    z_intercept = (
        idata_emp
        .posterior["z_intercept"]
        .values
    )

    sigma_intercept = (
        idata_emp
        .posterior["sigma_intercept"]
        .values
    )

    # --------------------------------------------------
    # Shapes expected:
    # mu_intercept_agent: chain, draw, agent
    # z_intercept:        chain, draw, pair
    # sigma_intercept:    chain, draw
    # or possibly:        chain, draw, agent
    # --------------------------------------------------

    n_chain = mu_intercept_agent.shape[0]
    n_draw = mu_intercept_agent.shape[1]

    # pair_agent_from_idata should already be recovered from constant_data
    # shape: pair
    pair_agent_idx = pair_agent_from_idata.astype(int)

    # agent mean for each pair
    mu_pair = mu_intercept_agent[:, :, pair_agent_idx]

    # handle scalar or agent-specific sigma
    if sigma_intercept.ndim == 2:

        sigma_pair = sigma_intercept[:, :, None]

    elif sigma_intercept.ndim == 3:

        sigma_pair = sigma_intercept[:, :, pair_agent_idx]

    else:

        raise ValueError(
            f"Unexpected sigma_intercept shape: {sigma_intercept.shape}"
        )

    intercept_pair = (
        mu_pair
        +
        z_intercept * sigma_pair
    )

    # chain, draw, pair -> posterior_draw, pair
    intercept_samples = intercept_pair.reshape(
        n_chain * n_draw,
        intercept_pair.shape[2]
    )

    INTERCEPT_LEVEL = "pair_reconstructed"

elif "mu_intercept_agent" in posterior_vars:

    print("\nWARNING: Only group-level mu_intercept_agent found.")
    print("This is NOT equivalent to pair-level alpha sampling.")

    intercept_samples = (
        idata_emp
        .posterior["mu_intercept_agent"]
        .values
    )

    # chain, draw, agent -> posterior_draw, agent
    intercept_samples = intercept_samples.reshape(
        intercept_samples.shape[0] * intercept_samples.shape[1],
        intercept_samples.shape[2]
    )

    INTERCEPT_LEVEL = "agent"

else:

    raise KeyError(
        "Could not find intercept, reconstructed intercept components, "
        "or mu_intercept_agent in idata_emp.posterior."
    )

print("\nIntercept samples shape:")
print(intercept_samples.shape)

print("\nIntercept level:")
print(INTERCEPT_LEVEL)

# =============================================================================
# EMPIRICAL PAIR MAPPING
# =============================================================================

EMPIRICAL_AGENT_ORDER = [
    "allC",
    "random",
    "allD"
]

EMPIRICAL_AGENT_CODE = {
    "allC": 0,
    "random": 1,
    "allD": 2
}

EMPIRICAL_CODE_TO_AGENT = {
    v: k for k, v in EMPIRICAL_AGENT_CODE.items()
}

pair_data = (
    idata_emp
    .constant_data["pair_data"]
    .values
    .astype(int)
)

agent_data = (
    idata_emp
    .constant_data["agent_data"]
    .values
    .astype(int)
)

pair_first_idx = np.unique(
    pair_data,
    return_index=True
)[1]

pair_agent_from_idata = (
    agent_data[pair_first_idx]
    .astype(int)
)

pair_order_table = pd.DataFrame({

    "pair_idx": np.arange(len(pair_agent_from_idata)),
    "agent_idx": pair_agent_from_idata

})

pair_order_table["agent"] = (
    pair_order_table["agent_idx"]
    .map(EMPIRICAL_CODE_TO_AGENT)
)

print("\nEmpirical pair order recovered from idata:")
print(pair_order_table.head(20))

emp_alpha_pairs = {

    agent:
        pair_order_table.loc[
            pair_order_table["agent"] == agent,
            "pair_idx"
        ].values

    for agent in EMPIRICAL_AGENT_ORDER

}

allC_pairs = emp_alpha_pairs["allC"]
random_pairs = emp_alpha_pairs["random"]
allD_pairs = emp_alpha_pairs["allD"]

print("\n" + "=" * 80)
print("EMPIRICAL ALPHA PAIR MAPPING USED IN SIMULATION")
print("=" * 80)

for agent in EMPIRICAL_AGENT_ORDER:

    idx = emp_alpha_pairs[agent]

    print(
        f"{agent:>8}:",
        idx[:15],
        "... n =",
        len(idx)
    )

# =============================================================================
# FIXED EMPIRICAL INTERCEPT BY AGENT
# =============================================================================
#
# Goal:
# Use one fixed empirical intercept per opponent type.
#
# This preserves a baseline cooperation/defection tendency per agent type,
# but prevents simulated subjects from having idiosyncratic intercepts
# that compete with the representational feature mechanism.
#
# Intercepts are on the LOGIT scale.
# =============================================================================

if "mu_intercept_agent" in idata_emp.posterior.data_vars:

    print("\nUsing posterior mean of mu_intercept_agent as fixed intercept by agent.")

    mu_intercept_agent_samples = (
        idata_emp
        .posterior["mu_intercept_agent"]
        .values
    )

    # chain, draw, agent -> agent
    fixed_intercept_by_agent_array = (
        mu_intercept_agent_samples
        .mean(axis=(0, 1))
    )

    FIXED_INTERCEPT_LOOKUP = {

        "allC": float(
            fixed_intercept_by_agent_array[
                EMPIRICAL_AGENT_CODE["allC"]
            ]
        ),

        "random": float(
            fixed_intercept_by_agent_array[
                EMPIRICAL_AGENT_CODE["random"]
            ]
        ),

        "allD": float(
            fixed_intercept_by_agent_array[
                EMPIRICAL_AGENT_CODE["allD"]
            ]
        )

    }

else:

    print("\nWARNING: mu_intercept_agent not found.")
    print("Falling back to posterior mean of pair-level/reconstructed intercepts by agent.")

    FIXED_INTERCEPT_LOOKUP = {

        agent: float(
            intercept_samples[
                :,
                emp_alpha_pairs[agent]
            ].reshape(-1).mean()
        )

        for agent in EMPIRICAL_AGENT_ORDER

    }


print("\n" + "=" * 80)
print("FIXED INTERCEPT USED IN SIMULATION")
print("=" * 80)

for agent in EMPIRICAL_AGENT_ORDER:

    print(
        f"{agent:>8}: {FIXED_INTERCEPT_LOOKUP[agent]: .3f} "
        f"(p-baseline = {expit(FIXED_INTERCEPT_LOOKUP[agent]):.3f})"
    )

# =============================================================================
# DIAGNOSTIC: EMPIRICAL ALPHA SAMPLES BY AGENT
# =============================================================================

alpha_diag_rows = []

for agent in EMPIRICAL_AGENT_ORDER:

    idx = emp_alpha_pairs[agent]

    vals = alpha_samples[:, idx].reshape(-1)

    alpha_diag_rows.append({

        "agent": agent,
        "n_pairs": len(idx),
        "mean_alpha": vals.mean(),
        "sd_alpha": vals.std(),
        "q05": np.quantile(vals, 0.05),
        "q50": np.quantile(vals, 0.50),
        "q95": np.quantile(vals, 0.95)

    })

alpha_diag = pd.DataFrame(
    alpha_diag_rows
)

print("\nEmpirical alpha posterior samples by agent:")
print(
    alpha_diag.round(4)
)

# =============================================================================
# REPRESENTATIONAL POLICY AGENT
# =============================================================================

class RepresentationAgent:

    def __init__(
        self,
        mdp_q_table,
        rw_alpha=0.20,
        runner_up_weight=0.00,
        bw_strength=0.0,
        ce_strength=0.0,
        intercept=0.0,
        policy_gain = 1.6718
    ):

        self.mdp_q_table = mdp_q_table
        self.rw_alpha = rw_alpha

        self.bw_strength = bw_strength
        self.ce_strength = ce_strength

        self.intercept = intercept
        self.last_intercept = float(intercept)

        self.policy_gain = policy_gain

        self.feature_names = [

            "weather",
            "energy_self",
            "energy_other",
            "day"

        ]

        # ----------------------------------------------------------
        # UNSIGNED REPRESENTATION
        # ----------------------------------------------------------

        self.beta = np.ones(4) / 4

        # scalar sign used only for the current policy
        self.beta_sign = 1.0

        # signed policy coefficients used for choice
        self.beta_effective = self.beta.copy()

        # ======================================================
        # BELIEF COMPRESSION MEMORY
        # ======================================================

        self.global_feature_wins_belief = np.zeros(4)

        self.local_feature_wins_belief = {

            "allC": np.zeros(4),
            "random": np.zeros(4),
            "allD": np.zeros(4)

        }

        # ======================================================
        # CERTAINTY MEMORY
        # ======================================================

        self.global_feature_wins_certainty = np.zeros(4)

        self.local_feature_wins_certainty = {

            "allC": np.zeros(4),
            "random": np.zeros(4),
            "allD": np.zeros(4)

        }

        self.certainty_weight = 0.50
        self.current_agent = "random"

        # diagnostics
        self.winner_history = []
        self.belief_history = []
        self.importance_history = []

        self.last_q_sign = 1.0
        self.last_delta_q_current = 0.0
        self.last_q_coop_current = 0.0
        self.last_q_defect_current = 0.0

        self.last_beta_weather_effective = self.beta_effective[0]
        self.last_beta_energy_effective = self.beta_effective[1]
        self.last_beta_energy_other_effective = self.beta_effective[2]
        self.last_beta_day_effective = self.beta_effective[3]

        self.last_weather_term = 0.0
        self.last_energy_self_term = 0.0
        self.last_energy_other_term = 0.0
        self.last_day_term = 0.0
        self.last_bw_term = 0.0
        self.last_ce_term = 0.0
        self.last_logit = 0.0
        self.last_p_choice = 0.5
        self.last_certainty = 0.0

        # alive states only
        self.state_idx = [4, 5, 7, 8]
        self.days = [0, 1, 2]

        # ----------------------------------------------------------
        # PRECOMPUTED IMPORTANCE LOOKUPS
        # ----------------------------------------------------------

        self.belief_grid = np.linspace(
            0.0,
            1.0,
            101
        )

        self.uncertainty_grid = np.linspace(
            0.0,
            1.0,
            101
        )

        (
            self.belief_importance_lookup,
            self.uncertainty_importance_lookup

        ) = self.build_importance_lookups()

        # ----------------------------------------------------------
        # RESCORLA-WAGNER BELIEF MODEL
        # ----------------------------------------------------------

        self.belief = 0.5

        self.runner_up_weight = runner_up_weight

    # ==========================================================
    # FEATURES
    # ==========================================================

    def construct_features(
        self,
        weather,
        energy_self,
        energy_other,
        day
    ):

        return np.array([

            weather - 0.5,

            energy_self - 1.5,

            energy_other - 1.5,

            day - 1.0

        ])

    # ==========================================================
    # CURRENT ENERGY-SLOPE SIGN FOR POLICY
    # ==========================================================

    def compute_current_energy_policy_sign(self):

        """
        Compute the sign of the energy-self coefficient.

        This is NOT sign(deltaQ_current).

        It is the sign of the local ΔQ slope across self-energy:

            sign( ΔQ(energy_self=2) - ΔQ(energy_self=1) )

        Because the policy uses a centered energy feature:

            energy_feature = energy_self - 1.5

        the coefficient sign must encode whether increasing energy
        makes cooperation more or less valuable.
        """

        delta_q_by_energy = {}

        for e_self in [1, 2]:

            state_idx = (
                e_self * 3
                +
                self.current_energy_other
            )

            Q_state = self.mdp_q_table[

                state_idx,
                self.current_weather,
                self.current_day

            ]

            q_coop = (
                self.belief * Q_state[0]
                +
                (1.0 - self.belief) * Q_state[1]
            )

            q_defect = (
                self.belief * Q_state[2]
                +
                (1.0 - self.belief) * Q_state[3]
            )

            delta_q_by_energy[e_self] = float(
                q_coop
                -
                q_defect
            )

        delta_q_e1 = delta_q_by_energy[1]
        delta_q_e2 = delta_q_by_energy[2]

        energy_slope = (
            delta_q_e2
            -
            delta_q_e1
        )

        energy_sign = np.sign(
            energy_slope
        )

        if energy_sign == 0:

            energy_sign = 1.0

        # also store current state's ΔQ for diagnostics

        current_state_idx = (
            self.current_energy_self * 3
            +
            self.current_energy_other
        )

        Q_current = self.mdp_q_table[

            current_state_idx,
            self.current_weather,
            self.current_day

        ]

        q_coop_current = (
            self.belief * Q_current[0]
            +
            (1.0 - self.belief) * Q_current[1]
        )

        q_defect_current = (
            self.belief * Q_current[2]
            +
            (1.0 - self.belief) * Q_current[3]
        )

        delta_q_current = (
            q_coop_current
            -
            q_defect_current
        )

        self.beta_sign = float(energy_sign)

        self.last_q_sign = float(energy_sign)

        self.last_delta_q_current = float(delta_q_current)
        self.last_q_coop_current = float(q_coop_current)
        self.last_q_defect_current = float(q_defect_current)

        self.last_delta_q_energy_1 = float(delta_q_e1)
        self.last_delta_q_energy_2 = float(delta_q_e2)
        self.last_energy_slope_delta_q = float(energy_slope)

        return float(energy_sign)

    # ==========================================================
    # UPDATE EFFECTIVE POLICY BEFORE CHOICE
    # ==========================================================

    def update_effective_policy(self):

        # coefficient sign, not current-action sign
        energy_sign = self.compute_current_energy_policy_sign()

        # reset from unsigned representation every time
        self.beta_effective = self.beta.copy()

        # flip only self-energy coefficient
        self.beta_effective[1] *= energy_sign

        self.last_beta_weather_effective = float(
            self.beta_effective[0]
        )

        self.last_beta_energy_effective = float(
            self.beta_effective[1]
        )

        self.last_beta_energy_other_effective = float(
            self.beta_effective[2]
        )

        self.last_beta_day_effective = float(
            self.beta_effective[3]
        )

    # ==========================================================
    # POLICY
    # ==========================================================

    def get_choice_probability(
        self,
        x
    ):

        # --------------------------------------------------
        # CRITICAL:
        # compute ΔQ sign from current state and current belief
        # BEFORE generating the choice
        # --------------------------------------------------

        self.update_effective_policy()

        weather = x[0]
        energy_self = x[1]
        energy_other = x[2]
        day = x[3]

        belief = self.belief

        certainty = 2*abs(
            belief - 0.5
        )

        # --------------------------------------------------
        # BASE COMPRESSED POLICY
        # --------------------------------------------------

        weather_term = (

            self.beta_effective[0]
            *
            weather

        )

        energy_self_term = (

            self.beta_effective[1]
            *
            energy_self

        )

        energy_other_term = (

            self.beta_effective[2]
            *
            energy_other

        )

        day_term = (

            self.beta_effective[3]
            *
            day

        )

        # --------------------------------------------------
        # OPTIONAL ONLINE BELIEF MODULATION
        # --------------------------------------------------

        bw_term = (

            self.bw_strength
            *
            self.beta_effective[0]
            *
            belief
            *
            weather

        )

        # --------------------------------------------------
        # OPTIONAL ONLINE CERTAINTY MODULATION
        # --------------------------------------------------

        ce_term = (

            self.ce_strength
            *
            self.beta_effective[1]
            *
            certainty
            *
            energy_self

        )

        # --------------------------------------------------
        # TOTAL LOGIT
        # --------------------------------------------------

        feature_logit = (
            weather_term
            +
            energy_self_term
            +
            energy_other_term
            +
            day_term
            +
            bw_term
            +
            ce_term
        )

        logit = (
            self.intercept
            +
            self.policy_gain * feature_logit
        )

        logit = np.clip(
            logit,
            -20,
            20
        )

        p_choice = 1.0 / (

            1.0
            +
            np.exp(-logit)

        )

        # --------------------------------------------------
        # DIAGNOSTICS
        # --------------------------------------------------

        self.last_weather_term = float(weather_term)
        self.last_energy_self_term = float(energy_self_term)
        self.last_energy_other_term = float(energy_other_term)
        self.last_day_term = float(day_term)
        self.last_bw_term = float(bw_term)
        self.last_ce_term = float(ce_term)
        self.last_intercept = float(self.intercept)
        self.last_logit = float(logit)
        self.last_p_choice = float(p_choice)
        self.last_certainty = float(certainty)

        return p_choice

    def choose_action(
        self,
        x
    ):

        p = self.get_choice_probability(
            x
        )

        action = np.random.binomial(
            1,
            p
        )

        return action, p

    # ==========================================================
    # BELIEF UPDATE
    # ==========================================================

    def update_belief(
        self,
        opponent_action
    ):

        prediction_error = (

            opponent_action
            -
            self.belief

        )

        self.belief += (

            self.rw_alpha
            *
            prediction_error

        )

        self.belief = np.clip(

            self.belief,
            0.001,
            0.999

        )

    # ==========================================================
    # UNCERTAINTY-BASED IMPORTANCE
    # ==========================================================

    def compute_uncertainty_importance(self):

        uncertainty = 2 * abs(
            self.belief - 0.5
        )

        idx = int(
            round(
                uncertainty
                *
                (len(self.uncertainty_grid) - 1)
            )
        )

        idx = np.clip(
            idx,
            0,
            len(self.uncertainty_grid) - 1
        )

        return self.uncertainty_importance_lookup[idx]

    # ==========================================================
    # AXIS IMPORTANCE
    # ==========================================================

    @staticmethod
    def axis_importance(arr):

        total_var = np.var(arr)

        if total_var <= 1e-12:

            return np.ones(4) / 4

        es_means = arr.mean(axis=(1, 2, 3))
        eo_means = arr.mean(axis=(0, 2, 3))
        w_means = arr.mean(axis=(0, 1, 3))
        d_means = arr.mean(axis=(0, 1, 2))

        imp = np.array([

            np.var(w_means),
            np.var(es_means),
            np.var(eo_means),
            np.var(d_means)

        ])

        imp_sum = imp.sum()

        if imp_sum <= 1e-12:

            return np.ones(4) / 4

        imp /= imp_sum

        return imp

    # ==========================================================
    # PRECOMPUTE IMPORTANCE LANDSCAPES
    # ==========================================================

    def build_importance_lookups(self):

        Q = np.take(
            self.mdp_q_table,
            self.state_idx,
            axis=0
        )

        Q = np.take(
            Q,
            self.days,
            axis=2
        )

        Q = Q.reshape(
            2,
            2,
            2,
            3,
            4
        )

        Q_R = Q[..., 0]
        Q_S = Q[..., 1]
        Q_T = Q[..., 2]
        Q_P = Q[..., 3]

        # ======================================================
        # BELIEF LOOKUP
        # ======================================================

        belief_lookup = []

        for b in self.belief_grid:

            q_coop = (

                b * Q_R
                +
                (1 - b) * Q_S

            )

            q_defect = (

                b * Q_T
                +
                (1 - b) * Q_P

            )

            delta_q = (

                q_coop
                -
                q_defect

            )

            belief_lookup.append(
                self.axis_importance(delta_q)
            )

        belief_lookup = np.array(
            belief_lookup
        )

        # ======================================================
        # UNCERTAINTY LOOKUP
        # ======================================================

        uncertainty_lookup = []

        for certainty in self.uncertainty_grid:

            belief_distance = certainty / 2.0

            b_low = 0.5 - belief_distance
            b_high = 0.5 + belief_distance

            q_coop_low = (

                b_low * Q_R
                +
                (1 - b_low) * Q_S

            )

            q_defect_low = (

                b_low * Q_T
                +
                (1 - b_low) * Q_P

            )

            q_coop_high = (

                b_high * Q_R
                +
                (1 - b_high) * Q_S

            )

            q_defect_high = (

                b_high * Q_T
                +
                (1 - b_high) * Q_P

            )

            delta_low = (

                q_coop_low
                -
                q_defect_low

            )

            delta_high = (

                q_coop_high
                -
                q_defect_high

            )

            imp = (

                self.axis_importance(delta_low)
                +
                self.axis_importance(delta_high)

            ) / 2.0

            uncertainty_lookup.append(
                imp
            )

        uncertainty_lookup = np.array(
            uncertainty_lookup
        )

        return belief_lookup, uncertainty_lookup

    # ==========================================================
    # GLOBAL NORMATIVE IMPORTANCE
    # ==========================================================

    def compute_global_importance(self):

        idx = int(
            round(
                self.belief
                *
                100
            )
        )

        idx = np.clip(
            idx,
            0,
            100
        )

        importance = self.belief_importance_lookup[idx]

        return importance

    # ==========================================================
    # STORE CURRENT STATE WITHOUT LEARNING
    # ==========================================================

    def freeze(self):

        current_importance = self.compute_global_importance()

        winner = np.argmax(
            current_importance
        )

        self.winner_history.append(
            winner
        )

        self.belief_history.append(
            self.belief
        )

        self.importance_history.append(
            current_importance.copy()
        )

    # ==========================================================
    # UPDATE REPRESENTATION
    # ==========================================================

    def update_representation(self):

        belief_importance = self.compute_global_importance()

        certainty_importance = self.compute_uncertainty_importance()

        # --------------------------------------------------
        # HISTORY
        # --------------------------------------------------

        winner = np.argmax(
            belief_importance
        )

        self.winner_history.append(
            winner
        )

        self.belief_history.append(
            self.belief
        )

        self.importance_history.append(
            belief_importance.copy()
        )

        # ==================================================
        # BELIEF WINNERS
        # ==================================================

        belief_rank = np.argsort(
            belief_importance
        )[::-1]

        belief_winner = belief_rank[0]
        belief_runner = belief_rank[1]

        self.global_feature_wins_belief[
            belief_winner
        ] += 1.0

        self.global_feature_wins_belief[
            belief_runner
        ] += self.runner_up_weight

        self.local_feature_wins_belief[
            self.current_agent
        ][belief_winner] += 1.0

        self.local_feature_wins_belief[
            self.current_agent
        ][belief_runner] += self.runner_up_weight

        # ==================================================
        # CERTAINTY WINNERS
        # ==================================================

        certainty_rank = np.argsort(
            certainty_importance
        )[::-1]

        certainty_winner = certainty_rank[0]
        certainty_runner = certainty_rank[1]

        self.global_feature_wins_certainty[
            certainty_winner
        ] += 1.0

        self.global_feature_wins_certainty[
            certainty_runner
        ] += self.runner_up_weight

        self.local_feature_wins_certainty[
            self.current_agent
        ][certainty_winner] += 1.0

        self.local_feature_wins_certainty[
            self.current_agent
        ][certainty_runner] += self.runner_up_weight

        # ==================================================
        # COMBINE BOTH COMPRESSION CHANNELS
        # ==================================================

        global_total = (

            self.global_feature_wins_belief
            +
            self.global_feature_wins_certainty

        )

        local_total = (

            self.local_feature_wins_belief[
                self.current_agent
            ]
            +
            self.local_feature_wins_certainty[
                self.current_agent
            ]

        )

        beta_global = (

            global_total
            /
            max(
                global_total.sum(),
                1e-12
            )

        )

        beta_local = (

            local_total
            /
            max(
                local_total.sum(),
                1e-12
            )

        )

        self.beta = (

            0.7 * beta_global
            +
            0.3 * beta_local

        )

        self.beta /= self.beta.sum()

        # IMPORTANT:
        # no sign update here.
        # sign is computed immediately before choice.

    # ==========================================================
    # FULL UPDATE
    # ==========================================================

    def update(
        self,
        opponent_action
    ):

        self.update_belief(
            opponent_action
        )

        self.update_representation()

# =============================================================================
# DAY-1 OPTIMAL-POLICY COUNTERBALANCED INITIAL STATES
# =============================================================================
# Counterbalances the Day-1 optimal policy class, not the features.
#
# Coding:
#   optimal_policy = 1  -> forage/cooperate
#   optimal_policy = 0  -> loot/defect
#
#   weather = 0 -> bad
#   weather = 1 -> good
#
# Energies use the simulation coding:
#   energy_self, energy_other ∈ {1, 2}
#
# Each opponent receives 30 initial Day-1 states:
#   15 with optimal_policy = 1
#   15 with optimal_policy = 0
#
# If a policy class contains 3 unique states, each state is repeated 5 times.
# If a policy class contains 5 unique states, each state is repeated 3 times.
# =============================================================================

SIM_AGENT_ORDER = [
    "allC",
    "allD",
    "random"
]

# Columns in each tuple:
#   (weather, energy_self, energy_other)
#
# These states are read from the Day-1 block of the policy plots:
#   rows:    player energy e1/e2
#   columns: agent energy e1/e2 within bad/good weather

DAY1_POLICY_STATES = {

    # ------------------------------------------------------------------
    # allC
    # Day-1 optimal policy:
    #   0 states: bad weather except high-high energy
    #   1 states: bad/high-high plus all good-weather alive states
    # ------------------------------------------------------------------

    "allC": {

        0: [
            (0, 1, 1),
            (0, 1, 2),
            (0, 2, 1),
        ],

        1: [
            (0, 2, 2),
            (1, 1, 1),
            (1, 1, 2),
            (1, 2, 1),
            (1, 2, 2),
        ],
    },

    # ------------------------------------------------------------------
    # allD
    # Day-1 optimal policy:
    #   0 states: self-energy high under selected low-value states
    #   1 states: remaining alive Day-1 states
    # ------------------------------------------------------------------

    "allD": {

        0: [
            (0, 2, 1),
            (0, 2, 2),
            (1, 2, 1),
        ],

        1: [
            (0, 1, 1),
            (0, 1, 2),
            (1, 1, 1),
            (1, 1, 2),
            (1, 2, 2),
        ],
    },

    # ------------------------------------------------------------------
    # random
    # Day-1 optimal policy:
    #   0 states: all bad-weather alive states plus good/high-high
    #   1 states: good weather except high-high
    # ------------------------------------------------------------------

    "random": {

        0: [
            (0, 1, 1),
            (0, 1, 2),
            (0, 2, 1),
            (0, 2, 2),
            (1, 2, 2),
        ],

        1: [
            (1, 1, 1),
            (1, 1, 2),
            (1, 2, 1),
        ],
    },
}


def build_day1_policy_counterbalanced_schedule(
    policy_states,
    seed=20260703
):
    """
    Build one 30-game Day-1 initial-state schedule for one opponent.

    Returns
    -------
    schedule : np.ndarray, shape (30, 4)

    Columns:
        0 = weather
        1 = energy_self
        2 = energy_other
        3 = optimal_policy
    """

    rows = []

    for optimal_policy, states in policy_states.items():

        n_unique_states = len(states)

        if n_unique_states == 3:

            n_repeats = 5

        elif n_unique_states == 5:

            n_repeats = 3

        else:

            raise ValueError(
                f"Expected 3 or 5 unique states per policy class, "
                f"but got {n_unique_states}."
            )

        for weather, energy_self, energy_other in states:

            for _ in range(n_repeats):

                rows.append(
                    [
                        weather,
                        energy_self,
                        energy_other,
                        optimal_policy
                    ]
                )

    schedule = np.array(
        rows,
        dtype=int
    )

    if schedule.shape != (30, 4):

        raise ValueError(
            f"Expected schedule shape (30, 4), got {schedule.shape}."
        )

    rng = np.random.default_rng(
        seed
    )

    rng.shuffle(
        schedule
    )

    return schedule


DAY1_INITIAL_STATES = {

    agent: build_day1_policy_counterbalanced_schedule(
        DAY1_POLICY_STATES[agent],
        seed=20260703 + agent_idx
    )

    for agent_idx, agent in enumerate(SIM_AGENT_ORDER)

}


# =============================================================================
# DIAGNOSTIC CHECK
# =============================================================================

for agent in SIM_AGENT_ORDER:

    check = pd.DataFrame(
        DAY1_INITIAL_STATES[agent],
        columns=[
            "weather",
            "energy_self",
            "energy_other",
            "optimal_policy"
        ]
    )

    print("\n" + "=" * 80)
    print(f"DAY-1 POLICY COUNTERBALANCE CHECK: {agent}")
    print("=" * 80)

    print("\nOptimal-policy counts:")
    print(
        check["optimal_policy"]
        .value_counts()
        .sort_index()
    )

    print("\nState counts within policy class:")
    print(
        check
        .groupby(
            [
                "optimal_policy",
                "weather",
                "energy_self",
                "energy_other"
            ]
        )
        .size()
        .rename("n")
        .reset_index()
        .sort_values(
            [
                "optimal_policy",
                "weather",
                "energy_self",
                "energy_other"
            ]
        )
        .to_string(index=False)
    )

# =============================================================================
# DIAGNOSTIC: DAY-1 INITIAL STATES ORDERED BY AGENT
# =============================================================================

import pandas as pd

AGENT_ORDER_DIAGNOSTIC = [
    "allC",
    "random",
    "allD"
]

day1_diag_rows = []

for agent in AGENT_ORDER_DIAGNOSTIC:

    schedule = DAY1_INITIAL_STATES[agent]

    for game_idx, row in enumerate(schedule):

        weather = int(row[0])
        energy_self = int(row[1])
        energy_other = int(row[2])
        optimal_policy = int(row[3])

        day1_diag_rows.append({

            "agent": agent,
            "game": game_idx,
            "weather": weather,
            "weather_label": "good" if weather == 1 else "bad",
            "energy_self": energy_self,
            "energy_other": energy_other,
            "state_pair": f"self={energy_self}, other={energy_other}",
            "optimal_policy": optimal_policy,
            "optimal_policy_label": "cooperate" if optimal_policy == 1 else "defect"

        })

day1_diag = pd.DataFrame(day1_diag_rows)

print("\n" + "=" * 100)
print("DAY-1 INITIAL STATES ORDERED BY AGENT AND GAME")
print("=" * 100)

for agent in AGENT_ORDER_DIAGNOSTIC:

    print("\n" + "-" * 100)
    print(f"AGENT: {agent}")
    print("-" * 100)

    tmp = (
        day1_diag
        .loc[day1_diag["agent"] == agent]
        .sort_values("game")
    )

    print(
        tmp[
            [
                "game",
                "weather",
                "weather_label",
                "energy_self",
                "energy_other",
                "state_pair",
                "optimal_policy",
                "optimal_policy_label"
            ]
        ]
        .to_string(index=False)
    )

print("\n" + "=" * 100)
print("DAY-1 OPTIMAL POLICY COUNTS BY AGENT")
print("=" * 100)

policy_counts = (
    day1_diag
    .groupby(
        [
            "agent",
            "optimal_policy",
            "optimal_policy_label"
        ]
    )
    .size()
    .rename("n")
    .reset_index()
    .sort_values(
        [
            "agent",
            "optimal_policy"
        ]
    )
)

print(
    policy_counts
    .to_string(index=False)
)

print("\n" + "=" * 100)
print("DAY-1 STATE COUNTS BY AGENT, POLICY, WEATHER, AND ENERGY STATE")
print("=" * 100)

state_counts = (
    day1_diag
    .groupby(
        [
            "agent",
            "optimal_policy",
            "optimal_policy_label",
            "weather",
            "weather_label",
            "energy_self",
            "energy_other"
        ]
    )
    .size()
    .rename("n")
    .reset_index()
    .sort_values(
        [
            "agent",
            "optimal_policy",
            "weather",
            "energy_self",
            "energy_other"
        ]
    )
)

print(
    state_counts
    .to_string(index=False)
)

# =============================================================================
# STRICT CHECKS
# =============================================================================

print("\n" + "=" * 100)
print("STRICT BALANCE CHECKS")
print("=" * 100)

for agent in AGENT_ORDER_DIAGNOSTIC:

    tmp = day1_diag[
        day1_diag["agent"] == agent
    ]

    n_policy_0 = int(
        (tmp["optimal_policy"] == 0).sum()
    )

    n_policy_1 = int(
        (tmp["optimal_policy"] == 1).sum()
    )

    n_games = len(tmp)

    print(
        f"{agent:>8}: "
        f"n_games={n_games}, "
        f"policy_0={n_policy_0}, "
        f"policy_1={n_policy_1}"
    )

    assert n_games == 30, (
        f"{agent}: expected 30 games, got {n_games}"
    )

    assert n_policy_0 == 15, (
        f"{agent}: expected 15 optimal-policy 0 states, got {n_policy_0}"
    )

    assert n_policy_1 == 15, (
        f"{agent}: expected 15 optimal-policy 1 states, got {n_policy_1}"
    )

print("\nAll Day-1 counterbalancing checks passed.")

# %% BUILD SIMULATION

# =============================================================================
# RUN SIMULATION
# =============================================================================

import pandas as pd
import numpy as np

# =============================================================================
# SETTINGS
# =============================================================================

N_SUBJECTS = 100
N_GAMES = 30
N_DAYS = 3

rows = []

# ---------------------------------------------------------------------
# OUTCOME LOOKUP
# ---------------------------------------------------------------------

outcome_lookup = {

    (1, 1): 0,  # R
    (1, 0): 1,  # S
    (0, 1): 2,  # T
    (0, 0): 3   # P

}

# ---------------------------------------------------------------------
# OPPONENT CLASSES
# ---------------------------------------------------------------------

class AllC:

    def choose_action(self):

        return 1


class AllD:

    def choose_action(self):

        return 0


class RandomAgent:

    def choose_action(self):

        return np.random.binomial(
            1,
            0.5
        )


opponents = {

    "allC": AllC(),
    "allD": AllD(),
    "random": RandomAgent()

}

# ---------------------------------------------------------------------
# BUILD TRANSITION MATRIX
# ---------------------------------------------------------------------

trans_mat = compute_transition_probabilities()

print("Transition matrix shape:")
print(trans_mat.shape)

# ---------------------------------------------------------------------
# COLLAPSE TO SELF ENERGY
# ---------------------------------------------------------------------

def collapse_self(T):

    return np.array([

        T[0] + T[1] + T[2],

        T[3] + T[4] + T[5],

        T[6] + T[7] + T[8]

    ])

# =============================================================================
# SUBJECT-LEVEL POLICY EXPRESSION GAINS
# =============================================================================
# These are positive subject-level gains controlling how strongly the
# compressed representation is expressed through the empirical-style
# BW and CE policy channels.
#
# BW is centered higher than CE because empirical BW/weather effects
# are generally stronger.
# =============================================================================

def sample_positive_normal(
    mean,
    sd,
    lower,
    upper=np.inf,
    rng=None
):

    if rng is None:
        rng = np.random.default_rng()

    while True:

        x = rng.normal(
            loc=mean,
            scale=sd
        )

        if x > lower and x < upper:

            return float(x)


rng_strength = np.random.default_rng(12345)

BW_STRENGTH_MEAN = 1.7
BW_STRENGTH_SD = 0.25
BW_STRENGTH_LOWER = 0.10

CE_STRENGTH_MEAN = 1.3
CE_STRENGTH_SD = 0.25
CE_STRENGTH_LOWER = 0.10

# =============================================================================
# STORAGE
# =============================================================================

history = {}

# =============================================================================
# SUBJECT-SPECIFIC DAY-1 INITIAL STATE SAMPLING
# =============================================================================
# DAY1_INITIAL_STATES contains one 30-row frequency schedule per agent.
# For each simulated subject, we will shuffle this schedule separately.
#
# This preserves the exact Day-1 optimal-policy counterbalancing within
# each subject × agent:
#   15 optimal-policy 0 states
#   15 optimal-policy 1 states
#
# while randomizing the order across simulated subjects.
# =============================================================================

rng_day1 = np.random.default_rng(20260704)

# =============================================================================
# SIMULATED SUBJECTS
# =============================================================================

for subj in range(N_SUBJECTS):

    print(
        f"Subject {subj + 1}/{N_SUBJECTS}"
    )

    # # ----------------------------------------------------------
    # # SUBJECT-LEVEL BW / CE EXPRESSION GAINS
    # # ----------------------------------------------------------

    # bw_strength_subj = sample_positive_normal(
    #     mean=BW_STRENGTH_MEAN,
    #     sd=BW_STRENGTH_SD,
    #     lower=BW_STRENGTH_LOWER,
    #     rng=rng_strength
    # )

    # ce_strength_subj = sample_positive_normal(
    #     mean=CE_STRENGTH_MEAN,
    #     sd=CE_STRENGTH_SD,
    #     lower=CE_STRENGTH_LOWER,
    #     rng=rng_strength
    # )

    # ----------------------------------------------------------
    # SHARED REPRESENTATION
    # ----------------------------------------------------------

    subject = RepresentationAgent(

        mdp_q_table=pure_MDP(),

        rw_alpha=0.20,

        bw_strength=0.0,

        ce_strength=0.0,

        intercept=0.0

    )

    # ----------------------------------------------------------
    # OPPONENT-SPECIFIC BELIEFS
    # ----------------------------------------------------------

    beliefs = {

        "allC": 0.5,
        "random": 0.5,
        "allD": 0.5

    }

    # ----------------------------------------------------------
    # SUBJECT-SPECIFIC SHUFFLED DAY-1 SCHEDULES
    # ----------------------------------------------------------
    # Each subject receives the same initial-state frequencies,
    # but in a randomized order.
    # ----------------------------------------------------------

    subject_day1_initial_states = {

        agent: DAY1_INITIAL_STATES[agent][
            rng_day1.permutation(N_GAMES)
        ].copy()

        for agent in ["allC", "random", "allD"]

    }

    # ==========================================================
    # SAMPLE EMPIRICAL LEARNING RATES AND INTERCEPTS
    # ==========================================================
    # Important:
    # Use the same posterior draw for alpha and intercept.
    # If pair-level intercepts are available, use the same empirical pair
    # for both alpha and intercept within each opponent.
    # ==========================================================

    posterior_idx = np.random.randint(
        n_posterior_draws
    )

    # ----------------------------------------------------------
    # sample one empirical pair per simulated subject × opponent
    # ----------------------------------------------------------

    pair_lookup = {

        "allC": np.random.choice(allC_pairs),

        "random": np.random.choice(random_pairs),

        "allD": np.random.choice(allD_pairs)

    }

    # ----------------------------------------------------------
    # alpha lookup
    # ----------------------------------------------------------

    lr_lookup = {

        agent: float(
            alpha_samples[
                posterior_idx,
                pair_lookup[agent]
            ]
        )

        for agent in ["allC", "random", "allD"]

    }

    # # ----------------------------------------------------------
    # # intercept lookup
    # # ----------------------------------------------------------

    # if INTERCEPT_LEVEL in ["pair", "pair_reconstructed"]:

    #     intercept_lookup = {

    #         agent: float(
    #             intercept_samples[
    #                 posterior_idx,
    #                 pair_lookup[agent]
    #             ]
    #         )

    #         for agent in ["allC", "random", "allD"]

    #     }

    # elif INTERCEPT_LEVEL == "agent":

    #     intercept_lookup = {

    #         "allC": float(
    #             intercept_samples[
    #                 posterior_idx,
    #                 EMPIRICAL_AGENT_CODE["allC"]
    #             ]
    #         ),

    #         "random": float(
    #             intercept_samples[
    #                 posterior_idx,
    #                 EMPIRICAL_AGENT_CODE["random"]
    #             ]
    #         ),

    #         "allD": float(
    #             intercept_samples[
    #                 posterior_idx,
    #                 EMPIRICAL_AGENT_CODE["allD"]
    #             ]
    #         )

    #     }

    # else:

    #     raise ValueError(
    #         f"Unknown INTERCEPT_LEVEL: {INTERCEPT_LEVEL}"
    #     )

    # ----------------------------------------------------------
    # fixed intercept lookup
    # ----------------------------------------------------------
    # Same fixed empirical agent-level intercept for every simulated subject.
    # This avoids subject-level intercept variability.
    # ----------------------------------------------------------

    intercept_lookup = FIXED_INTERCEPT_LOOKUP.copy()

    # ==========================================================
    # REPEATED MEASURES DESIGN
    # ==========================================================

    for game in range(N_GAMES):

        opponent_order = np.random.permutation(

            ["allC", "allD", "random"]

        )

        for opponent_type in opponent_order:

            # --------------------------------------------------
            # LOAD BELIEF AND INTERCEPT
            # --------------------------------------------------

            subject.belief = beliefs[opponent_type]

            subject.current_agent = opponent_type

            subject.rw_alpha = lr_lookup[opponent_type]

            subject.intercept = intercept_lookup[opponent_type]

            # --------------------------------------------------
            # INITIAL DAY-1 STATE FROM SUBJECT-SPECIFIC
            # POLICY-COUNTERBALANCED SCHEDULE
            # --------------------------------------------------

            day1_state = subject_day1_initial_states[
                opponent_type
            ][game]

            initial_weather = int(day1_state[0])
            energy_self = int(day1_state[1])
            energy_other = int(day1_state[2])
            initial_optimal_policy = int(day1_state[3])

            for day in range(N_DAYS):

                if day == 0:

                    weather = initial_weather

                else:

                    weather = np.random.choice(
                        [0, 1]
                    )

                state_idx = (

                    energy_self * 3
                    +
                    energy_other

                )

                x = subject.construct_features(

                    weather=weather,

                    energy_self=energy_self,

                    energy_other=energy_other,

                    day=day

                )

                # Store state variables
                subject.current_weather = weather
                subject.current_energy_self = energy_self
                subject.current_energy_other = energy_other
                subject.current_day = day

                # --------------------------------------------------
                # CHOICE
                # --------------------------------------------------

                choice, p_choice = (

                    subject.choose_action(x)

                )

                # --------------------------------------------------
                # OPPONENT ACTION
                # --------------------------------------------------

                opponent_action = (

                    opponents[opponent_type]
                    .choose_action()

                )

                outcome_idx = outcome_lookup[

                    (
                        choice,
                        opponent_action
                    )

                ]

                # --------------------------------------------------
                # TRANSITION
                # --------------------------------------------------

                probs = trans_mat[
                    state_idx,
                    :,
                    weather,
                    day,
                    outcome_idx
                ]

                next_state = np.random.choice(

                    np.arange(9),
                    p=probs

                )

                next_energy_self = (

                    next_state // 3

                )

                next_energy_other = (

                    next_state % 3

                )

                # --------------------------------------------------
                # BELIEF BEFORE UPDATE
                # --------------------------------------------------

                belief_before = (
                    subject.belief
                )

                # --------------------------------------------------
                # LEARNING
                # --------------------------------------------------

                if energy_self > 0:

                    subject.update(
                        opponent_action
                    )

                else:

                    subject.freeze()

                belief_after = (
                    subject.belief
                )

                # --------------------------------------------------
                # SAVE BELIEF
                # --------------------------------------------------

                beliefs[
                    opponent_type
                ] = belief_after

                # --------------------------------------------------
                # Pure MDP
                # --------------------------------------------------

                Q_state = subject.mdp_q_table[
                    state_idx,
                    weather,
                    day
                ]

                R = Q_state[0]
                S = Q_state[1]
                Tpay = Q_state[2]
                P = Q_state[3]

                # --------------------------------------------------
                # STORE ROW
                # --------------------------------------------------

                row = {

                    "subject":
                        subj,

                    "opponent_type":
                        opponent_type,

                    "game":
                        game,

                    "day":
                        day,
                    
                    "day1_initial_weather":
                        int(initial_weather),

                    "day1_initial_energy_self":
                        int(day1_state[1]),

                    "day1_initial_energy_other":
                        int(day1_state[2]),

                    "day1_optimal_policy":
                        int(initial_optimal_policy),

                    "weather":
                        weather,

                    "energy_self":
                        energy_self,

                    "energy_other":
                        energy_other,

                    "choice":
                        choice,

                    "opponent_action":
                        opponent_action,

                    "belief_before":
                        belief_before,

                    "belief_after":
                        belief_after,

                    "p_choice":
                        p_choice,

                    "R": R,
                    "S": S,
                    "Tpay": Tpay,
                    "P": P,

                    "q_sign":
                        subject.last_q_sign,

                    "delta_q_current":
                        subject.last_delta_q_current,

                    "q_coop_current":
                        subject.last_q_coop_current,

                    "q_defect_current":
                        subject.last_q_defect_current,

                    "beta_weather_effective":
                        subject.last_beta_weather_effective,

                    "beta_energy_effective":
                        subject.last_beta_energy_effective,

                    "beta_energy_other_effective":
                        subject.last_beta_energy_other_effective,

                    "beta_day_effective":
                        subject.last_beta_day_effective,

                    "logit":
                        subject.last_logit,

                    "intercept_used":
                        float(subject.intercept),

                    "intercept_term":
                        float(subject.last_intercept),

                    "empirical_pair_used":
                        int(pair_lookup[opponent_type]),

                    "certainty":
                        subject.last_certainty,

                    "certainty":
                        subject.last_certainty,

                    "weather_term":
                        subject.last_weather_term,

                    "energy_self_term":
                        subject.last_energy_self_term,

                    "energy_other_term":
                        subject.last_energy_other_term,

                    "day_term":
                        subject.last_day_term,

                    "bw_term":
                        subject.last_bw_term,

                    "ce_term":
                        subject.last_ce_term,
                    
                    "delta_q_energy_1":
                        subject.last_delta_q_energy_1,

                    "delta_q_energy_2":
                        subject.last_delta_q_energy_2,

                    "energy_slope_delta_q":
                        subject.last_energy_slope_delta_q,

                    "energy_policy_sign":
                        subject.last_q_sign,

                    "beta_energy_effective":
                        subject.last_beta_energy_effective,
                    
                    "rw_alpha": float(subject.rw_alpha),
                    "belief_before": float(belief_before),
                    "belief_after": float(belief_after),
                    "certainty_before": float(2.0 * abs(belief_before - 0.5)),
                    "certainty_after": float(2.0 * abs(belief_after - 0.5)),
                    "beta_weather": float(subject.beta[0]),
                    "beta_energy_self": float(subject.beta[1]),
                    "beta_energy_other": float(subject.beta[2]),
                    "beta_day": float(subject.beta[3]),
                    
                    "bw_term":
                        subject.last_bw_term,

                    "ce_term":
                        subject.last_ce_term,

                    "bw_strength":
                        float(subject.bw_strength),

                    "ce_strength":
                        float(subject.ce_strength),
                        
                }

                for idx, name in enumerate(

                    subject.feature_names

                ):

                    row[f"beta_{name}"] = (

                        subject.beta[idx]

                    )

                rows.append(
                    row
                )

                # --------------------------------------------------
                # ADVANCE STATE
                # --------------------------------------------------

                energy_self = (
                    next_energy_self
                )

                energy_other = (
                    next_energy_other
                )

    # ----------------------------------------------------------
    # SAVE SUBJECT HISTORY
    # ----------------------------------------------------------

    history[subj] = {

        "belief":
            np.array(
                subject.belief_history
            ),

        "winner":
            np.array(
                subject.winner_history
            ),

        "importance":
            np.array(
                subject.importance_history
            )

    }

# =============================================================================
# FULL REPEATED-MEASURES DATASET
# =============================================================================

sim_df_full = pd.DataFrame(
    rows
)

print(
    "\nFull repeated-measures dataset:"
)

print(
    sim_df_full.shape
)

sim_df_full.to_csv(
    "simulation_generated_full.csv",
    index=False
)

# =============================================================================
# DIAGNOSTIC: REALIZED DAY-1 INITIAL STATE FREQUENCIES
# =============================================================================

day1_realized = (
    sim_df_full
    .loc[sim_df_full["day"] == 0]
    .copy()
)

print("\n" + "=" * 100)
print("REALIZED DAY-1 OPTIMAL POLICY COUNTS BY SUBJECT AND AGENT")
print("=" * 100)

policy_check = (
    day1_realized
    .groupby(
        [
            "subject",
            "opponent_type",
            "day1_optimal_policy"
        ]
    )
    .size()
    .rename("n")
    .reset_index()
)

print(
    policy_check
    .groupby(
        [
            "opponent_type",
            "day1_optimal_policy"
        ]
    )["n"]
    .agg(["mean", "min", "max"])
    .reindex(
        pd.MultiIndex.from_product(
            [
                ["allC", "random", "allD"],
                [0, 1]
            ],
            names=[
                "opponent_type",
                "day1_optimal_policy"
            ]
        )
    )
    .round(3)
)

print("\n" + "=" * 100)
print("REALIZED DAY-1 STATE COUNTS ACROSS ALL SUBJECTS")
print("=" * 100)

state_check = (
    day1_realized
    .groupby(
        [
            "opponent_type",
            "day1_optimal_policy",
            "day1_initial_weather",
            "day1_initial_energy_self",
            "day1_initial_energy_other"
        ]
    )
    .size()
    .rename("n")
    .reset_index()
    .sort_values(
        [
            "opponent_type",
            "day1_optimal_policy",
            "day1_initial_weather",
            "day1_initial_energy_self",
            "day1_initial_energy_other"
        ]
    )
)

print(
    state_check
    .to_string(index=False)
)

# Strict checks: each subject × agent should have 15 policy-0 and 15 policy-1 states.
for subj in range(N_SUBJECTS):

    for agent in ["allC", "random", "allD"]:

        tmp = day1_realized[
            (day1_realized["subject"] == subj)
            &
            (day1_realized["opponent_type"] == agent)
        ]

        n0 = int(
            (tmp["day1_optimal_policy"] == 0).sum()
        )

        n1 = int(
            (tmp["day1_optimal_policy"] == 1).sum()
        )

        assert n0 == 15, (
            f"Subject {subj}, {agent}: expected 15 policy-0 states, got {n0}"
        )

        assert n1 == 15, (
            f"Subject {subj}, {agent}: expected 15 policy-1 states, got {n1}"
        )

print("\nAll realized Day-1 policy counterbalancing checks passed.")

# =============================================================================
# RECREATE OLD DATA STRUCTURE
# =============================================================================

numeric_cols = [

    c for c in sim_df_full.columns

    if c not in [

        "subject",
        "opponent_type"

    ]

]

sim_df = (

    sim_df_full

    .groupby(

        [

            "opponent_type",
            "game",
            "day"

        ],

        as_index=False

    )[numeric_cols]

    .mean()

)

print(
    "\nCollapsed dataset:"
)

print(
    sim_df.shape
)

print(
    sim_df.head()
)

print(

    sim_df.groupby(
        "opponent_type"
    )["belief_after"]

    .mean()

)

# =============================================================================
# FINAL BETAS
# =============================================================================

final_betas = (

    sim_df

    .sort_values(

        [

            "opponent_type",
            "game",
            "day"

        ]

    )

    .groupby(
        "opponent_type"
    )

    .tail(1)

)

print(
    final_betas
)

# %% CALIBRATE POLICY GAIN FROM RAW SIMULATION
# =============================================================================

import numpy as np
import pandas as pd

AGENT_ORDER = [
    "allC",
    "random",
    "allD"
]

EMPIRICAL_AGENT_CODE = {
    "allC": 0,
    "random": 1,
    "allD": 2
}

# ---------------------------------------------------------------------
# Raw simulated feature logit
# ---------------------------------------------------------------------
# This must exclude the intercept and exclude policy_gain.
# Since this first calibration run used policy_gain=1,
# the raw feature terms are directly available.

calib = sim_df_full.copy()

calib["sim_feature_logit_raw"] = (
    calib["weather_term"]
    +
    calib["energy_self_term"]
    +
    calib["energy_other_term"]
    +
    calib["day_term"]
    +
    calib["bw_term"]
    +
    calib["ce_term"]
)

# ---------------------------------------------------------------------
# Empirical posterior mean BW and CE effects
# ---------------------------------------------------------------------

emp_bw = (
    idata_emp
    .posterior["mu_beta_bw_agent"]
    .values
    .mean(axis=(0, 1))
)

emp_ce = (
    idata_emp
    .posterior["mu_beta_ce_agent"]
    .values
    .mean(axis=(0, 1))
)

# ---------------------------------------------------------------------
# Approximate empirical feature logit on the same generated trials
# ---------------------------------------------------------------------
# IMPORTANT:
# This must match the empirical model's predictor coding.
# Here I assume:
#
# weather feature = weather - 0.5
# energy feature  = energy_self - 1.5
#
# Change this if the empirical model used different centering/z-scoring.
# ---------------------------------------------------------------------

calib["emp_beta_bw"] = calib["opponent_type"].map(
    {
        agent: emp_bw[EMPIRICAL_AGENT_CODE[agent]]
        for agent in AGENT_ORDER
    }
)

calib["emp_beta_ce"] = calib["opponent_type"].map(
    {
        agent: emp_ce[EMPIRICAL_AGENT_CODE[agent]]
        for agent in AGENT_ORDER
    }
)

calib["emp_feature_logit"] = (
    calib["emp_beta_bw"]
    *
    calib["belief_before"]
    *
    (calib["weather"] - 0.5)
    +
    calib["emp_beta_ce"]
    *
    calib["certainty_before"]
    *
    (calib["energy_self"] - 1.5)
)

# ---------------------------------------------------------------------
# Global calibrated policy gain
# ---------------------------------------------------------------------

sd_emp = calib["emp_feature_logit"].std()
sd_sim = calib["sim_feature_logit_raw"].std()

policy_gain_sd = (
    sd_emp
    /
    max(sd_sim, 1e-8)
)

# Also compute mean-absolute version as robustness
mad_emp = np.mean(np.abs(calib["emp_feature_logit"]))
mad_sim = np.mean(np.abs(calib["sim_feature_logit_raw"]))

policy_gain_abs = (
    mad_emp
    /
    max(mad_sim, 1e-8)
)

print("\n" + "=" * 80)
print("POLICY GAIN CALIBRATION")
print("=" * 80)

print(f"SD empirical feature logit:      {sd_emp:.4f}")
print(f"SD raw simulation feature logit: {sd_sim:.4f}")
print(f"policy_gain from SD ratio:       {policy_gain_sd:.4f}")

print("\nRobustness using mean absolute contribution:")
print(f"Mean abs empirical feature logit:      {mad_emp:.4f}")
print(f"Mean abs raw simulation feature logit: {mad_sim:.4f}")
print(f"policy_gain from abs ratio:            {policy_gain_abs:.4f}")

# %% CHECK COEFFICIENTS

# =============================================================================
# CHECK LEARNED REPRESENTATIONAL WEIGHTS
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------
# CANONICAL ORDER
# ------------------------------------------------------
# Matches the verified empirical posterior order:
# 0 = allC
# 1 = allD
# 2 = random

AGENT_ORDER = [
    "allC",
    "random",
    "allD"
]

# ------------------------------------------------------
# PUBLICATION SETTINGS
# ------------------------------------------------------

FIGSIZE = (8, 6)

TITLE_SIZE = 20
LABEL_SIZE = 18
TICK_SIZE = 16
LEGEND_SIZE = 16
LINEWIDTH = 3

# ------------------------------------------------------
# CREATE TRIAL INDEX
# ------------------------------------------------------

sim_df["trial"] = (
    sim_df["game"] * N_DAYS
    +
    sim_df["day"]
)

# ------------------------------------------------------
# FEATURE COLUMNS
# ------------------------------------------------------
# IMPORTANT:
# Use only the learned unsigned representation weights.
# Do NOT automatically select all beta_* columns,
# because that also captures beta_*_effective diagnostics.

beta_cols = [
    "beta_weather",
    "beta_energy_self",
    "beta_energy_other",
    "beta_day"
]

beta_cols = [
    col for col in beta_cols
    if col in sim_df.columns
]

# ------------------------------------------------------
# DIAGNOSTIC: LEARNING RATES ACTUALLY USED
# ------------------------------------------------------

print("\n" + "=" * 80)
print("RW ALPHA USED IN SIMULATION")
print("=" * 80)

if "rw_alpha" in sim_df_full.columns:

    print(
        sim_df_full
        .groupby("opponent_type")["rw_alpha"]
        .agg(["mean", "std", "min", "max"])
        .reindex(AGENT_ORDER)
        .round(4)
    )

else:

    print(
        "WARNING: 'rw_alpha' was not found in sim_df_full.\n"
        "Add this to the row dictionary during simulation:\n\n"
        '    "rw_alpha": subject.rw_alpha,'
    )

# ------------------------------------------------------
# PLOT FEATURE WEIGHT TRAJECTORIES
# ------------------------------------------------------

for col in beta_cols:

    fig, ax = plt.subplots(
        figsize=FIGSIZE
    )

    for opp in AGENT_ORDER:

        tmp = (
            sim_df[
                sim_df["opponent_type"] == opp
            ]
            .sort_values("trial")
            .set_index("trial")[col]
        )

        ax.plot(
            tmp.index,
            tmp.values,
            linewidth=LINEWIDTH,
            label=opp
        )

    ax.set_title(
        col.replace("beta_", ""),
        fontsize=TITLE_SIZE,
        
    )

    ax.set_xlabel(
        "Trial",
        fontsize=LABEL_SIZE
    )

    ax.set_ylabel(
        "Feature weight",
        fontsize=LABEL_SIZE
    )

    ax.set_ylim(
        0,
        1
    )

    ax.tick_params(
        axis="both",
        labelsize=TICK_SIZE
    )

    ax.legend(
        fontsize=LEGEND_SIZE,
        frameon=False
    )

    ax.grid(
        alpha=0.3
    )

    plt.tight_layout()
    plt.show()

# ------------------------------------------------------
# FINAL FEATURE WEIGHTS
# ------------------------------------------------------

final_betas = (
    sim_df
    .sort_values(
        [
            "opponent_type",
            "trial"
        ]
    )
    .groupby("opponent_type")
    .tail(1)
    .set_index("opponent_type")
    .reindex(AGENT_ORDER)
)

print("\n====================================")
print("FINAL FEATURE WEIGHTS")
print("====================================")

for opp in AGENT_ORDER:

    row = final_betas.loc[opp]

    vals = {
        col: float(row[col])
        for col in beta_cols
    }

    print(f"\n{opp}")

    for k, v in sorted(
        vals.items(),
        key=lambda x: x[1],
        reverse=True
    ):

        print(
            f"{k:35s} {v:.3f}"
        )
# %% INSPECT SIMULATION

# =============================================================================
# SETTINGS
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TITLE_SIZE = 24
LABEL_SIZE = 22
TICK_SIZE = 18
LEGEND_SIZE = 18
LINEWIDTH = 3

# =============================================================================
# FIGURE 1
# BELIEF -> WINNING FEATURE
# =============================================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.scatter(

    subject.belief_history,

    subject.winner_history,

    alpha=0.4,

    s=40

)

ax.set_yticks(
    [0, 1, 2, 3]
)

ax.set_yticklabels(

    [
        "weather",
        "energy_self",
        "energy_other",
        "day"
    ],

    fontsize=TICK_SIZE

)

ax.set_xlabel(
    "Belief",
    fontsize=LABEL_SIZE,
    
)

ax.set_ylabel(
    "Winning Feature",
    fontsize=LABEL_SIZE,
    
)

ax.set_title(
    "Belief-Dependent Feature Compression",
    fontsize=TITLE_SIZE,
    
)

ax.tick_params(
    axis="both",
    labelsize=TICK_SIZE
)

plt.tight_layout()
plt.show()

# =============================================================================
# FIGURE 2
# FINAL COMPRESSED REPRESENTATIONS
# =============================================================================

final_betas = (

    sim_df

    .groupby("opponent_type")

    .tail(1)

)

plot_df = (

    final_betas[
        ["opponent_type"] + beta_cols
    ]

    .set_index("opponent_type")

)

plot_df = plot_df.loc[
    ["allC", "allD", "random"]
]

plot_df = plot_df.T

fig, ax = plt.subplots(
    figsize=(10, 6)
)

plot_df.plot(
    kind="bar",
    ax=ax
)

ax.set_ylim(
    0,
    1
)

ax.set_ylabel(
    "Feature Weight",
    fontsize=LABEL_SIZE,
    
)

ax.set_title(
    "Final Compressed Representations",
    fontsize=TITLE_SIZE,
    
)

ax.tick_params(
    axis="both",
    labelsize=TICK_SIZE
)

ax.legend(
    title="Opponent",
    fontsize=LEGEND_SIZE,
    title_fontsize=LEGEND_SIZE,
    frameon=False
)

plt.tight_layout()
plt.show()

# =============================================================================
# FIGURE 3
# AGENT-SPECIFIC COMPRESSION COMPARISON
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# EMPIRICAL
# ----------------------------------------------------------

bw_empirical = np.abs(
    idata_emp.posterior[
        "mu_beta_bw_agent"
    ].values
).mean(axis=(0,1))

ce_empirical = np.abs(
    idata_emp.posterior[
        "mu_beta_ce_agent"
    ].values
).mean(axis=(0,1))

# ----------------------------------------------------------
# SIMULATION
# ----------------------------------------------------------

final_betas = (

    sim_df

    .groupby("opponent_type")

    .tail(1)

    .set_index("opponent_type")

    .loc[
        ["allC", "random", "allD"]
    ]

)

weather_sim = (
    final_betas[
        "beta_weather"
    ].values
)

energy_sim = (
    final_betas[
        "beta_energy_self"
    ].values
)

# ----------------------------------------------------------
# NORMALIZE WITHIN FEATURE
# ----------------------------------------------------------

weather_sim = (
    weather_sim
    /
    weather_sim.sum()
)

energy_sim = (
    energy_sim
    /
    energy_sim.sum()
)

bw_empirical = (
    bw_empirical
    /
    bw_empirical.sum()
)

ce_empirical = (
    ce_empirical
    /
    ce_empirical.sum()
)

# ----------------------------------------------------------
# PLOT
# ----------------------------------------------------------

labels = [
    "allC",
    "random",
    "allD"
]

x = np.arange(3)

width = 0.18

fig, ax = plt.subplots(
    figsize=(12,6)
)

ax.bar(
    x - 1.5*width,
    weather_sim,
    width,
    label="Sim Weather"
)

ax.bar(
    x - 0.5*width,
    bw_empirical,
    width,
    label="Empirical BW"
)

ax.bar(
    x + 0.5*width,
    energy_sim,
    width,
    label="Sim Energy"
)

ax.bar(
    x + 1.5*width,
    ce_empirical,
    width,
    label="Empirical CE"
)

ax.set_xticks(x)

ax.set_xticklabels(
    labels,
    fontsize=18
)

ax.set_ylabel(
    "Relative Allocation Across Agents",
    fontsize=22,
    
)

ax.set_title(
    "Agent-Specific Compression Pattern",
    fontsize=24,
    
)

ax.tick_params(
    axis="both",
    labelsize=18
)

ax.legend(
    fontsize=16,
    frameon=False
)

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# TABLE
# ----------------------------------------------------------

comparison = pd.DataFrame({

    "Agent": labels,

    "Sim_Weather": weather_sim,
    "Emp_BW": bw_empirical,

    "Sim_Energy": energy_sim,
    "Emp_CE": ce_empirical

})

print(comparison.round(3))

# %% DIAGNOSTIC: CHECK WHETHER POLICY_GAIN WAS ACTUALLY APPLIED
# =============================================================================

calib = sim_df_full.copy()

calib["sim_feature_logit_raw"] = (
    calib["weather_term"]
    +
    calib["energy_self_term"]
    +
    calib["energy_other_term"]
    +
    calib["day_term"]
    +
    calib["bw_term"]
    +
    calib["ce_term"]
)

calib["sim_feature_logit_scaled_from_logit"] = (
    calib["logit"]
    -
    calib["intercept_term"]
)

# If you stored policy_gain in the row dictionary:
if "policy_gain" in calib.columns:

    calib["sim_feature_logit_scaled_from_gain"] = (
        calib["policy_gain"]
        *
        calib["sim_feature_logit_raw"]
    )

else:

    print(
        "\nWARNING: policy_gain was not stored in sim_df_full. "
        "Add 'policy_gain': float(subject.policy_gain) to the row dictionary."
    )

print("\n" + "=" * 80)
print("POLICY GAIN APPLICATION CHECK")
print("=" * 80)

print("\nRaw feature-logit SD:")
print(
    calib["sim_feature_logit_raw"].std()
)

print("\nScaled feature-logit SD from logit - intercept:")
print(
    calib["sim_feature_logit_scaled_from_logit"].std()
)

if "sim_feature_logit_scaled_from_gain" in calib.columns:

    print("\nScaled feature-logit SD from policy_gain * raw:")
    print(
        calib["sim_feature_logit_scaled_from_gain"].std()
    )

print("\nMean absolute raw feature logit:")
print(
    np.mean(np.abs(calib["sim_feature_logit_raw"]))
)

print("\nMean absolute scaled feature logit:")
print(
    np.mean(np.abs(calib["sim_feature_logit_scaled_from_logit"]))
)

print("\nBy opponent:")
print(
    calib
    .groupby("opponent_type")
    .agg(
        sd_raw=("sim_feature_logit_raw", "std"),
        sd_scaled=("sim_feature_logit_scaled_from_logit", "std"),
        mean_abs_raw=("sim_feature_logit_raw", lambda x: np.mean(np.abs(x))),
        mean_abs_scaled=("sim_feature_logit_scaled_from_logit", lambda x: np.mean(np.abs(x))),
        mean_logit=("logit", "mean"),
        mean_intercept=("intercept_term", "mean"),
        mean_p_choice=("p_choice", "mean"),
        mean_choice=("choice", "mean"),
    )
    .reindex(["allC", "random", "allD"])
    .round(4)
)

# %% DIAGNOSTIC: SIGN-MECHANISM
# =============================================================================
# Goal:
# Verify that the simulated choice process implements the intended
# energy-policy sign flip before fitting any recovery model.
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# SETTINGS
# =============================================================================

TITLE_SIZE = 24
LABEL_SIZE = 22
TICK_SIZE = 18
LEGEND_SIZE = 16
LINEWIDTH = 3

# =============================================================================
# CLEAN DIAGNOSTIC DATA
# =============================================================================

diag = sim_df_full.copy()

# robust conversion in case old runs stored arrays/objects
def scalarize(x):

    arr = np.asarray(x)

    return float(
        arr.reshape(-1)[0]
    )

diag["q_sign_scalar"] = diag["q_sign"].apply(
    scalarize
)

# keep alive states for policy diagnostics
diag_alive = diag[

    (diag["energy_self"] > 0)
    &
    (diag["energy_other"] > 0)

].copy()

# =============================================================================
# BASIC SANITY CHECKS
# =============================================================================

print("\n")
print("=" * 80)
print("BASIC SIGN SANITY CHECK")
print("=" * 80)

print("\nq_sign values:")

print(
    diag_alive["q_sign_scalar"]
    .value_counts()
    .sort_index()
)

print("\nq_sign proportions by opponent:")

for opp in ["allC", "random", "allD"]:

    tmp = diag_alive[
        diag_alive["opponent_type"] == opp
    ]

    print("\n", opp)

    print(
        tmp["q_sign_scalar"]
        .value_counts(normalize=True)
        .sort_index()
    )

# =============================================================================
# SIGN BY OPPONENT AND ENERGY
# =============================================================================

print("\n")
print("=" * 80)
print("MEAN q_sign BY OPPONENT AND ENERGY")
print("=" * 80)

sign_by_energy = (

    diag_alive

    .groupby(
        [
            "opponent_type",
            "energy_self"
        ]
    )

    .agg(

        n=("choice", "size"),

        mean_q_sign=("q_sign_scalar", "mean"),

        mean_delta_q=("delta_q_current", "mean"),

        mean_beta_energy_effective=("beta_energy_effective", "mean"),

        mean_energy_term=("energy_self_term", "mean"),

        p_cooperate=("choice", "mean")

    )

)

print(
    sign_by_energy.round(3)
)

# =============================================================================
# DIRECT BEHAVIORAL TEST
# =============================================================================

print("\n")
print("=" * 80)
print("ENERGY -> COOPERATION SLOPE BY OPPONENT")
print("=" * 80)

slope_rows = []

for opp in ["allC", "random", "allD"]:

    tmp = diag_alive[
        diag_alive["opponent_type"] == opp
    ]

    p_by_energy = (
        tmp
        .groupby("energy_self")["choice"]
        .mean()
    )

    p_e1 = (
        p_by_energy.loc[1]
        if 1 in p_by_energy.index
        else np.nan
    )

    p_e2 = (
        p_by_energy.loc[2]
        if 2 in p_by_energy.index
        else np.nan
    )

    slope = p_e2 - p_e1

    slope_rows.append({

        "opponent_type": opp,
        "P(choice=1 | energy=1)": p_e1,
        "P(choice=1 | energy=2)": p_e2,
        "energy_slope_E2_minus_E1": slope

    })

slope_df = pd.DataFrame(
    slope_rows
)

print(
    slope_df.round(3)
)

print("\nExpected qualitative pattern:")
print("allC:   slope > 0")
print("allD:   slope < 0")
print("random: weaker / intermediate")

# =============================================================================
# CONDITIONAL ON SIGN
# =============================================================================

print("\n")
print("=" * 80)
print("ENERGY -> CHOICE CONDITIONAL ON q_sign")
print("=" * 80)

def safe_corr(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) < 3:
        return np.nan

    if np.std(x) <= 1e-12:
        return np.nan

    if np.std(y) <= 1e-12:
        return np.nan

    return np.corrcoef(x, y)[0, 1]

for sign in [-1.0, 1.0]:

    tmp = diag_alive[
        diag_alive["q_sign_scalar"] == sign
    ]

    r = safe_corr(
        tmp["energy_self"],
        tmp["choice"]
    )

    print(
        f"q_sign={sign:+.0f}: "
        f"n={len(tmp)}, "
        f"corr(energy_self, choice)={r:.3f}"
    )

print("\nExpected:")
print("q_sign=+1: positive energy-choice relation")
print("q_sign=-1: negative energy-choice relation")

# =============================================================================
# HIGH-CERTAINTY DIAGNOSTICS
# =============================================================================

print("\n")
print("=" * 80)
print("HIGH-CERTAINTY DIAGNOSTICS")
print("=" * 80)

high_cert_cutoff = diag_alive["certainty"].quantile(
    0.75
)

diag_high = diag_alive[
    diag_alive["certainty"] >= high_cert_cutoff
].copy()

print(
    f"High-certainty cutoff: {high_cert_cutoff:.3f}"
)

high_summary = (

    diag_high

    .groupby(
        [
            "opponent_type",
            "energy_self"
        ]
    )

    .agg(

        n=("choice", "size"),

        mean_q_sign=("q_sign_scalar", "mean"),

        mean_delta_q=("delta_q_current", "mean"),

        mean_energy_term=("energy_self_term", "mean"),

        p_cooperate=("choice", "mean")

    )

)

print(
    high_summary.round(3)
)

print("\nHigh-certainty energy slopes:")

high_slope_rows = []

for opp in ["allC", "random", "allD"]:

    tmp = diag_high[
        diag_high["opponent_type"] == opp
    ]

    p_by_energy = (
        tmp
        .groupby("energy_self")["choice"]
        .mean()
    )

    p_e1 = (
        p_by_energy.loc[1]
        if 1 in p_by_energy.index
        else np.nan
    )

    p_e2 = (
        p_by_energy.loc[2]
        if 2 in p_by_energy.index
        else np.nan
    )

    high_slope_rows.append({

        "opponent_type": opp,
        "P(choice=1 | energy=1)": p_e1,
        "P(choice=1 | energy=2)": p_e2,
        "energy_slope_E2_minus_E1": p_e2 - p_e1

    })

high_slope_df = pd.DataFrame(
    high_slope_rows
)

print(
    high_slope_df.round(3)
)

# =============================================================================
# TERM-LEVEL CHECK
# =============================================================================

print("\n")
print("=" * 80)
print("TERM-LEVEL CHECK")
print("=" * 80)

term_summary = (

    diag_alive

    .groupby("opponent_type")

    .agg(

        mean_q_sign=("q_sign_scalar", "mean"),

        mean_delta_q=("delta_q_current", "mean"),

        mean_beta_energy_effective=("beta_energy_effective", "mean"),

        mean_energy_self_term=("energy_self_term", "mean"),

        mean_logit=("logit", "mean"),

        mean_p_choice=("p_choice", "mean"),

        mean_choice=("choice", "mean")

    )

    .loc[
        ["allC", "random", "allD"]
    ]

)

print(
    term_summary.round(3)
)

# =============================================================================
# FIGURES
# =============================================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 12)
)

# ----------------------------------------------------------
# Panel A: q_sign by opponent and energy
# ----------------------------------------------------------

plot_sign = (

    diag_alive

    .groupby(
        [
            "opponent_type",
            "energy_self"
        ]
    )["q_sign_scalar"]

    .mean()

    .unstack("opponent_type")

    .reindex(
        [1, 2]
    )

    [
        ["allC", "random", "allD"]
    ]

)

for opp in ["allC", "random", "allD"]:

    axes[0, 0].plot(

        plot_sign.index,

        plot_sign[opp],

        marker="o",

        linewidth=LINEWIDTH,

        label=opp

    )

axes[0, 0].axhline(
    0,
    linestyle="--",
    linewidth=2
)

axes[0, 0].set_title(
    "ΔQ Sign by Energy",
    fontsize=TITLE_SIZE,
    
)

axes[0, 0].set_xlabel(
    "Energy self",
    fontsize=LABEL_SIZE
)

axes[0, 0].set_ylabel(
    "Mean q_sign",
    fontsize=LABEL_SIZE
)

axes[0, 0].tick_params(
    labelsize=TICK_SIZE
)

axes[0, 0].legend(
    fontsize=LEGEND_SIZE,
    frameon=False
)

# ----------------------------------------------------------
# Panel B: cooperation by energy
# ----------------------------------------------------------

plot_choice = (

    diag_alive

    .groupby(
        [
            "opponent_type",
            "energy_self"
        ]
    )["choice"]

    .mean()

    .unstack("opponent_type")

    .reindex(
        [1, 2]
    )

    [
        ["allC", "random", "allD"]
    ]

)

for opp in ["allC", "random", "allD"]:

    axes[0, 1].plot(

        plot_choice.index,

        plot_choice[opp],

        marker="o",

        linewidth=LINEWIDTH,

        label=opp

    )

axes[0, 1].set_title(
    "Choice by Energy",
    fontsize=TITLE_SIZE,
    
)

axes[0, 1].set_xlabel(
    "Energy self",
    fontsize=LABEL_SIZE
)

axes[0, 1].set_ylabel(
    "P(cooperate)",
    fontsize=LABEL_SIZE
)

axes[0, 1].set_ylim(
    0,
    1
)

axes[0, 1].tick_params(
    labelsize=TICK_SIZE
)

axes[0, 1].legend(
    fontsize=LEGEND_SIZE,
    frameon=False
)

# ----------------------------------------------------------
# Panel C: effective energy term by energy
# ----------------------------------------------------------

plot_energy_term = (

    diag_alive

    .groupby(
        [
            "opponent_type",
            "energy_self"
        ]
    )["energy_self_term"]

    .mean()

    .unstack("opponent_type")

    .reindex(
        [1, 2]
    )

    [
        ["allC", "random", "allD"]
    ]

)

for opp in ["allC", "random", "allD"]:

    axes[1, 0].plot(

        plot_energy_term.index,

        plot_energy_term[opp],

        marker="o",

        linewidth=LINEWIDTH,

        label=opp

    )

axes[1, 0].axhline(
    0,
    linestyle="--",
    linewidth=2
)

axes[1, 0].set_title(
    "Signed Energy Term",
    fontsize=TITLE_SIZE,
    
)

axes[1, 0].set_xlabel(
    "Energy self",
    fontsize=LABEL_SIZE
)

axes[1, 0].set_ylabel(
    "Energy contribution to logit",
    fontsize=LABEL_SIZE
)

axes[1, 0].tick_params(
    labelsize=TICK_SIZE
)

axes[1, 0].legend(
    fontsize=LEGEND_SIZE,
    frameon=False
)

# ----------------------------------------------------------
# Panel D: high-certainty choice by energy
# ----------------------------------------------------------

plot_high_choice = (

    diag_high

    .groupby(
        [
            "opponent_type",
            "energy_self"
        ]
    )["choice"]

    .mean()

    .unstack("opponent_type")

    .reindex(
        [1, 2]
    )

    [
        ["allC", "random", "allD"]
    ]

)

for opp in ["allC", "random", "allD"]:

    axes[1, 1].plot(

        plot_high_choice.index,

        plot_high_choice[opp],

        marker="o",

        linewidth=LINEWIDTH,

        label=opp

    )

axes[1, 1].set_title(
    "High-Certainty Choice by Energy",
    fontsize=TITLE_SIZE,
    
)

axes[1, 1].set_xlabel(
    "Energy self",
    fontsize=LABEL_SIZE
)

axes[1, 1].set_ylabel(
    "P(cooperate)",
    fontsize=LABEL_SIZE
)

axes[1, 1].set_ylim(
    0,
    1
)

axes[1, 1].tick_params(
    labelsize=TICK_SIZE
)

axes[1, 1].legend(
    fontsize=LEGEND_SIZE,
    frameon=False
)

plt.tight_layout()
plt.show()

diag = sim_df_full.copy()

diag_alive = diag[
    (diag["energy_self"] > 0)
    &
    (diag["energy_other"] > 0)
].copy()

print("\nENERGY-SLOPE SIGN BY OPPONENT")
print(
    diag_alive
    .groupby("opponent_type")
    ["energy_policy_sign"]
    .mean()
    .round(3)
)

print("\nΔQ ENERGY SLOPE BY OPPONENT")
print(
    diag_alive
    .groupby("opponent_type")
    ["energy_slope_delta_q"]
    .mean()
    .round(3)
)

print("\nCHOICE BY OPPONENT AND ENERGY")
print(
    diag_alive
    .groupby(["opponent_type", "energy_self"])
    ["choice"]
    .mean()
    .round(3)
)

print("\nENERGY TERM BY OPPONENT AND ENERGY")
print(
    diag_alive
    .groupby(["opponent_type", "energy_self"])
    ["energy_self_term"]
    .mean()
    .round(3)
)

# %% DIAGNOSTIC: LEARNING RATES USED IN SIMULATION
# =============================================================================
# Goal:
# Check whether allC / allD used too-low learning rates and random too-high
# learning rates in the generated simulation.
#
# This reconstructs alpha directly from:
#
#   b_after = b_before + alpha * (opponent_action - b_before)
#
# so:
#
#   alpha = (b_after - b_before) / (opponent_action - b_before)
#
# This is the safest check because it uses the actual simulated belief updates.
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arviz as az
from scipy.special import expit

# =============================================================================
# SETTINGS
# =============================================================================

AGENT_ORDER = [
    "allC",
    "random",
    "allD"
]

agent_titles = {
    "allC": "All-C",
    "random": "Random",
    "allD": "All-D"
}

TITLE_SIZE = 24
LABEL_SIZE = 22
TICK_SIZE = 18
LEGEND_SIZE = 18

# =============================================================================
# CHECK REQUIRED DATAFRAME
# =============================================================================

if "sim_df_full" not in globals():

    raise NameError(
        "sim_df_full not found. Run the simulation first, or load the full "
        "un-collapsed simulation dataframe."
    )

required_cols = [
    "subject",
    "opponent_type",
    "belief_before",
    "belief_after",
    "opponent_action",
    "energy_self"
]

missing = [
    col for col in required_cols
    if col not in sim_df_full.columns
]

if len(missing) > 0:

    raise KeyError(
        "Missing required columns in sim_df_full:\n"
        + str(missing)
        + "\n\nAvailable columns:\n"
        + str(sim_df_full.columns.tolist())
    )

# =============================================================================
# RECONSTRUCT ALPHA FROM ACTUAL BELIEF UPDATES
# =============================================================================

df_alpha = sim_df_full.copy()

df_alpha["belief_before"] = df_alpha["belief_before"].astype(float)
df_alpha["belief_after"] = df_alpha["belief_after"].astype(float)
df_alpha["opponent_action"] = df_alpha["opponent_action"].astype(float)

# denominator of RW update
df_alpha["pe_denom"] = (
    df_alpha["opponent_action"]
    -
    df_alpha["belief_before"]
)

df_alpha["belief_change"] = (
    df_alpha["belief_after"]
    -
    df_alpha["belief_before"]
)

# Keep rows where an update should have occurred and denominator is safe
df_alpha = df_alpha[
    (df_alpha["energy_self"] > 0)
    &
    (np.abs(df_alpha["pe_denom"]) > 1e-8)
].copy()

df_alpha["alpha_recovered"] = (
    df_alpha["belief_change"]
    /
    df_alpha["pe_denom"]
)

# numerical tolerance
df_alpha = df_alpha[
    df_alpha["alpha_recovered"].between(-0.01, 1.01)
].copy()

df_alpha["alpha_recovered"] = (
    df_alpha["alpha_recovered"]
    .clip(0, 1)
)

# =============================================================================
# SUBJECT × OPPONENT ALPHA ESTIMATE
# =============================================================================
# Alpha should be constant for each simulated subject × opponent.
# Median is robust to tiny numerical artifacts.
# =============================================================================

alpha_by_pair = (
    df_alpha
    .groupby(
        [
            "subject",
            "opponent_type"
        ],
        as_index=False
    )
    .agg(
        alpha_recovered=("alpha_recovered", "median"),
        alpha_sd_within=("alpha_recovered", "std"),
        n_updates=("alpha_recovered", "size")
    )
)

alpha_by_pair = alpha_by_pair[
    alpha_by_pair["opponent_type"].isin(AGENT_ORDER)
].copy()

print("\n===================================")
print("RECOVERED SIMULATION ALPHAS")
print("===================================")

print(
    alpha_by_pair
    .groupby("opponent_type")["alpha_recovered"]
    .agg(["mean", "std", "min", "median", "max"])
    .reindex(AGENT_ORDER)
    .round(4)
)

print("\nWithin-pair alpha SD diagnostic:")
print(
    alpha_by_pair
    .groupby("opponent_type")["alpha_sd_within"]
    .agg(["mean", "median", "max"])
    .reindex(AGENT_ORDER)
    .round(8)
)

# =============================================================================
# LOAD EMPIRICAL FIT AND RECOVER EMPIRICAL ALPHA DISTRIBUTIONS
# =============================================================================

idata_emp = az.from_netcdf(
    "feature_model_20260614_030136.nc"
)

alpha_emp = (
    idata_emp
    .posterior["alpha"]
    .values
)

# chain, draw, pair -> sample, pair
alpha_emp = alpha_emp.reshape(
    alpha_emp.shape[0] * alpha_emp.shape[1],
    alpha_emp.shape[2]
)

pair_data = (
    idata_emp
    .constant_data["pair_data"]
    .values
    .astype(int)
)

agent_data = (
    idata_emp
    .constant_data["agent_data"]
    .values
    .astype(int)
)

pair_first_idx = np.unique(
    pair_data,
    return_index=True
)[1]

pair_agent_code = (
    agent_data[pair_first_idx]
    .astype(int)
)

EMP_CODE_TO_AGENT = {
    0: "allC",
    1: "random",
    2: "allD"
}

pair_order_table = pd.DataFrame({

    "pair_idx": np.arange(len(pair_agent_code)),
    "agent_idx": pair_agent_code

})

pair_order_table["agent"] = (
    pair_order_table["agent_idx"]
    .map(EMP_CODE_TO_AGENT)
)

emp_alpha_rows = []

for agent in AGENT_ORDER:

    pair_idx_agent = (
        pair_order_table
        .loc[
            pair_order_table["agent"] == agent,
            "pair_idx"
        ]
        .values
    )

    vals = alpha_emp[:, pair_idx_agent].reshape(-1)

    for v in vals:

        emp_alpha_rows.append({

            "source": "Empirical posterior",
            "opponent_type": agent,
            "alpha": float(v)

        })

emp_alpha_long = pd.DataFrame(emp_alpha_rows)

# =============================================================================
# SIMULATION ALPHA LONG FORMAT
# =============================================================================

sim_alpha_long = alpha_by_pair.rename(
    columns={
        "alpha_recovered": "alpha"
    }
)[
    [
        "opponent_type",
        "alpha"
    ]
].copy()

sim_alpha_long["source"] = "Simulation used"

alpha_long = pd.concat(
    [
        emp_alpha_long,
        sim_alpha_long
    ],
    ignore_index=True
)

# =============================================================================
# SUMMARY TABLE: EMPIRICAL VS SIMULATION USED
# =============================================================================

alpha_summary = (
    alpha_long
    .groupby(
        [
            "source",
            "opponent_type"
        ]
    )["alpha"]
    .agg(
        mean="mean",
        sd="std",
        q03=lambda x: np.quantile(x, 0.03),
        q50=lambda x: np.quantile(x, 0.50),
        q97=lambda x: np.quantile(x, 0.97),
        n="size"
    )
    .reset_index()
)

print("\n===================================")
print("EMPIRICAL VS SIMULATION ALPHA SUMMARY")
print("===================================")

print(
    alpha_summary
    .sort_values(
        [
            "opponent_type",
            "source"
        ]
    )
    .round(4)
)

print("\nWide mean alpha:")
print(
    alpha_summary
    .pivot(
        index="opponent_type",
        columns="source",
        values="mean"
    )
    .reindex(AGENT_ORDER)
    .round(4)
)

# =============================================================================
# PLOT 1: EMPIRICAL POSTERIOR VS ACTUAL SIMULATION ALPHAS
# =============================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    sharey=True
)

bins = np.linspace(
    0,
    1,
    41
)

for ax, agent in zip(axes, AGENT_ORDER):

    emp_vals = (
        emp_alpha_long
        .loc[
            emp_alpha_long["opponent_type"] == agent,
            "alpha"
        ]
        .values
    )

    sim_vals = (
        sim_alpha_long
        .loc[
            sim_alpha_long["opponent_type"] == agent,
            "alpha"
        ]
        .values
    )

    ax.hist(
        emp_vals,
        bins=bins,
        density=True,
        alpha=0.45,
        label="Empirical posterior"
    )

    ax.hist(
        sim_vals,
        bins=bins,
        density=True,
        alpha=0.65,
        label="Simulation used"
    )

    ax.axvline(
        emp_vals.mean(),
        linewidth=3,
        linestyle="--"
    )

    ax.axvline(
        sim_vals.mean(),
        linewidth=3,
        linestyle="-"
    )

    ax.set_title(
        agent_titles[agent],
        fontsize=TITLE_SIZE,
        
    )

    ax.set_xlabel(
        "RW learning rate α",
        fontsize=LABEL_SIZE,
        
    )

    ax.tick_params(
        axis="both",
        labelsize=TICK_SIZE
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel(
    "Density",
    fontsize=LABEL_SIZE,
    
)

axes[0].legend(
    frameon=False,
    fontsize=LEGEND_SIZE
)

plt.tight_layout()
plt.show()

# =============================================================================
# PLOT 2: SUBJECT-LEVEL USED ALPHAS BY AGENT
# =============================================================================

fig, ax = plt.subplots(
    figsize=(8, 6)
)

data_to_plot = [
    alpha_by_pair
    .loc[
        alpha_by_pair["opponent_type"] == agent,
        "alpha_recovered"
    ]
    .values
    for agent in AGENT_ORDER
]

ax.boxplot(
    data_to_plot,
    labels=[
        agent_titles[a]
        for a in AGENT_ORDER
    ],
    showfliers=False
)

# jitter points
rng = np.random.default_rng(123)

for i, vals in enumerate(data_to_plot, start=1):

    x = rng.normal(
        i,
        0.04,
        size=len(vals)
    )

    ax.scatter(
        x,
        vals,
        alpha=0.55,
        s=35
    )

ax.set_ylabel(
    "Recovered α used in simulation",
    fontsize=LABEL_SIZE,
    
)

ax.set_xlabel(
    "Opponent",
    fontsize=LABEL_SIZE,
    
)

ax.set_title(
    "Actual Learning Rates Used by Simulation",
    fontsize=TITLE_SIZE,
    
)

ax.set_ylim(
    0,
    1
)

ax.tick_params(
    axis="both",
    labelsize=TICK_SIZE
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="y",
    alpha=0.25
)

plt.tight_layout()
plt.show()

# =============================================================================
# DIRECT TEST OF YOUR SUSPICION
# =============================================================================

mean_alpha = (
    alpha_by_pair
    .groupby("opponent_type")["alpha_recovered"]
    .mean()
    .reindex(AGENT_ORDER)
)

print("\n===================================")
print("DIRECT SUSPICION CHECK")
print("===================================")

print(
    mean_alpha.round(4)
)

print("\nPattern relevant to suspicion:")
print(
    "allC too low?   allC mean alpha   =",
    round(mean_alpha.loc["allC"], 4)
)

print(
    "random too high? random mean alpha =",
    round(mean_alpha.loc["random"], 4)
)

print(
    "allD too low?   allD mean alpha   =",
    round(mean_alpha.loc["allD"], 4)
)

if (
    mean_alpha.loc["random"] > mean_alpha.loc["allC"]
    and
    mean_alpha.loc["random"] > mean_alpha.loc["allD"]
):

    print(
        "\nYES: random used the highest learning rate. "
        "This is consistent with your suspicion."
    )

else:

    print(
        "\nNO: random did not use the highest learning rate. "
        "The anomaly is probably not explained by alpha assignment alone."
    )

# %% DIAGNOSTIC: INTERCEPTS USED IN SIMULATION
# =============================================================================

print("\n" + "=" * 80)
print("INTERCEPTS USED IN SIMULATION")
print("=" * 80)

print(
    sim_df_full
    .groupby("opponent_type")["intercept_used"]
    .agg(["mean", "std", "min", "median", "max"])
    .reindex(["allC", "random", "allD"])
    .round(3)
)

print("\nCHOICE RATES BY OPPONENT")
print(
    sim_df_full
    .groupby("opponent_type")["choice"]
    .mean()
    .reindex(["allC", "random", "allD"])
    .round(3)
)

print("\nMEAN P_CHOICE BY OPPONENT")
print(
    sim_df_full
    .groupby("opponent_type")["p_choice"]
    .mean()
    .reindex(["allC", "random", "allD"])
    .round(3)
)

print("\nMEAN LOGIT BY OPPONENT")
print(
    sim_df_full
    .groupby("opponent_type")["logit"]
    .mean()
    .reindex(["allC", "random", "allD"])
    .round(3)
)

# %% DIAGNOSTIC: VERIFY SIMULATION INTERCEPTS AGAINST EMPIRICAL POSTERIOR
# =============================================================================
# Goal:
# Check whether intercepts used in the generator match the empirical
# intercept posterior distribution per agent.
# =============================================================================

import numpy as np
import pandas as pd

AGENT_ORDER = ["allC", "random", "allD"]

# =============================================================================
# EMPIRICAL INTERCEPT DISTRIBUTION BY AGENT
# =============================================================================

emp_intercept_rows = []

if INTERCEPT_LEVEL in ["pair", "pair_reconstructed"]:

    for agent in AGENT_ORDER:

        pair_idx_agent = emp_alpha_pairs[agent]

        vals = (
            intercept_samples[:, pair_idx_agent]
            .reshape(-1)
        )

        emp_intercept_rows.append({

            "agent": agent,
            "source": "Empirical posterior",
            "mean": vals.mean(),
            "std": vals.std(),
            "min": vals.min(),
            "q05": np.quantile(vals, 0.05),
            "median": np.quantile(vals, 0.50),
            "q95": np.quantile(vals, 0.95),
            "max": vals.max()

        })

elif INTERCEPT_LEVEL == "agent":

    for agent in AGENT_ORDER:

        agent_idx = EMPIRICAL_AGENT_CODE[agent]

        vals = intercept_samples[:, agent_idx]

        emp_intercept_rows.append({

            "agent": agent,
            "source": "Empirical posterior",
            "mean": vals.mean(),
            "std": vals.std(),
            "min": vals.min(),
            "q05": np.quantile(vals, 0.05),
            "median": np.quantile(vals, 0.50),
            "q95": np.quantile(vals, 0.95),
            "max": vals.max()

        })

else:

    raise ValueError(
        f"Unknown INTERCEPT_LEVEL: {INTERCEPT_LEVEL}"
    )

emp_intercept_summary = pd.DataFrame(emp_intercept_rows)

# =============================================================================
# SIMULATION-USED INTERCEPT DISTRIBUTION BY AGENT
# =============================================================================

sim_intercept_summary = (

    sim_df_full

    .groupby("opponent_type")["intercept_used"]

    .agg(

        mean="mean",
        std="std",
        min="min",
        q05=lambda x: np.quantile(x, 0.05),
        median="median",
        q95=lambda x: np.quantile(x, 0.95),
        max="max"

    )

    .reindex(AGENT_ORDER)

    .reset_index()

    .rename(columns={"opponent_type": "agent"})

)

sim_intercept_summary["source"] = "Simulation used"

# =============================================================================
# COMBINE AND PRINT
# =============================================================================

intercept_check = pd.concat(

    [
        emp_intercept_summary,
        sim_intercept_summary
    ],

    ignore_index=True

)

intercept_check = intercept_check[

    [
        "source",
        "agent",
        "mean",
        "std",
        "min",
        "q05",
        "median",
        "q95",
        "max"
    ]

]

print("\n" + "=" * 80)
print("EMPIRICAL VS SIMULATION-USED INTERCEPTS")
print("=" * 80)

print(
    intercept_check
    .sort_values(["agent", "source"])
    .round(3)
)

# =============================================================================
# MEAN DIFFERENCE TABLE
# =============================================================================

emp_means = (
    emp_intercept_summary
    .set_index("agent")["mean"]
    .reindex(AGENT_ORDER)
)

sim_means = (
    sim_intercept_summary
    .set_index("agent")["mean"]
    .reindex(AGENT_ORDER)
)

diff_table = pd.DataFrame({

    "empirical_mean": emp_means,
    "simulation_used_mean": sim_means,
    "difference_sim_minus_emp": sim_means - emp_means

})

print("\n" + "=" * 80)
print("INTERCEPT MEAN DIFFERENCES")
print("=" * 80)

print(
    diff_table.round(3)
)

# %% DIAGNOSTIC: BW / CE STRENGTHS USED IN SIMULATION
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

strength_by_subject = (
    sim_df_full
    .groupby("subject", as_index=False)
    .agg(
        bw_strength=("bw_strength", "first"),
        ce_strength=("ce_strength", "first")
    )
)

print("\n===================================")
print("SUBJECT-LEVEL BW / CE STRENGTHS")
print("===================================")

print(
    strength_by_subject[
        [
            "bw_strength",
            "ce_strength"
        ]
    ]
    .agg(["mean", "std", "min", "median", "max"])
    .round(3)
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

data_to_plot = [
    strength_by_subject["bw_strength"].values,
    strength_by_subject["ce_strength"].values
]

ax.boxplot(
    data_to_plot,
    labels=[
        "BW strength",
        "CE strength"
    ],
    showfliers=False
)

rng_plot = np.random.default_rng(123)

for i, vals in enumerate(data_to_plot, start=1):

    x = rng_plot.normal(
        i,
        0.04,
        size=len(vals)
    )

    ax.scatter(
        x,
        vals,
        alpha=0.6,
        s=40
    )

ax.axhline(
    0,
    linestyle="--",
    linewidth=2
)

ax.set_ylabel(
    "Policy expression gain",
    fontsize=20,
    
)

ax.set_title(
    "Subject-Level BW and CE Policy Gains",
    fontsize=22,
    
)

ax.tick_params(
    axis="both",
    labelsize=16
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="y",
    alpha=0.25
)

plt.tight_layout()
plt.show()

# %% DIAGNOSTIC: ACTUAL BW AND CE TERMS IN GENERATED CHOICES
# =============================================================================

diag_terms = sim_df_full.copy()

diag_terms_alive = diag_terms[
    (diag_terms["energy_self"] > 0)
    &
    (diag_terms["energy_other"] > 0)
].copy()

term_summary = (
    diag_terms_alive
    .groupby("opponent_type")
    .agg(
        mean_abs_weather_term=("weather_term", lambda x: np.mean(np.abs(x))),
        mean_abs_energy_term=("energy_self_term", lambda x: np.mean(np.abs(x))),
        mean_abs_bw_term=("bw_term", lambda x: np.mean(np.abs(x))),
        mean_abs_ce_term=("ce_term", lambda x: np.mean(np.abs(x))),
        mean_logit=("logit", "mean"),
        mean_p_choice=("p_choice", "mean"),
        mean_choice=("choice", "mean")
    )
    .reindex(
        [
            "allC",
            "random",
            "allD"
        ]
    )
)

print("\n===================================")
print("TERM-LEVEL CONTRIBUTIONS TO SIMULATED LOGIT")
print("===================================")

print(
    term_summary.round(3)
)

print("\nBW/CE term ratio:")
print(
    (
        term_summary["mean_abs_bw_term"]
        /
        (term_summary["mean_abs_ce_term"] + 1e-12)
    )
    .round(3)
)

# %%
# Recover Empirical Models from Simulation
# =============================================================================
# %% RECOVERY PREPROCESSING

# =============================================================================
# RECOVERY PREPROCESSING
# =============================================================================

sim_df_full = pd.read_csv("simulation_generated_full_FIN.csv")

df_model = sim_df_full.copy()

# --------------------------------------------------
# REMOVE DEAD STATES
# --------------------------------------------------

df_model = df_model[

    (df_model["energy_self"] > 0)
    &
    (df_model["energy_other"] > 0)

].reset_index(drop=True)

# --------------------------------------------------
# SUBJECT INDEX
# --------------------------------------------------

df_model["subj_idx"] = (

    pd.Categorical(
        df_model["subject"]
    ).codes

).astype(np.int32)

# --------------------------------------------------
# AGENT INDEX
# --------------------------------------------------

agent_map = {

    "allC": 0,
    "random": 1,
    "allD": 2

}

df_model["agent_idx"] = (

    df_model["opponent_type"]
    .map(agent_map)
    .astype(np.int32)

)

# --------------------------------------------------
# CONTINUOUS TRIAL INDEX WITHIN SUBJECT × AGENT
# --------------------------------------------------
# This matches the simulation because beliefs are carried across games
# for each subject × opponent.

df_model["trial_idx"] = (

    df_model["game"] * 3
    +
    df_model["day"]

).astype(np.int32)

# --------------------------------------------------
# SORT
# --------------------------------------------------

df_model = (

    df_model
    .sort_values(
        [
            "subj_idx",
            "agent_idx",
            "trial_idx"
        ]
    )
    .reset_index(drop=True)

)

# --------------------------------------------------
# SEQUENCES
# --------------------------------------------------
# One sequence per subject × agent because the simulated belief does
# not reset at every game.

df_model["sequence_id"] = (

    df_model["subj_idx"] * 3
    +
    df_model["agent_idx"]

).astype(np.int32)

df_model["new_sequence"] = (

    df_model
    .groupby("sequence_id")
    .cumcount()
    .eq(0)
    .astype(np.int8)

)

# --------------------------------------------------
# OBS INDEX
# --------------------------------------------------

df_model["obs_idx"] = np.arange(

    len(df_model),
    dtype=np.int32

)

# --------------------------------------------------
# EMPIRICAL VARIABLE NAMES
# --------------------------------------------------

df_model["participant_choice"] = (

    df_model["choice"]
    .astype(np.int8)

)

df_model["opponent_choice"] = (

    df_model["opponent_action"]
    .astype(np.int8)

)

df_model["current_energy_participant"] = (

    df_model["energy_self"]
    .astype(np.int32)

)

df_model["current_energy_agent"] = (

    df_model["energy_other"]
    .astype(np.int32)

)

df_model["weather_type"] = (

    df_model["weather"]
    .astype(np.int32)

)

df_model["day_idx"] = (

    df_model["day"]
    .astype(np.int32)

)

# --------------------------------------------------
# STATE INDEX
# --------------------------------------------------

df_model["state_self"] = (

    df_model["energy_self"] * 3
    +
    df_model["energy_other"]

).astype(np.int32)

# --------------------------------------------------
# ARRAYS
# --------------------------------------------------

y = (
    df_model["participant_choice"]
    .values
    .astype(np.int8)
)

opp_choice = (
    df_model["opponent_choice"]
    .values
    .astype(np.float32)
)

subj_idx = (
    df_model["subj_idx"]
    .values
    .astype(np.int32)
)

agent_idx = (
    df_model["agent_idx"]
    .values
    .astype(np.int32)
)

sequence_id = (
    df_model["sequence_id"]
    .values
    .astype(np.int32)
)

trial_idx = (
    df_model["trial_idx"]
    .values
    .astype(np.int32)
)

new_sequence = (
    df_model["new_sequence"]
    .values
    .astype(np.int8)
)

weather_type = (
    df_model["weather_type"]
    .values
    .astype(np.float32)
)

current_energy_participant = (

    df_model["current_energy_participant"]
    .values
    .astype(np.float32)

)

current_energy_agent = (

    df_model["current_energy_agent"]
    .values
    .astype(np.float32)

)

state_self = (

    df_model["state_self"]
    .values
    .astype(np.int32)

)

R = (
    df_model["R"]
    .values
    .astype(np.float32)
)

S = (
    df_model["S"]
    .values
    .astype(np.float32)
)

Tpay = (
    df_model["Tpay"]
    .values
    .astype(np.float32)
)

P = (
    df_model["P"]
    .values
    .astype(np.float32)
)

# ======================================================================
# CONSTANTS
# ======================================================================

n_agents = 3

# --------------------------------------------------
# PAIR INDEX
# --------------------------------------------------

pair_idx = (

    subj_idx * n_agents
    +
    agent_idx

).astype(np.int32)

n_pairs = len(
    np.unique(pair_idx)
)

n_subj = len(
    np.unique(subj_idx)
)

# --------------------------------------------------
# SANITY CHECKS
# --------------------------------------------------

print("Subjects:", n_subj)
print("Pairs:", n_pairs)
print("Trials:", len(y))

print("\nAgent counts:")
print(
    pd.Series(agent_idx)
    .value_counts()
    .sort_index()
)

print("\nOpponent cooperation rate by agent:")
print(
    df_model
    .groupby("agent_idx")["opponent_choice"]
    .mean()
    .round(3)
)

print("\nParticipant cooperation rate by agent:")
print(
    df_model
    .groupby("agent_idx")["participant_choice"]
    .mean()
    .round(3)
)

print("\nNew sequence count:")
print(
    df_model["new_sequence"]
    .sum()
)

print("\nExpected new sequence count:")
print(
    n_pairs
)

assert df_model["new_sequence"].sum() == n_pairs
assert n_pairs == n_subj * n_agents
assert set(df_model["agent_idx"].unique()) == {0, 1, 2}

# %% ANALYSIS 1: MDP-BASED LEARNING MODEL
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

        random_seed=42,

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
    f"simulationfit_deltaq_model_{timestamp}.nc"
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

# %% ANALYSIS 2: FEATURE-BASED LEARNING MODEL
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

        random_seed=42,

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
    f"simulationfit_feature_model_{timestamp}.nc"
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

# %% MODEL COMPARISON

# ======================================================================
# Compare deltaQ-learner to feature-based (compressed) learner
# ======================================================================

import arviz as az

# # Load models
# idata = az.from_netcdf(
#     "simulationfit_deltaq_model_20260706_233403.nc"
# )

# idata_feature = az.from_netcdf(
#     "simulationfit_feature_model_20260707_100402.nc"
# )

# Recover loglikelihood for deltaQ model
with model:
    
    idata = pm.compute_log_likelihood(
        idata
    )

# Recover loglikelihood for feature model
with feature_model:
    
    idata_feature = pm.compute_log_likelihood(
        idata_feature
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
    figsize=(9, 5)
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
    # 
)

ax.tick_params(
    axis="both",
    labelsize=18
)

ax.set_title(
    "Model Comparison for Simulated Data",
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

# %% DIAGNOSTIC: GROUP-LEVEL CONVERGENCE CHECK
# =============================================================================
#
# Goal:
# Check whether the convergence warning is driven by relevant group-level
# parameters, rather than many subject-/pair-level parameters.
#
# =============================================================================

import arviz as az
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# DEFINE GROUP-LEVEL PARAMETERS OF INTEREST
# =============================================================================

group_vars = [
    # learning-rate hierarchy
    "mu_alpha_agent",
    "sigma_alpha",
    
    # intercept hierarchy
    "mu_intercept_agent",
    "sigma_intercept",

    # belief x weather hierarchy
    "mu_beta_bw_agent",
    "sigma_beta_bw",

    # certainty x energy hierarchy
    "mu_beta_ce_agent",
    "sigma_beta_ce",

    # trial-learning effects, if present
    "mu_beta_weather_learn",
    "sigma_beta_weather_learn",
    "mu_beta_energy_learn",
    "sigma_beta_energy_learn",
]

# keep only variables that actually exist in this model
group_vars = [
    v for v in group_vars
    if v in idata_feature.posterior.data_vars
]

print("\nGroup-level variables found:")
print(group_vars)

# =============================================================================
# SUMMARY TABLE FOR GROUP-LEVEL PARAMETERS
# =============================================================================

summary_group = az.summary(
    idata_feature,
    var_names=group_vars,
    round_to=3
)

# Add explicit diagnostic flags
summary_group["flag_rhat_gt_1.01"] = summary_group["r_hat"] > 1.01
summary_group["flag_rhat_gt_1.05"] = summary_group["r_hat"] > 1.05
summary_group["flag_ess_bulk_lt_400"] = summary_group["ess_bulk"] < 400
summary_group["flag_ess_tail_lt_400"] = summary_group["ess_tail"] < 400
summary_group["flag_mcse_mean_large"] = (
    summary_group["mcse_mean"].abs()
    >
    0.05 * summary_group["sd"].abs()
)

# Sort by worst diagnostics
summary_group_sorted = (
    summary_group
    .sort_values(
        by=["r_hat", "ess_bulk", "ess_tail"],
        ascending=[False, True, True]
    )
)

print("\nGROUP-LEVEL DIAGNOSTIC SUMMARY:")
display(summary_group_sorted)

# =============================================================================
# PRINT ONLY PROBLEMATIC GROUP-LEVEL PARAMETERS
# =============================================================================

problem_group = summary_group_sorted[
    (summary_group_sorted["r_hat"] > 1.01)
    |
    (summary_group_sorted["ess_bulk"] < 400)
    |
    (summary_group_sorted["ess_tail"] < 400)
    |
    (summary_group_sorted["flag_mcse_mean_large"])
]

print("\nPROBLEMATIC GROUP-LEVEL PARAMETERS:")
if len(problem_group) == 0:
    print("No problematic group-level parameters detected by these thresholds.")
else:
    display(problem_group)

# =============================================================================
# FULL MODEL WORST PARAMETERS
# =============================================================================
#
# This checks whether the warning is caused by group-level parameters
# or mostly by subject-/pair-level latent parameters.
#
# =============================================================================

summary_all = az.summary(
    idata_feature,
    round_to=3
)

summary_all["is_group_level"] = summary_all.index.to_series().apply(
    lambda name: any(name.startswith(v) for v in group_vars)
)

summary_all_sorted = (
    summary_all
    .sort_values(
        by=["r_hat", "ess_bulk", "ess_tail"],
        ascending=[False, True, True]
    )
)

print("\nWORST 40 PARAMETERS OVERALL:")
display(
    summary_all_sorted[
        [
            "mean",
            "sd",
            "mcse_mean",
            "ess_bulk",
            "ess_tail",
            "r_hat",
            "is_group_level"
        ]
    ].head(40)
)

print("\nCOUNT OF PROBLEMATIC PARAMETERS:")
print(
    pd.Series(
        {
            "rhat_gt_1.01_all": int((summary_all["r_hat"] > 1.01).sum()),
            "rhat_gt_1.01_group": int(
                (
                    (summary_all["r_hat"] > 1.01)
                    &
                    (summary_all["is_group_level"])
                ).sum()
            ),
            "ess_bulk_lt_400_all": int((summary_all["ess_bulk"] < 400).sum()),
            "ess_bulk_lt_400_group": int(
                (
                    (summary_all["ess_bulk"] < 400)
                    &
                    (summary_all["is_group_level"])
                ).sum()
            ),
            "ess_tail_lt_400_all": int((summary_all["ess_tail"] < 400).sum()),
            "ess_tail_lt_400_group": int(
                (
                    (summary_all["ess_tail"] < 400)
                    &
                    (summary_all["is_group_level"])
                ).sum()
            ),
        }
    )
)

# =============================================================================
# TRACE PLOTS FOR PROBLEMATIC GROUP-LEVEL PARAMETERS
# =============================================================================

if len(problem_group) > 0:

    # Extract base variable names from entries like "mu_alpha_agent[2]"
    problem_base_vars = sorted(
        set(
            name.split("[")[0]
            for name in problem_group.index
        )
    )

    print("\nGenerating trace plots for problematic group-level variables:")
    print(problem_base_vars)

    az.plot_trace(
        idata_feature,
        var_names=problem_base_vars,
        compact=False
    )

    plt.tight_layout()
    plt.show()

else:
    print("\nSkipping trace plots because no problematic group-level parameters were found.")

# =============================================================================
# RANK PLOTS FOR PROBLEMATIC GROUP-LEVEL PARAMETERS
# =============================================================================
#
# Rank plots are often better than raw traces for spotting chain mixing problems.
#
# =============================================================================

if len(problem_group) > 0:

    az.plot_rank(
        idata_feature,
        var_names=problem_base_vars,
        kind="bars"
    )

    plt.tight_layout()
    plt.show()

# =============================================================================
# ENERGY / BFMI / DIVERGENCE CHECK
# =============================================================================
#
# Even if R-hat looks okay, divergences or bad BFMI can indicate geometry problems.
#
# =============================================================================

print("\nSAMPLER STATS:")

if "diverging" in idata_feature.sample_stats:

    n_div = int(idata_feature.sample_stats["diverging"].sum().values)
    print(f"Total divergences: {n_div}")

else:
    print("No divergence information found in sample_stats.")

try:
    bfmi = az.bfmi(idata_feature)
    print("\nBFMI by chain:")
    print(bfmi)

except Exception as e:
    print("\nCould not compute BFMI:")
    print(e)

# =============================================================================
# # OPTIONAL: SAVE DIAGNOSTIC TABLES
# # =============================================================================

# summary_group_sorted.to_csv(
#     "diagnostics_group_level_summary.csv"
# )

# summary_all_sorted.to_csv(
#     "diagnostics_all_parameters_summary.csv"
# )

# print("\nSaved:")
# print("diagnostics_group_level_summary.csv")
# print("diagnostics_all_parameters_summary.csv")

# %% COMPARE PARAMETERS EMPIRICAL - SIMULATION

# =============================================================================
# QUALITATIVE RECOVERY
# =============================================================================

import arviz as az
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


# =============================================================================
# LOAD MODELS
# =============================================================================

idata_emp = az.from_netcdf(
    "feature_model_20260614_030136.nc"
)

# # Simulation fit from current notebook
# idata_feature = az.from_netcdf(
#     "simulationfit_feature_model_20260628_181650.nc"
# )

# =============================================================================
# AGENT ORDER
# =============================================================================
# Verified from empirical idata:
# 0 = allC
# 1 = allD
# 2 = random

AGENT_ORDER = [
    "allC",
    "random",
    "allD"
]

# No reordering anymore
ORDER_EMP = None
ORDER_SIM = None


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def extract_agent_posterior(
    idata,
    var,
    order=None
):

    da = idata.posterior[var]

    agent_dim = [
        d for d in da.dims
        if d not in ["chain", "draw"]
    ][0]

    if order is not None:

        da = da.isel(
            {
                agent_dim: order
            }
        )

    arr = (
        da
        .stack(sample=("chain", "draw"))
        .transpose(agent_dim, "sample")
        .values
    )

    return arr


def summarize_agent_var(
    arr,
    labels,
    source,
    var
):

    rows = []

    for i, label in enumerate(labels):

        x = arr[i]

        rows.append({

            "source": source,
            "parameter": var,
            "agent": label,

            "mean": x.mean(),
            "sd": x.std(),

            "hdi_3": np.quantile(x, 0.03),
            "hdi_97": np.quantile(x, 0.97),

            "p_gt_0": np.mean(x > 0),
            "p_lt_0": np.mean(x < 0)

        })

    return pd.DataFrame(rows)


# =============================================================================
# EXTRACT AND COMPARE
# =============================================================================

tables = []

for var in [

    "mu_beta_bw_agent",
    "mu_beta_ce_agent",
    "mu_alpha_agent",
    "mu_intercept_agent"

]:

    emp_arr = extract_agent_posterior(
        idata_emp,
        var,
        order=ORDER_EMP
    )

    sim_arr = extract_agent_posterior(
        idata_feature,
        var,
        order=ORDER_SIM
    )

    tables.append(
        summarize_agent_var(
            emp_arr,
            AGENT_ORDER,
            "empirical",
            var
        )
    )

    tables.append(
        summarize_agent_var(
            sim_arr,
            AGENT_ORDER,
            "simulation",
            var
        )
    )


aligned_summary = pd.concat(
    tables,
    ignore_index=True
)

print(
    aligned_summary.round(3)
)


# =============================================================================
# FOCUSED CE CHECK
# =============================================================================

ce_check = aligned_summary[
    aligned_summary["parameter"] == "mu_beta_ce_agent"
].copy()

print("\nCERTAINTY × ENERGY RECOVERY")
print("=" * 80)

print(
    ce_check[
        [
            "source",
            "agent",
            "mean",
            "hdi_3",
            "hdi_97",
            "p_gt_0",
            "p_lt_0"
        ]
    ].round(3)
)

# =============================================================================
# SETTINGS
# =============================================================================

TITLE_SIZE = 24
LABEL_SIZE = 22
TICK_SIZE = 18
LEGEND_SIZE = 18

# =============================================================================
# EXTRACT PAIR-LEVEL POSTERIORS
# =============================================================================

def posterior_mean(idata, var):

    return (

        idata.posterior[var]

        .mean(
            dim=("chain","draw")
        )

        .values

    )

# ----------------------------------------------------------
# EMPIRICAL
# ----------------------------------------------------------

alpha_emp = posterior_mean(
    idata_emp,
    "alpha"
)

intercept_emp = posterior_mean(
    idata_emp,
    "intercept"
)

bw_emp = posterior_mean(
    idata_emp,
    "beta_bw"
)

ce_emp = posterior_mean(
    idata_emp,
    "beta_ce"
)

# ----------------------------------------------------------
# SIMULATION
# ----------------------------------------------------------

alpha_sim = posterior_mean(
    idata_feature,
    "alpha"
)

intercept_sim = posterior_mean(
    idata_feature,
    "intercept"
)

bw_sim = posterior_mean(
    idata_feature,
    "beta_bw"
)

ce_sim = posterior_mean(
    idata_feature,
    "beta_ce"
)

# =============================================================================
# MATCH SAMPLE SIZES
# =============================================================================

rng = np.random.default_rng(42)

sim_idx = rng.choice(

    len(alpha_sim),

    size=len(alpha_emp),

    replace=False

)

alpha_sim_match = alpha_sim[sim_idx]
intercept_sim_match = intercept_sim[sim_idx]
bw_sim_match = bw_sim[sim_idx]
ce_sim_match = ce_sim[sim_idx]

# =============================================================================
# RECOVERY TABLE
# =============================================================================

def recovery_stats(emp, sim):

    r, p = pearsonr(emp, sim)

    rmse = np.sqrt(
        np.mean(
            (emp - sim)**2
        )
    )

    sign_acc = np.mean(
        np.sign(emp)
        ==
        np.sign(sim)
    )

    return r, p, rmse, sign_acc

results = []

for name, emp, sim in [

    ("Alpha", alpha_emp, alpha_sim_match),

    ("Intercept", intercept_emp, intercept_sim_match),

    ("BW", bw_emp, bw_sim_match),

    ("CE", ce_emp, ce_sim_match)

]:

    r, p, rmse, sign_acc = recovery_stats(
        emp,
        sim
    )

    results.append([

        name,

        r,

        p,

        rmse,

        sign_acc

    ])

recovery_df = pd.DataFrame(

    results,

    columns=[

        "Parameter",

        "r",

        "p",

        "RMSE",

        "SignAgreement"

    ]

)

print("\n")
print("="*80)
print("PARAMETER RECOVERY")
print("="*80)
print(
    recovery_df.round(3)
)

# =============================================================================
# FIGURE 1
# RECOVERY SCATTERS
# =============================================================================

fig, axes = plt.subplots(

    2,
    2,
    figsize=(14,12)

)

params = [

    ("Learning rate", alpha_emp, alpha_sim_match),

    ("Intercept", intercept_emp, intercept_sim_match),

    ("Belief × Weather", bw_emp, bw_sim_match),

    ("Certainty × Energy", ce_emp, ce_sim_match)

]

for ax, (title, emp, sim) in zip(

    axes.flatten(),

    params

):

    r, _ = pearsonr(
        emp,
        sim
    )

    ax.scatter(

        emp,

        sim,

        alpha=.7,

        s=60

    )

    lims = [

        min(emp.min(), sim.min()),

        max(emp.max(), sim.max())

    ]

    ax.plot(

        lims,

        lims,

        "--",

        linewidth=2

    )

    ax.set_title(

        f"{title}\nr={r:.2f}",

        fontsize=TITLE_SIZE,

        # 

    )

    ax.set_xlabel(

        "Empirical",

        fontsize=LABEL_SIZE

    )

    ax.set_ylabel(

        "Simulation",

        fontsize=LABEL_SIZE

    )

    ax.tick_params(

        labelsize=TICK_SIZE

    )

plt.tight_layout()
plt.show()

# =============================================================================
# FIGURE 2
# GROUP-LEVEL AGENT COMPARISON
# =============================================================================

agent_labels = [

    "allC",
    "random",
    "allD"

]

group_params = [

    "mu_alpha_agent",
    "mu_intercept_agent",
    "mu_beta_bw_agent",
    "mu_beta_ce_agent"

]

titles = [

    "Learning Rate",

    "Intercept",

    "Belief × Weather",

    "Certainty × Energy"

]

fig, axes = plt.subplots(

    2,
    2,

    figsize=(14,10)

)

for ax, par, title in zip(

    axes.flatten(),

    group_params,

    titles

):

    emp = (

        idata_emp.posterior[par]

        .mean(("chain","draw"))

        .values

    )

    sim = (

        idata_feature.posterior[par]

        .mean(("chain","draw"))

        .values

    )

    x = np.arange(3)

    width = 0.35

    ax.bar(

        x - width/2,

        emp,

        width,

        label="Empirical"

    )

    ax.bar(

        x + width/2,

        sim,

        width,

        label="Simulation"

    )

    ax.set_title(

        title,

        fontsize=TITLE_SIZE,

        # 

    )

    ax.set_xticks(x)

    ax.set_xticklabels(

        agent_labels,

        fontsize=TICK_SIZE

    )

    ax.tick_params(

        labelsize=TICK_SIZE

    )

axes[0,0].legend(

    fontsize=LEGEND_SIZE,

    frameon=False

)

plt.tight_layout()
plt.show()

# =============================================================================
# FIGURE 3
# POSTERIOR OVERLAP
# =============================================================================

fig, axes = plt.subplots(

    2,
    2,

    figsize=(14,10)

)

for ax, title, emp, sim in zip(

    axes.flatten(),

    [

        "Alpha",

        "Intercept",

        "BW",

        "CE"

    ],

    [

        alpha_emp,

        intercept_emp,

        bw_emp,

        ce_emp

    ],

    [

        alpha_sim_match,

        intercept_sim_match,

        bw_sim_match,

        ce_sim_match

    ]

):

    ax.hist(

        emp,

        bins=20,

        density=True,

        alpha=.6,

        label="Empirical"

    )

    ax.hist(

        sim,

        bins=20,

        density=True,

        alpha=.6,

        label="Simulation"

    )

    ax.set_title(

        title,

        fontsize=TITLE_SIZE,

        

    )

    ax.tick_params(

        labelsize=TICK_SIZE

    )

axes[0,0].legend(

    fontsize=LEGEND_SIZE,

    frameon=False

)

plt.tight_layout()
plt.show()

# # =============================================================================
# # SAVE RECOVERY TABLE
# # =============================================================================

# recovery_df.to_csv(

#     "simulation_recovery_summary.csv",

#     index=False

# )

# print(
#     "\nSaved: simulation_recovery_summary.csv"
# )

# %% NORMALIZED FEATURE COEFFICIENTS
# =============================================================================
# Assumption:
#   Empirical model order  = ["allC", "random", "allD"]
#   Simulation model order = ["allC", "random", "allD"]
#
# Therefore: NO reordering is applied.
#
# Normalization:
#   Weather importance = abs(beta_bw) / (abs(beta_bw) + abs(beta_ce))
#   Energy importance  = abs(beta_ce) / (abs(beta_bw) + abs(beta_ce))
#
# This makes empirical and simulation coefficients comparable despite
# different absolute coefficient scales.
# =============================================================================

import arviz as az
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# LOAD MODELS
# =============================================================================

idata_emp = az.from_netcdf(
    "feature_model_20260614_030136.nc"
)

# idata_feature = az.from_netcdf(
#     "simulationfit_feature_model_20260628_181650.nc"
# )

# =============================================================================
# VERIFIED COMMON ORDER
# =============================================================================

AGENT_ORDER = [
    "allC",
    "random",
    "allD"
]

agent_titles = {
    "allC": "allC",
    "random": "random",
    "allD": "allD"
}

# =============================================================================
# HELPER: EXTRACT GROUP-LEVEL AGENT POSTERIOR
# =============================================================================

def extract_agent_posterior(
    idata,
    var
):

    da = idata.posterior[var]

    agent_dim = [
        d for d in da.dims
        if d not in ["chain", "draw"]
    ][0]

    arr = (
        da
        .stack(sample=("chain", "draw"))
        .transpose(agent_dim, "sample")
        .values
    )

    # shape: agent × posterior_sample
    return arr


# =============================================================================
# NORMALIZED ABSOLUTE FEATURE IMPORTANCE
# =============================================================================

def normalized_feature_importance(
    idata,
    source,
    labels
):

    bw = extract_agent_posterior(
        idata,
        "mu_beta_bw_agent"
    )

    ce = extract_agent_posterior(
        idata,
        "mu_beta_ce_agent"
    )

    if bw.shape[0] != len(labels):

        raise ValueError(
            f"{source}: expected {len(labels)} agents, "
            f"but posterior has {bw.shape[0]}."
        )

    denom = (
        np.abs(bw)
        +
        np.abs(ce)
        +
        1e-12
    )

    weather_norm = (
        np.abs(bw)
        /
        denom
    )

    energy_norm = (
        np.abs(ce)
        /
        denom
    )

    rows = []

    for a, agent in enumerate(labels):

        for feature, arr in [

            ("Weather", weather_norm),
            ("Energy", energy_norm)

        ]:

            x = arr[a]

            hdi = az.hdi(
                x,
                hdi_prob=0.94
            )

            rows.append({

                "source": source,
                "agent": agent,
                "feature": feature,
                "mean": x.mean(),
                "sd": x.std(),
                "hdi_3": hdi[0],
                "hdi_97": hdi[1],
                "q50": np.quantile(x, 0.50)

            })

    return pd.DataFrame(rows)


emp_norm = normalized_feature_importance(
    idata_emp,
    source="Empirical",
    labels=AGENT_ORDER
)

sim_norm = normalized_feature_importance(
    idata_feature,
    source="Simulation",
    labels=AGENT_ORDER
)

norm_summary = pd.concat(
    [
        emp_norm,
        sim_norm
    ],
    ignore_index=True
)

print("\n===================================")
print("NORMALIZED FEATURE IMPORTANCE")
print("===================================")

print(
    norm_summary
    .round(3)
)

# =============================================================================
# OPTIONAL: SIGNED NORMALIZED COEFFICIENTS
# =============================================================================
# Useful as a sanity check because CE can be negative.
# Main figure usually should use absolute importance.
# =============================================================================

def signed_normalized_coefficients(
    idata,
    source,
    labels
):

    bw = extract_agent_posterior(
        idata,
        "mu_beta_bw_agent"
    )

    ce = extract_agent_posterior(
        idata,
        "mu_beta_ce_agent"
    )

    denom = (
        np.abs(bw)
        +
        np.abs(ce)
        +
        1e-12
    )

    weather_signed = (
        bw
        /
        denom
    )

    energy_signed = (
        ce
        /
        denom
    )

    rows = []

    for a, agent in enumerate(labels):

        for feature, arr in [

            ("Weather", weather_signed),
            ("Energy", energy_signed)

        ]:

            x = arr[a]

            hdi = az.hdi(
                x,
                hdi_prob=0.94
            )

            rows.append({

                "source": source,
                "agent": agent,
                "feature": feature,
                "mean": x.mean(),
                "sd": x.std(),
                "hdi_3": hdi[0],
                "hdi_97": hdi[1],
                "p_gt_0": np.mean(x > 0),
                "p_lt_0": np.mean(x < 0)

            })

    return pd.DataFrame(rows)


signed_summary = pd.concat(
    [
        signed_normalized_coefficients(
            idata_emp,
            source="Empirical",
            labels=AGENT_ORDER
        ),
        signed_normalized_coefficients(
            idata_feature,
            source="Simulation",
            labels=AGENT_ORDER
        )
    ],
    ignore_index=True
)

print("\n===================================")
print("SIGNED NORMALIZED COEFFICIENTS")
print("===================================")

print(
    signed_summary
    .round(3)
)

# =============================================================================
# PUBLICATION FIGURE
# =============================================================================

TITLE_SIZE = 24
LABEL_SIZE = 22
TICK_SIZE = 18
LEGEND_SIZE = 18

features = [
    "Weather",
    "Energy"
]

sources = [
    "Empirical",
    "Simulation"
]

source_offsets = {
    "Empirical": -0.18,
    "Simulation": 0.18
}

bar_width = 0.34

x_base = np.arange(
    len(features)
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    sharey=True
)

fig.suptitle(
    "Feature Coefficients of Compressed Features Model\nfit to Simulated and Empirical Data",
    fontsize=26,
    y=1.25
)
for ax, agent in zip(axes, AGENT_ORDER):

    df_agent = signed_summary[
        signed_summary["agent"] == agent
    ].copy()

    for source in sources:

        df_source = (
            df_agent[
                df_agent["source"] == source
            ]
            .set_index("feature")
            .loc[features]
            .reset_index()
        )

        x = (
            x_base
            +
            source_offsets[source]
        )

        y = df_source["mean"].values

        yerr = np.vstack([

            y - df_source["hdi_3"].values,
            df_source["hdi_97"].values - y

        ])

        ax.bar(
            x,
            y,
            width=bar_width,
            label=source,
            alpha=0.85
        )

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="none",
            linewidth=2,
            capsize=5
        )

    ax.set_title(
        agent_titles[agent],
        fontsize=TITLE_SIZE,
        
    )

    ax.set_xticks(
        x_base
    )

    ax.set_xticklabels(
        features,
        fontsize=TICK_SIZE
    )

    ax.set_ylim(
        -1.05,
        1.05
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_SIZE
    )

    ax.tick_params(
        axis="x",
        labelsize=TICK_SIZE
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        alpha=0.25
    )

axes[0].set_ylabel(
    "Normalized\nFeature Importance",
    fontsize=LABEL_SIZE,
    
)

axes[1].set_xlabel(
    "Feature",
    fontsize=LABEL_SIZE,
    
)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=LEGEND_SIZE,
    bbox_to_anchor=(0.5, 1.08)
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)

# plt.savefig(
#     "normalized_feature_importance_empirical_vs_simulation.png",
#     dpi=600,
#     bbox_inches="tight"
# )

# plt.savefig(
#     "normalized_feature_importance_empirical_vs_simulation.svg",
#     bbox_inches="tight"
# )

plt.show()

# %% EMPIRICAL VS SIMULATION NORMALIZED PARAMETER COMPARISON
# =============================================================================
#
# Goal:
# Quantify whether the simulated fitted model reproduces the empirical
# normalized agent-wise feature pattern.
#
# This is NOT pair-level parameter recovery.
# This is pattern-level comparison across agent × feature cells.
#
# =============================================================================

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

# =============================================================================
# SETTINGS
# =============================================================================

AGENT_ORDER = [
    "allC",
    "random",
    "allD"
]

# IMPORTANT:
# Set this correctly according to the actual posterior order.
#
# If posterior order is:
#   0 = allC
#   1 = random
#   2 = allD
#
# use:
ORDER_TO_DISPLAY = [0, 1, 2]

# If posterior order is:
#   0 = allC
#   1 = allD
#   2 = random
#
# use instead:
# ORDER_TO_DISPLAY = [0, 2, 1]

N_DRAWS_COMPARE = 5000
rng = np.random.default_rng(123)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def posterior_samples_agent(idata, var, order):
    """
    Return posterior samples as:
        sample × agent
    """

    x = (
        idata.posterior[var]
        .values
    )

    # chain, draw, agent -> sample, agent
    x = x.reshape(
        x.shape[0] * x.shape[1],
        x.shape[2]
    )

    x = x[:, order]

    return x


def normalize_within_feature(x):
    """
    Normalize across agents within one feature.
    
    For signed effects, normalize by sum of absolute values.
    This preserves signs while putting the feature on a common scale.
    """

    denom = np.sum(
        np.abs(x),
        axis=1,
        keepdims=True
    )

    return x / np.maximum(
        denom,
        1e-12
    )


def sample_rows(x, n, rng):
    idx = rng.choice(
        x.shape[0],
        size=n,
        replace=True
    )

    return x[idx]


# =============================================================================
# EXTRACT POSTERIOR SAMPLES
# =============================================================================

emp_bw = posterior_samples_agent(
    idata_emp,
    "mu_beta_bw_agent",
    ORDER_TO_DISPLAY
)

emp_ce = posterior_samples_agent(
    idata_emp,
    "mu_beta_ce_agent",
    ORDER_TO_DISPLAY
)

sim_bw = posterior_samples_agent(
    idata_feature,
    "mu_beta_bw_agent",
    ORDER_TO_DISPLAY
)

sim_ce = posterior_samples_agent(
    idata_feature,
    "mu_beta_ce_agent",
    ORDER_TO_DISPLAY
)

# sample equal numbers of posterior draws
emp_bw = sample_rows(emp_bw, N_DRAWS_COMPARE, rng)
emp_ce = sample_rows(emp_ce, N_DRAWS_COMPARE, rng)
sim_bw = sample_rows(sim_bw, N_DRAWS_COMPARE, rng)
sim_ce = sample_rows(sim_ce, N_DRAWS_COMPARE, rng)

# =============================================================================
# NORMALIZE ACROSS AGENTS WITHIN FEATURE
# =============================================================================

emp_bw_n = normalize_within_feature(emp_bw)
emp_ce_n = normalize_within_feature(emp_ce)

sim_bw_n = normalize_within_feature(sim_bw)
sim_ce_n = normalize_within_feature(sim_ce)

# =============================================================================
# CELL-WISE DIFFERENCE TESTS
# =============================================================================

rows = []

for feature_name, emp, sim in [

    ("Weather / BW", emp_bw_n, sim_bw_n),
    ("Energy / CE", emp_ce_n, sim_ce_n)

]:

    diff = sim - emp

    for j, agent in enumerate(AGENT_ORDER):

        d = diff[:, j]

        rows.append({

            "feature": feature_name,
            "agent": agent,

            "emp_mean": emp[:, j].mean(),
            "sim_mean": sim[:, j].mean(),

            "mean_diff_sim_minus_emp": d.mean(),
            "hdi_3_diff": np.quantile(d, 0.03),
            "hdi_97_diff": np.quantile(d, 0.97),

            "p_sim_gt_emp": np.mean(d > 0),
            "p_sim_lt_emp": np.mean(d < 0),

            "mean_abs_error": np.mean(np.abs(d)),
            "rmse": np.sqrt(np.mean(d ** 2))

        })

cell_tests = pd.DataFrame(rows)

print("\n" + "=" * 80)
print("CELL-WISE NORMALIZED PARAMETER COMPARISON")
print("=" * 80)
print(cell_tests.round(3))

# =============================================================================
# GLOBAL PATTERN DISTANCE
# =============================================================================
#
# Compare the six plotted bars:
#   3 agents × 2 features
# =============================================================================

emp_pattern = np.concatenate(
    [
        emp_bw_n,
        emp_ce_n
    ],
    axis=1
)

sim_pattern = np.concatenate(
    [
        sim_bw_n,
        sim_ce_n
    ],
    axis=1
)

diff_pattern = sim_pattern - emp_pattern

mae_draw = np.mean(
    np.abs(diff_pattern),
    axis=1
)

rmse_draw = np.sqrt(
    np.mean(
        diff_pattern ** 2,
        axis=1
    )
)

cosine_draw = np.sum(
    emp_pattern * sim_pattern,
    axis=1
) / (
    np.linalg.norm(emp_pattern, axis=1)
    *
    np.linalg.norm(sim_pattern, axis=1)
    +
    1e-12
)

print("\n" + "=" * 80)
print("GLOBAL NORMALIZED PATTERN DISTANCE")
print("=" * 80)

print(
    pd.Series(
        {
            "MAE_mean": mae_draw.mean(),
            "MAE_hdi_3": np.quantile(mae_draw, 0.03),
            "MAE_hdi_97": np.quantile(mae_draw, 0.97),

            "RMSE_mean": rmse_draw.mean(),
            "RMSE_hdi_3": np.quantile(rmse_draw, 0.03),
            "RMSE_hdi_97": np.quantile(rmse_draw, 0.97),

            "CosineSimilarity_mean": cosine_draw.mean(),
            "CosineSimilarity_hdi_3": np.quantile(cosine_draw, 0.03),
            "CosineSimilarity_hdi_97": np.quantile(cosine_draw, 0.97),
        }
    ).round(3)
)

# =============================================================================
# POSTERIOR PATTERN CORRELATION ACROSS THE SIX BARS
# =============================================================================
#
# This is more meaningful than pair-level correlations.
# It asks whether the 6-cell empirical pattern is reproduced.
# =============================================================================

pearson_draw = []
spearman_draw = []

for i in range(N_DRAWS_COMPARE):

    r_p = pearsonr(
        emp_pattern[i],
        sim_pattern[i]
    )[0]

    r_s = spearmanr(
        emp_pattern[i],
        sim_pattern[i]
    )[0]

    pearson_draw.append(r_p)
    spearman_draw.append(r_s)

pearson_draw = np.array(pearson_draw)
spearman_draw = np.array(spearman_draw)

print("\n" + "=" * 80)
print("GLOBAL SIX-CELL PATTERN CORRELATION")
print("=" * 80)

print(
    pd.Series(
        {
            "Pearson_mean": pearson_draw.mean(),
            "Pearson_hdi_3": np.quantile(pearson_draw, 0.03),
            "Pearson_hdi_97": np.quantile(pearson_draw, 0.97),
            "P_Pearson_gt_0": np.mean(pearson_draw > 0),

            "Spearman_mean": spearman_draw.mean(),
            "Spearman_hdi_3": np.quantile(spearman_draw, 0.03),
            "Spearman_hdi_97": np.quantile(spearman_draw, 0.97),
            "P_Spearman_gt_0": np.mean(spearman_draw > 0),
        }
    ).round(3)
)

# =============================================================================
# QUALITATIVE CONTRAST TESTS
# =============================================================================
#
# Define interpretable contrasts that correspond to the visual claim.
# =============================================================================

def contrast_summary(name, emp_contrast, sim_contrast):

    diff = sim_contrast - emp_contrast

    return {
        "contrast": name,

        "emp_mean": emp_contrast.mean(),
        "sim_mean": sim_contrast.mean(),

        "diff_mean": diff.mean(),
        "diff_hdi_3": np.quantile(diff, 0.03),
        "diff_hdi_97": np.quantile(diff, 0.97),

        "p_same_sign": np.mean(
            np.sign(emp_contrast)
            ==
            np.sign(sim_contrast)
        ),

        "p_sim_gt_emp": np.mean(diff > 0),
        "p_sim_lt_emp": np.mean(diff < 0),
    }


# indices
ALLC = AGENT_ORDER.index("allC")
RANDOM = AGENT_ORDER.index("random")
ALLD = AGENT_ORDER.index("allD")

contrast_rows = []

# Weather high for random/allD relative to allC
contrast_rows.append(
    contrast_summary(
        "Weather: random - allC",
        emp_bw_n[:, RANDOM] - emp_bw_n[:, ALLC],
        sim_bw_n[:, RANDOM] - sim_bw_n[:, ALLC]
    )
)

contrast_rows.append(
    contrast_summary(
        "Weather: allD - allC",
        emp_bw_n[:, ALLD] - emp_bw_n[:, ALLC],
        sim_bw_n[:, ALLD] - sim_bw_n[:, ALLC]
    )
)

# Energy more positive in allC than random/allD
contrast_rows.append(
    contrast_summary(
        "Energy: allC - random",
        emp_ce_n[:, ALLC] - emp_ce_n[:, RANDOM],
        sim_ce_n[:, ALLC] - sim_ce_n[:, RANDOM]
    )
)

contrast_rows.append(
    contrast_summary(
        "Energy: allC - allD",
        emp_ce_n[:, ALLC] - emp_ce_n[:, ALLD],
        sim_ce_n[:, ALLC] - sim_ce_n[:, ALLD]
    )
)

# Within-agent weather minus energy
for agent, idx in [
    ("allC", ALLC),
    ("random", RANDOM),
    ("allD", ALLD)
]:

    contrast_rows.append(
        contrast_summary(
            f"Within {agent}: weather - energy",
            emp_bw_n[:, idx] - emp_ce_n[:, idx],
            sim_bw_n[:, idx] - sim_ce_n[:, idx]
        )
    )

contrast_tests = pd.DataFrame(
    contrast_rows
)

print("\n" + "=" * 80)
print("QUALITATIVE CONTRAST TESTS")
print("=" * 80)
print(contrast_tests.round(3))

# %% SIX-CELL EMPIRICAL VS SIMULATION PATTERN
# =============================================================================
#
# Goal:
# Visualize qualitative six-cell pattern correspondence between empirical
# and simulation-derived coefficients:
#
#   allC-weather, random-weather, allD-weather,
#   allC-energy,  random-energy,  allD-energy
#
# Normalization:
# Weather and energy coefficients are normalized jointly within each agent
# and posterior draw while preserving their signs:
#
#   weather_norm = weather / (abs(weather) + abs(energy))
#   energy_norm  = energy  / (abs(weather) + abs(energy))
#
# Therefore, within every posterior draw × agent:
#
#   abs(weather_norm) + abs(energy_norm) = 1
#
# Main figure reports Pearson r and MAE descriptively.
# Spearman and cosine are printed only as diagnostic robustness checks.
#
# Assumptions:
#   emp_bw and emp_ce have shape: posterior draws × agents
#   sim_bw and sim_ce have shape: posterior draws × agents
#   Agent columns are already ordered according to AGENT_ORDER:
#       ["allC", "random", "allD"]
#
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

# =============================================================================
# CHECK REQUIRED VARIABLES
# =============================================================================

required_arrays = {
    "emp_bw": emp_bw,
    "emp_ce": emp_ce,
    "sim_bw": sim_bw,
    "sim_ce": sim_ce
}

for name, array in required_arrays.items():

    array = np.asarray(array)

    if array.ndim != 2:

        raise ValueError(
            f"{name} must have shape posterior_draws × agents, "
            f"but received shape {array.shape}."
        )

    if array.shape[1] != len(AGENT_ORDER):

        raise ValueError(
            f"{name} contains {array.shape[1]} agent columns, "
            f"but AGENT_ORDER contains {len(AGENT_ORDER)} agents."
        )

if emp_bw.shape != emp_ce.shape:

    raise ValueError(
        "Empirical weather and energy arrays must have identical shapes."
    )

if sim_bw.shape != sim_ce.shape:

    raise ValueError(
        "Simulation weather and energy arrays must have identical shapes."
    )

# =============================================================================
# SIGNED NORMALIZATION WITHIN AGENT
# =============================================================================

def signed_normalize_within_agent(
    weather,
    energy
):
    """
    Normalize weather and energy coefficients jointly within each agent
    and posterior draw while preserving their signs.

    Parameters
    ----------
    weather : np.ndarray
        Shape: posterior draws × agents.

    energy : np.ndarray
        Shape: posterior draws × agents.

    Returns
    -------
    weather_norm : np.ndarray
        Signed normalized weather coefficients.

    energy_norm : np.ndarray
        Signed normalized energy coefficients.

    Notes
    -----
    For each posterior draw × agent:

        abs(weather_norm) + abs(energy_norm) = 1
    """

    weather = np.asarray(
        weather,
        dtype=float
    )

    energy = np.asarray(
        energy,
        dtype=float
    )

    if weather.shape != energy.shape:

        raise ValueError(
            "Weather and energy arrays must have identical shapes."
        )

    denominator = (
        np.abs(weather)
        +
        np.abs(energy)
    )

    denominator = np.maximum(
        denominator,
        1e-12
    )

    weather_norm = (
        weather
        /
        denominator
    )

    energy_norm = (
        energy
        /
        denominator
    )

    return weather_norm, energy_norm


emp_bw_n, emp_ce_n = signed_normalize_within_agent(
    emp_bw,
    emp_ce
)

sim_bw_n, sim_ce_n = signed_normalize_within_agent(
    sim_bw,
    sim_ce
)

# =============================================================================
# STRICT NORMALIZATION CHECK
# =============================================================================

emp_norm_sum = (
    np.abs(emp_bw_n)
    +
    np.abs(emp_ce_n)
)

sim_norm_sum = (
    np.abs(sim_bw_n)
    +
    np.abs(sim_ce_n)
)

if not np.allclose(
    emp_norm_sum,
    1.0,
    atol=1e-8
):

    raise RuntimeError(
        "Empirical within-agent normalization failed."
    )

if not np.allclose(
    sim_norm_sum,
    1.0,
    atol=1e-8
):

    raise RuntimeError(
        "Simulation within-agent normalization failed."
    )

# =============================================================================
# PUBLICATION SETTINGS
# =============================================================================

plt.rcParams.update({

    # Font
    "font.family": "DejaVu Sans",
    "font.size": 18,

    # Math text
    "mathtext.default": "it",

    # Axes
    "axes.linewidth": 1.8,
    "axes.labelsize": 22,
    "axes.titlesize": 24,

    # Ticks
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "xtick.major.size": 6,
    "ytick.major.size": 6,

    # Legend
    "legend.fontsize": 17,
    "legend.frameon": False,

    # Save quality
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "savefig.bbox": "tight"

})

TITLE_SIZE = 24
LABEL_SIZE = 22
TICK_SIZE = 18
ANNOT_SIZE = 15
LEGEND_SIZE = 17

POINT_SIZE = 150
LINEWIDTH = 2.3

# Compact plotting region relative to text
FIGSIZE = (7.3, 7)

# =============================================================================
# POSTERIOR-MEAN SIX-CELL PATTERN
# =============================================================================
#
# Important:
# The coefficients were normalized within each posterior draw first.
# Posterior means are computed only after normalization.
# =============================================================================

emp_bw_mean = emp_bw_n.mean(
    axis=0
)

emp_ce_mean = emp_ce_n.mean(
    axis=0
)

sim_bw_mean = sim_bw_n.mean(
    axis=0
)

sim_ce_mean = sim_ce_n.mean(
    axis=0
)

six_cell_df = pd.DataFrame({

    "agent": (
        AGENT_ORDER
        +
        AGENT_ORDER
    ),

    "feature": (
        ["Weather"] * len(AGENT_ORDER)
        +
        ["Energy"] * len(AGENT_ORDER)
    ),

    "empirical": np.concatenate(
        [
            emp_bw_mean,
            emp_ce_mean
        ]
    ),

    "simulation": np.concatenate(
        [
            sim_bw_mean,
            sim_ce_mean
        ]
    )

})

six_cell_df["cell"] = (
    six_cell_df["agent"]
    +
    " / "
    +
    six_cell_df["feature"]
)

# =============================================================================
# GLOBAL SIX-CELL PATTERN STATISTICS
# =============================================================================
#
# Statistics are computed across the six posterior-mean matched cells.
# They are descriptive because n = 6 cells.
# =============================================================================

empirical_pattern = (
    six_cell_df["empirical"]
    .to_numpy()
)

simulation_pattern = (
    six_cell_df["simulation"]
    .to_numpy()
)

r_pearson, p_pearson = pearsonr(
    empirical_pattern,
    simulation_pattern
)

r_spearman, p_spearman = spearmanr(
    empirical_pattern,
    simulation_pattern
)

cosine_denominator = (
    np.linalg.norm(empirical_pattern)
    *
    np.linalg.norm(simulation_pattern)
)

cosine_similarity = (
    np.dot(
        empirical_pattern,
        simulation_pattern
    )
    /
    max(
        cosine_denominator,
        1e-12
    )
)

cell_errors = (
    simulation_pattern
    -
    empirical_pattern
)

mae = np.mean(
    np.abs(
        cell_errors
    )
)

rmse = np.sqrt(
    np.mean(
        cell_errors ** 2
    )
)

# =============================================================================
# PRINT DIAGNOSTICS
# =============================================================================

print("\n" + "=" * 80)
print("SIGNED WITHIN-AGENT NORMALIZED SIX-CELL PATTERN")
print("=" * 80)

print(
    six_cell_df[
        [
            "agent",
            "feature",
            "empirical",
            "simulation"
        ]
    ]
    .round(3)
    .to_string(index=False)
)

print("\nNormalization check:")
print(
    "Empirical mean |weather| + |energy| by agent:"
)

print(
    pd.Series(
        (
            np.abs(emp_bw_n)
            +
            np.abs(emp_ce_n)
        ).mean(axis=0),
        index=AGENT_ORDER
    )
    .round(6)
    .to_string()
)

print(
    "\nSimulation mean |weather| + |energy| by agent:"
)

print(
    pd.Series(
        (
            np.abs(sim_bw_n)
            +
            np.abs(sim_ce_n)
        ).mean(axis=0),
        index=AGENT_ORDER
    )
    .round(6)
    .to_string()
)

print("\nPattern statistics:")
print(f"Pearson r:          {r_pearson:.3f}")
print(f"Pearson p:          {p_pearson:.3f}")
print(f"Spearman rho:       {r_spearman:.3f}")
print(f"Spearman p:         {p_spearman:.3f}")
print(f"Cosine similarity:  {cosine_similarity:.3f}")
print(f"MAE:                {mae:.3f}")
print(f"RMSE:               {rmse:.3f}")

# =============================================================================
# FIGURE
# =============================================================================

fig, ax = plt.subplots(
    figsize=FIGSIZE
)

# ----------------------------------------------------------
# Feature-specific markers
# ----------------------------------------------------------

feature_markers = {
    "Weather": "o",
    "Energy": "s"
}

for feature in [
    "Weather",
    "Energy"
]:

    tmp = six_cell_df[
        six_cell_df["feature"] == feature
    ]

    ax.scatter(
        tmp["empirical"],
        tmp["simulation"],
        s=POINT_SIZE,
        marker=feature_markers[feature],
        alpha=0.90,
        label=feature,
        edgecolor="black",
        linewidth=1.3,
        zorder=3
    )

# ----------------------------------------------------------
# Cell labels
# ----------------------------------------------------------
# Convention:
#   Weather dots   -> labels below points
#   Energy squares -> labels above points
# ----------------------------------------------------------

label_offsets = {

    "allC / Weather": (8, 0),
    "random / Weather": (8, 0),
    "allD / Weather": (8, 0),

    "allC / Energy": (8, 0),
    "random / Energy": (8, 0),
    "allD / Energy": (8, 0)

}

label_vertical_alignment = {
    "Weather": "center",
    "Energy": "center"
}

for _, row in six_cell_df.iterrows():

    dx, dy = label_offsets.get(
        row["cell"],
        (8, 8)
    )

    ax.annotate(
        row["cell"],
        xy=(
            row["empirical"],
            row["simulation"]
        ),
        xytext=(
            dx,
            dy
        ),
        textcoords="offset points",
        fontsize=ANNOT_SIZE,
        fontweight="normal",
        ha="left",
        va=label_vertical_alignment[
            row["feature"]
        ],
        zorder=4
    )

# ----------------------------------------------------------
# Identity line and zero-reference lines
# ----------------------------------------------------------

global_min = min(
    six_cell_df["empirical"].min(),
    six_cell_df["simulation"].min()
)

global_max = max(
    six_cell_df["empirical"].max(),
    six_cell_df["simulation"].max()
)

data_range = (
    global_max
    -
    global_min
)

padding = max(
    0.08,
    data_range * 0.10
)

lims = [
    global_min - padding,
    global_max + padding
]

ax.plot(
    lims,
    lims,
    linestyle="--",
    linewidth=LINEWIDTH,
    color="black",
    alpha=0.65,
    label="Perfect match",
    zorder=2
)

ax.axhline(
    0,
    linewidth=1.2,
    color="black",
    alpha=0.35,
    zorder=1
)

ax.axvline(
    0,
    linewidth=1.2,
    color="black",
    alpha=0.35,
    zorder=1
)

ax.set_xlim(
    lims
)

ax.set_ylim(
    lims
)

# Equal scaling keeps the identity line visually meaningful
ax.set_aspect(
    "equal",
    adjustable="box"
)

# ----------------------------------------------------------
# Axis labels
# ----------------------------------------------------------

ax.set_xlabel(
    "Empirical signed\nnormalized coefficient",
    fontsize=LABEL_SIZE,
    labelpad=12
)

ax.set_ylabel(
    "Simulated signed\nnormalized coefficient",
    fontsize=LABEL_SIZE,
    labelpad=12
)

# ----------------------------------------------------------
# Descriptive title
# ----------------------------------------------------------
# p is intentionally omitted because the comparison contains
# only six aggregated cells.
# ----------------------------------------------------------

ax.set_title(
    (
        "Pattern Correspondence\n"
        f"Pearson $r$ = {r_pearson:.2f}, "
        f"MAE = {mae:.2f}"
    ),
    fontsize=TITLE_SIZE,
    pad=18
)

# ----------------------------------------------------------
# Ticks, legend, and grid
# ----------------------------------------------------------

ax.tick_params(
    axis="both",
    labelsize=TICK_SIZE,
    width=1.6,
    length=6
)

ax.legend(
    fontsize=LEGEND_SIZE,
    loc="upper left",
    bbox_to_anchor=(0.02, 0.98),
    borderaxespad=0.0,
    handletextpad=0.5
)

ax.grid(
    alpha=0.25,
    linewidth=1.0
)

# Remove top/right spines for a cleaner publication appearance
ax.spines["top"].set_visible(
    False
)

ax.spines["right"].set_visible(
    False
)

ax.spines["left"].set_linewidth(
    1.8
)

ax.spines["bottom"].set_linewidth(
    1.8
)

plt.tight_layout()

# Optional high-resolution export
# plt.savefig(
#     "six_cell_signed_within_agent_pattern_recovery.pdf"
# )
#
# plt.savefig(
#     "six_cell_signed_within_agent_pattern_recovery.png",
#     dpi=600
# )

plt.show()