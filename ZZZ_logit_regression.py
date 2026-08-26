# %% System Requirements
"""=== General setting ===
    - System requirements check
    - GPU detection and configuration
    - Random seed
    - CPU optimization
    - Path configuration"""
# =============================================================================
# CRITICAL: Setup environment BEFORE any imports that might use PyTensor
import sys
import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


# Debug flag - set before any configuration
skip_optimize = False  # Set to True when debugging

# Set the random seed for reproducibility
RANDOM_SEED = 42
os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)

# Check GPU availability using subprocess BEFORE importing PyTensor
import subprocess
gpu_available = False

try:
    # Check if GPU is available
    gpu_info = subprocess.check_output("nvidia-smi", shell=True, stderr=subprocess.DEVNULL).decode()
    print("\n=== GPU Found! Configuring PyTensor to use GPU ===")
    
    # Configure PyTensor via environment variables - UPDATED CONFIGURATION
    optimizer = "fast_compile" if skip_optimize else "fast_run"
    os.environ["PYTENSOR_FLAGS"] = f"floatX=float64,optimizer={optimizer},allow_gc=True,exception_verbosity=high"
    os.environ["PYTENSOR_DEVICE"] = "cuda"  # New way to specify device
    gpu_available = True
    
    # Display GPU info
    print("\nGPU Information:")
    for line in gpu_info.split('\n')[:10]:
        if line.strip():
            print(f"  {line}")
except (subprocess.SubprocessError, FileNotFoundError) as e:
    print(f"\n=== No GPU detected or nvidia-smi failed: {e} ===")
    # CPU configuration
    optimizer = "fast_compile" if skip_optimize else "fast_run"
    os.environ["PYTENSOR_FLAGS"] = (
        "floatX=float64,"
        "optimizer=fast_compile,"
        "device=cpu,"
        # "cxx=,"                 # ← empty cxx disables C compilation
        "exception_verbosity=high"
    )
    os.environ["PYTENSOR_DEVICE"] = "cpu"  # Explicitly set CPU device

# NOW explicitly import and configure PyTensor
try:
    import pytensor
    # Double-check configuration directly
    if gpu_available:
        # Try to force configuration directly
        try:
            # Don't set device directly - it uses the environment variable now
            pytensor.config.floatX = "float64" 
            print("PyTensor configuration applied successfully.")
        except Exception as e:
            print(f"Note: Could not modify PyTensor config directly: {e}")
            print("This is normal if PyTensor was already initialized.")
    
    # Verify current configuration
    print("\n=== PyTensor Configuration ===")
    print(f"Device: {pytensor.config.device}")
    print(f"floatX: {pytensor.config.floatX}")
    print(f"Optimizer: {pytensor.config.optimizer}")
    print(f"Allow garbage collection: {pytensor.config.allow_gc}")
    
    # Confirm if GPU is actually being used
    if pytensor.config.device == "cuda":
        print("\n✓ SUCCESS: PyTensor is using GPU")
        gpu_available = True
    else:
        print("\n✗ WARNING: PyTensor is NOT using GPU despite configuration attempt")
        gpu_available = False
except ImportError as e:
    print(f"\nError: Could not import PyTensor: {e}")

# NOW import other libraries
import random
import numpy as np

# Set seeds after imports
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Get working directory
path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)
print(f"Working directory: {path}")
print(f"Python version: {sys.version}")

# ===== CPU Optimization =====
# Configure environment for optimal CPU performance
cpu_count = os.cpu_count()
print(f"\n=== CPU Configuration (detected {cpu_count} cores) ===")

# Set number of threads for various libraries
thread_count = max(1, cpu_count - 6)
thread_config = {
    'MKL_THREADING_LAYER': 'GNU',
    'MKL_NUM_THREADS': str(thread_count),
    'OPENBLAS_NUM_THREADS': str(thread_count),
    'OMP_NUM_THREADS': str(1),
    'NUMEXPR_NUM_THREADS': str(thread_count),
}

for var, value in thread_config.items():
    os.environ[var] = value
    print(f"{var}: {value}")

# ===== Package Requirements Check =====
required_packages = {
    'pickle': 'Data serialization',
    'pymc': 'PyMC for Bayesian modeling',
    'arviz': 'ArviZ for Bayesian analysis visualization',
    'pandas': 'Data manipulation',
    'matplotlib': 'Plotting',
    'seaborn': 'Statistical visualization',
    'scipy': 'Scientific computing',
    'pymc_extras': 'PyMC extras features (optional)'
}

missing_packages = []
package_versions = {}

for package, description in required_packages.items():
    try:
        module = __import__(package)
        package_versions[package] = getattr(module, '__version__', 'unknown')
    except ImportError:
        missing_packages.append(f"{package} ({description})")

if missing_packages:
    print("\nWARNING: The following required packages are missing:")
    for pkg in missing_packages:
        print(f"  - {pkg}")
    print("\nPlease install them using:")
    print("  pip install " + " ".join([pkg.split()[0] for pkg in missing_packages]))
    print("or")
    print("  conda install -c conda-forge " + " ".join([pkg.split()[0] for pkg in missing_packages]))

# Add manually imported packages to versions
package_versions['pytensor'] = getattr(pytensor, '__version__', 'unknown')
package_versions['numpy'] = np.__version__
package_versions['random'] = 'built-in'

print("\n=== Package Versions ===")
for pkg, ver in package_versions.items():
    print(f"{pkg}: {ver}")

print("\n=== System Configuration Complete ===\n")


# %% Get Data
"""=== Load empirical data ==="""
# =============================================================================
import pandas as pd
from strat_1_extract_data import dat_REV

# dat_REV = dat_REV[dat_REV['current_energy_agent'] != 0]

# Convert subj_nr to categorical codes 1-28
dat_REV['subj_id'] = pd.Categorical(dat_REV['subj_nr'])
dat_REV['subj_id'] = dat_REV['subj_id'].cat.codes

dat_REV['reward'] = [0 if dat_REV['new_state_participant'].iloc[i] > 0 else -1 for i in range(len(dat_REV))]
dat_REV["success"] = (dat_REV["reward"] == 0).astype(int)
dat_REV['q_vals'] = dat_REV['OP_V']
dat_REV = dat_REV.sort_index()

# %% MDP Data
"""=== Compute pure MDP Q-values ==="""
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

    return q_table_pure, trans_mat_pure

# %% Prep Data
""" Prepare data for parametric belief update model """
# =============================================================================
import numpy as np
import pandas as pd

def zscore(x):
    return (x - x.mean()) / x.std()

# === DEBUG: restrict number of subjects (set to None for full data) ===
N_SUBJECTS = 33   # e.g. 5 for debugging, or None for all

# === Get MDP Q-table ===
mdp_q_table, _ = pure_MDP()   # shape: (9, 2, 4, 4)

# Ensure ordering
dat_REV = dat_REV.sort_values(["subj_id", "agent_type", "forest_nr", "current_day"])

def _to_weather_good(series):
    s = series.copy()

    if pd.api.types.is_numeric_dtype(s):
        vals = pd.Series(s).dropna().unique()
        if len(vals) == 0:
            return pd.Series(np.nan, index=s.index)
        if set(vals).issubset({0, 1}):
            return s.astype("Int64")
        if len(vals) == 2:
            low, high = sorted(vals)
            return s.map({low: 0, high: 1}).astype("Int64")
        raise ValueError(f"Weather must be binary; found values: {sorted(vals)}")

    s_str = s.astype(str).str.strip().str.lower()
    weather_map = {
        "good": 1,
        "bad": 0,
        "sunny": 1,
        "rainy": 0,
        "1": 1,
        "0": 0,
    }
    mapped = s_str.map(weather_map)
    if mapped.isna().any():
        unknown_vals = sorted(pd.Series(s_str[mapped.isna()]).unique())
        raise ValueError(f"Unrecognized weather labels (expected good/bad): {unknown_vals}")
    return mapped.astype("Int64")

# =====================================================
# 1. Compute state_self
# =====================================================
dat_REV["current_energy_participant"] = pd.to_numeric(dat_REV["current_energy_participant"], errors="coerce")
dat_REV["current_energy_agent"] = pd.to_numeric(dat_REV["current_energy_agent"], errors="coerce")
dat_REV["current_day"] = pd.to_numeric(dat_REV["current_day"], errors="coerce")

dat_REV["state_self"] = (
    dat_REV["current_energy_participant"].astype(int) * 3 +
    dat_REV["current_energy_agent"].astype(int)
).astype(int)

print("state_self min/max:", dat_REV["state_self"].min(), dat_REV["state_self"].max())

# =====================================================
# 2. Day index and weather index normalization
# =====================================================
dat_REV["weather_type"] = _to_weather_good(dat_REV["weather_type"]).astype(int)
dat_REV["weather_good"] = dat_REV["weather_type"].astype("float32")
dat_REV["day_idx"] = (dat_REV["current_day"].astype(int) - 1).clip(0, 2)

print("weather_type unique:", sorted(dat_REV["weather_type"].unique()))
print("day_idx unique:", sorted(dat_REV["day_idx"].unique()))

# =====================================================
# 3. Agent type mapping → agent_id ∈ {0,1,2}
# =====================================================
agent_map = {"allC": 0, "rand": 1, "allD": 2}
dat_REV["agent_id"] = dat_REV["agent_type"].map(agent_map).astype(int)

# =====================================================
# 4. Extract MDP Q-values
# =====================================================
def extract_mdp_q(row):
    s = int(row["state_self"])
    w = int(row["weather_type"])
    d = int(row["day_idx"])

    # safety checks
    if not (0 <= s < mdp_q_table.shape[0]):
        return np.array([np.nan]*4, dtype="float32")
    if not (0 <= w < mdp_q_table.shape[1]):
        return np.array([np.nan]*4, dtype="float32")
    if not (0 <= d < mdp_q_table.shape[2]):
        return np.array([np.nan]*4, dtype="float32")

    return mdp_q_table[s, w, d].astype("float32")

qvals = np.stack(dat_REV.apply(extract_mdp_q, axis=1))

dat_REV["R"]    = qvals[:,0]
dat_REV["S"]    = qvals[:,1]
dat_REV["Tpay"] = qvals[:,2]
dat_REV["P"]    = qvals[:,3]

# =====================================================
# 5A. Optionally restrict to a subset of subjects
# =====================================================
all_subjects = sorted(dat_REV["subj_id"].unique())

if N_SUBJECTS is not None:
    keep_subjects = all_subjects[:N_SUBJECTS]
    dat_REV = dat_REV[dat_REV["subj_id"].isin(keep_subjects)].copy()
    print(f"Restricting to {len(keep_subjects)} subjects:", keep_subjects)
else:
    keep_subjects = all_subjects
    print("Using all subjects:", keep_subjects)

# =====================================================
# 5. Compute minimal length across SUBJECT–AGENT sequences
# =====================================================
lens_sa = (
    dat_REV
    .groupby(["subj_id", "agent_id"], sort=True)
    .size()
    .reset_index(name="T")
)

# Only keep sequences with at least 1 trial
lens_sa = lens_sa[lens_sa["T"] > 0].reset_index(drop=True)

n_seq = len(lens_sa)
T_min = int(lens_sa["T"].min())

print(f"\nFound {n_seq} (subject, agent) sequences.")
# print(f"Minimal length across subject–agent sequences: T_min = {T_min}")

# =====================================================
# 6. Optional: Build CROPPED subject sequences if needed
# =====================================================
subjects = sorted(dat_REV["subj_id"].unique())
subj_data = []

for s in subjects:
    df_s_full = dat_REV[dat_REV["subj_id"] == s].copy()

    # Ensure consistent order within subject–agent: forest_nr, current_day
    df_s_full = df_s_full.sort_values(
        ["agent_id", "forest_nr", "current_day"]
    ).reset_index(drop=True)

    # Collect cropped blocks for each agent this subject actually saw
    sa_blocks = []
    for a_id in sorted(df_s_full["agent_id"].unique()):
        df_sa = (
            df_s_full[df_s_full["agent_id"] == a_id]
            .sort_values(["forest_nr", "current_day"])
            .reset_index(drop=True)
        )

        # Crop this subject–agent block to T_min
        # df_sa = df_sa.iloc[:T_min].copy()

        # Defensive check (should not happen because we used global T_min)
        if len(df_sa) < T_min:
            print(f"[WARN] subj {s}, agent {a_id} has < T_min trials; skipping this pair.")
            continue

        sa_blocks.append(df_sa)

    # If subject has no valid blocks after cropping, skip
    if len(sa_blocks) == 0:
        print(f"[WARN] subj {s} has no valid (subj,agent) blocks after cropping; skipping.")
        continue

    # Concatenate all cropped subject–agent blocks for this subject
    df_s_cropped = pd.concat(sa_blocks, axis=0).reset_index(drop=True)

    subj_data.append(
        dict(
            opp_action  = df_s_cropped["agent_forages"].to_numpy().astype("int32"),
            part_action = df_s_cropped["participant_forages"].to_numpy().astype("int32"),
            agent_id    = df_s_cropped["agent_id"].to_numpy().astype("int32"),

            success = df_s_cropped["success"].to_numpy().astype("int8"),

            R    = df_s_cropped["R"].to_numpy().astype("float32"),
            S    = df_s_cropped["S"].to_numpy().astype("float32"),
            Tpay = df_s_cropped["Tpay"].to_numpy().astype("float32"),
            P    = df_s_cropped["P"].to_numpy().astype("float32"),
        )
    )

# print("\nPrepared CROPPED subj_data for", len(subj_data), "subjects.")
# print("Each subject–agent block inside subj_data is length T_min =", T_min)

# ------------------------------------------------------------
# 7. CLEAN DATA PREPARATION
# ------------------------------------------------------------
df = dat_REV.copy()

required_cols = [
    "subj_id",
    "agent_id",
    "participant_forages",
    "OP_V",
    "weather_type",
    "current_day",
    "current_energy_participant",
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise RuntimeError(f"Missing required columns: {missing}")

df = df.dropna(subset=required_cols).reset_index(drop=True)

# Encode indices
df["subj_idx"] = df["subj_id"].astype("category").cat.codes.astype("int32")
df["agent_idx"] = df["agent_id"].astype("category").cat.codes.astype("int32")

n_subj = df["subj_idx"].nunique()
n_agents = df["agent_idx"].nunique()

# ------------------------------------------------------------
# 8. SORT DATA FRAME
# ------------------------------------------------------------
df = df.sort_values(["subj_id", "agent_id", "current_day"]).reset_index(drop=True)

# df["is_block_start"] = (
#     df.groupby(["subj_id", "agent_id"])
#       .cumcount()
#       .eq(0)
#       .astype("int8")
# )

# n_excl = int(df["is_block_start"].sum())
df_cmp = df.copy().reset_index(drop=True)

print(f"✓ Subjects: {n_subj}, Agents: {n_agents}")
# print(f"✓ Excluded {n_excl} subject–agent initialization trials")
print(f"✓ Remaining observations: {len(df_cmp)}")

# %%
# %% SINGLE MODEL COMPARISON (NUTS, CLEAN, VALID)
""" Model Comoparison between belief, OP and weather """
# ======================================
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication style
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 2,
    "lines.markersize": 6,
})

# ------------------------------------------------------------
# 1. EXTRACT ARRAYS
# ------------------------------------------------------------
df = df_cmp
y = df["participant_forages"].astype("int8").values
subj_idx = df_cmp["subj_idx"].values
agent_idx = df_cmp["agent_idx"].values

# Optimal policy predictor
x_op = df_cmp["OP_V"].astype("float32").values
x_op = (x_op - x_op.mean()) / x_op.std()

# Weather (dummy coded: 0=bad, 1=good)
df = df_cmp
x_weather = df["weather_type"].astype("float32").values
W = x_weather[:, None]

# ------------------------------------------------------------
# 2. MODEL DEFINITIONS (STANDARDIZED NUTS)
# ------------------------------------------------------------

NUTS_DRAWS = 1000
NUTS_TUNE = 1000
NUTS_CHAINS = 4
NUTS_CORES = 4
NUTS_TARGET_ACCEPT = 0.9


def sample_standardized_nuts(model=None, idata_kwargs=None):
    """Publication-standardized NUTS sampling used across all model fits."""
    kwargs = {"log_likelihood": True} if idata_kwargs is None else idata_kwargs
    return pm.sample(
        draws=NUTS_DRAWS,
        tune=NUTS_TUNE,
        chains=NUTS_CHAINS,
        cores=min(NUTS_CORES, NUTS_CHAINS),
        target_accept=NUTS_TARGET_ACCEPT,
        init="jitter+adapt_diag",
        random_seed=RANDOM_SEED,
        return_inferencedata=True,
        idata_kwargs=kwargs,
        progressbar=True,
    )

# Utility: robust conversion of a trace / sample object to InferenceData
def _to_inference_data(trace, model=None, posterior_predictive=None):
    """
    Try multiple ways to produce an arviz.InferenceData object.
    Accept optional posterior_predictive to help attaching log_likelihood.
    """
    idata = None
    # Preferred: pymc's helper (allow passing posterior_predictive)
    try:
        idata = pm.to_inference_data(trace, model=model, posterior_predictive=posterior_predictive)
        return idata
    except Exception:
        pass
    # Try arviz helpers / fallbacks
    try:
        if isinstance(trace, dict):
            idata = az.from_dict(trace)
            return idata
    except Exception:
        pass
    try:
        # older helper
        idata = az.from_pymc(trace, model=model)
        return idata
    except Exception:
        pass
    # If trace already looks like InferenceData
    if hasattr(trace, "posterior") or hasattr(trace, "posterior_predictive"):
        return trace
    # final fallback
    return None


def _ensure_log_likelihood(idata, model, var_name="y"):
    """
    Ensure idata contains log_likelihood for variable var_name.
    Try pm.compute_log_likelihood and, as fallback, attach log_likelihood computed
    from posterior_predictive when possible.
    """
    try:
        # If log_likelihood already present, nothing to do
        if hasattr(idata, "log_likelihood") and var_name in idata.log_likelihood:
            return idata
    except Exception:
        pass

    try:
        idata = pm.compute_log_likelihood(idata, model=model)
        return idata
    except Exception:
        # fallback: attempt to create log_likelihood from posterior_predictive if present
        try:
            if hasattr(idata, "posterior_predictive") and var_name in idata.posterior_predictive:
                # compute log-likelihood manually: for bernoulli, use pm.logp with data replaced by posterior_predictive
                # This is a best-effort fallback and may be approximate.
                ppc = idata.posterior_predictive[var_name].values
                # ppc shape likely (chain, draw, n_obs) or (samples, n_obs)
                # convert to (samples, n_obs)
                if ppc.ndim == 3 and "chain" in idata.posterior_predictive[var_name].dims:
                    s = ppc.shape
                    ppc = ppc.reshape(s[0] * s[1], s[2])
                elif ppc.ndim == 2:
                    pass
                else:
                    # unexpected shape; give up
                    return idata
                # observed data
                obs = model.observed_RVs[0].observations
                obs_arr = np.asarray(obs)
                # compute log p for each sample and observation (Bernoulli)
                # clip probabilities to avoid log(0)
                ppc = np.clip(ppc, 1e-9, 1 - 1e-9)
                logp = obs_arr[None, :] * np.log(ppc) + (1 - obs_arr[None, :]) * np.log(1 - ppc)
                # average over samples to create a pseudo log_likelihood array (samples, n_obs)
                # reshape into an xarray and attach as idata.log_likelihood if possible
                try:
                    import xarray as xr
                    ll_da = xr.DataArray(logp, dims=("sample", "obs"))
                    # attach under idata.log_likelihood if possible
                    idata.add_groups({"log_likelihood": {"y": ll_da}})
                    return idata
                except Exception:
                    return idata
        except Exception:
            return idata
    return idata


# ---- Model 1: Optimal Policy ----
def fit_op_model():
    with pm.Model(name="OP_model") as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)
        beta = pm.Normal("beta", 0.0, 1.0)

        logits = a_s[subj_idx] + beta * x_op
        pm.Bernoulli("y", logit_p=logits, observed=y)

        idata = sample_standardized_nuts(model=model)

        # try to produce posterior predictive, attach it and compute log_likelihood
        try:
            ppc = pm.sample_posterior_predictive(idata, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(idata, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert OP_model trace to InferenceData")

        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata

# # ---- Model X: Belief-Conditioned Optimal Planner ----
# def fit_belief_conditioned_op_model():
#     """
#     Rational planner under SUBJECTIVE belief.
#     Uses belief-weighted ΔQ as predictor.
#     """

#     # ------------------------------------------------------------
#     # 1. Extract posterior mean belief per subj × agent
#     # ------------------------------------------------------------
#     post = idata_belief.posterior
#     belief_sa = post["Belief_RE_model::belief_sa"].values
#     belief_mean = belief_sa.mean(axis=(0, 1))  # (subj, agent)

#     # ------------------------------------------------------------
#     # 2. Compute belief-weighted ΔQ for each observation
#     # ------------------------------------------------------------
#     Y, _ = pure_MDP()

#     # Extract decision days only
#     days = [0, 1, 2]
#     Q = Y[:, :, days, :]

#     iR, iS, iT, iP = 0, 1, 2, 3

#     delta_list = []

#     for row in df_cmp.itertuples():
#         s = row.state_self
#         w = row.weather_type
#         d = row.day_idx
#         subj = row.subj_idx
#         agent = row.agent_idx

#         b = belief_mean[subj, agent]

#         Q_R = Q[s, w, d, iR]
#         Q_S = Q[s, w, d, iS]
#         Q_T = Q[s, w, d, iT]
#         Q_P = Q[s, w, d, iP]

#         Q_coop = b * Q_R + (1 - b) * Q_S
#         Q_def  = b * Q_T + (1 - b) * Q_P

#         delta_list.append(Q_coop - Q_def)

#     x_belief_op = np.array(delta_list, dtype="float32")
#     x_belief_op = (x_belief_op - x_belief_op.mean()) / x_belief_op.std()

#     # ------------------------------------------------------------
#     # 3. Fit hierarchical logistic model
#     # ------------------------------------------------------------
#     with pm.Model(name="Belief_Conditioned_OP") as model:

#         a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)
#         beta = pm.Normal("beta", 0.0, 1.0)

#         logits = a_s[subj_idx] + beta * x_belief_op
#         pm.Bernoulli("y", logit_p=logits, observed=y)

#         approx = pm.fit(n=25000, method="advi", progressbar=True)
#         trace = approx.sample(1000)

#         try:
#             ppc = pm.sample_posterior_predictive(trace, model=model, var_names=["y"], progressbar=False)
#         except Exception:
#             ppc = None

#         idata = pm.to_inference_data(trace, model=model, posterior_predictive=ppc)
#         idata = pm.compute_log_likelihood(idata, model=model)

#     return idata

# ---- Model 2: Weather heuristic ----
def fit_weather_model():
    with pm.Model(name="Weather_model") as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)
        beta = pm.Normal("beta", 0.0, 1.0, shape=W.shape[1])

        logits = a_s[subj_idx] + pt.dot(W, beta)
        pm.Bernoulli("y", logit_p=logits, observed=y)

        idata = sample_standardized_nuts(model=model)

        try:
            ppc = pm.sample_posterior_predictive(idata, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(idata, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert Weather_model trace to InferenceData")

        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata

# ---- Model 3: Energy state (numerical) ----
def fit_energy_model():
    # Numeric energy predictor
    x_energy = df_cmp["current_energy_participant"].astype("float32").values
    x_energy = (x_energy - x_energy.mean()) / x_energy.std()
    
    with pm.Model(name="Energy_model") as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)
        beta = pm.Normal("beta", 0.0, 1.0)

        logits = a_s[subj_idx] + beta * x_energy
        pm.Bernoulli("y", logit_p=logits, observed=y)

        idata = sample_standardized_nuts(model=model)

        try:
            ppc = pm.sample_posterior_predictive(idata, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(idata, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert Energy_model trace to InferenceData")

        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata

# ---- Model 3b: Other-player energy state (numerical) ----
def fit_other_energy_model():
    if "current_energy_agent" not in df_cmp.columns:
        raise RuntimeError("Missing `current_energy_agent` column for other-player energy model.")

    x_energy_other = df_cmp["current_energy_agent"].astype("float32").values
    x_energy_other = (x_energy_other - x_energy_other.mean()) / x_energy_other.std()

    with pm.Model(name="Other_Energy_model") as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)
        beta = pm.Normal("beta", 0.0, 1.0)

        logits = a_s[subj_idx] + beta * x_energy_other
        pm.Bernoulli("y", logit_p=logits, observed=y)

        idata = sample_standardized_nuts(model=model)

        try:
            ppc = pm.sample_posterior_predictive(idata, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(idata, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert Other_Energy_model trace to InferenceData")

        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata

# ---- Model 4: Day number (numerical) ----
def fit_day_model():
    # Standardize day index
    df = df_cmp
    x_day = zscore(df["day_idx"].values)
    
    with pm.Model(name="Day_model") as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)
        beta = pm.Normal("beta", 0.0, 1.0)

        logits = a_s[subj_idx] + beta * x_day
        pm.Bernoulli("y", logit_p=logits, observed=y)

        idata = sample_standardized_nuts(model=model)

        try:
            ppc = pm.sample_posterior_predictive(idata, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(idata, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert Day_model trace to InferenceData")

        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata

# ---- Model 5: BELIEF as latent random effect (KEY MODEL) ----
def fit_belief_re_model():
    with pm.Model(name="Belief_RE_model") as model:

        # Subject baseline
        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

        # Latent belief per subject–agent
        mu_b = pm.Normal("mu_b", 0.0, 1.0)
        sigma_b = pm.HalfNormal("sigma_b", 1.0)
        z_b = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj, n_agents))

        belief_sa = pm.Deterministic(
            "belief_sa",
            mu_b + sigma_b * z_b
        )

        logits = a_s[subj_idx] + belief_sa[subj_idx, agent_idx]
        pm.Bernoulli("y", logit_p=logits, observed=y)

        idata = sample_standardized_nuts(model=model)

        try:
            ppc = pm.sample_posterior_predictive(idata, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(idata, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert Belief_RE_model trace to InferenceData")

        # ensure log_likelihood present
        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata


# ------------------------------------------------------------
# 3. FIT MODELS
# ------------------------------------------------------------
print("\nFitting Belief random-effect model...")
idata_belief = fit_belief_re_model()

# print("\nFitting Belief-Conditioned Optimal Planner...")
# idata_belief_op = fit_belief_conditioned_op_model()

print("\nFitting Optimal Policy model...")
idata_op = fit_op_model()

print("\nFitting Energy model...")
idata_energy = fit_energy_model()

print("\nFitting Other Energy model...")
idata_other_energy = fit_other_energy_model()

print("\nFitting Day model...")
idata_day = fit_day_model()

print("\nFitting Weather model...")
idata_weather = fit_weather_model()

# ------------------------------------------------------------
# 4. MODEL COMPARISON (PSIS-LOO)
# ------------------------------------------------------------
cmp = az.compare(
    {
        "Optimal Policy": idata_op,
        # "Belief-Conditioned OP": idata_belief_op,
        "Energy (S)": idata_energy,
        "Energy (O)": idata_other_energy,
        "Day": idata_day,
        "Weather": idata_weather,
        "Belief (RE)": idata_belief,
    },
)

print("\n=== MODEL COMPARISON (NUTS + PSIS-LOO) ===")
print(cmp)

# ============================================================
# 5. PUBLICATION-READY PLOTS
# ============================================================
print("\n=== MODEL COMPARISON (NUTS + PSIS-LOO) ===")
print(cmp)
print("\nColumns in comparison result:")
print(cmp.columns.tolist())

# ---- Plot 1: Model Comparison (LOO) ----
fig, ax = plt.subplots(figsize=(9, 5))

model_names = cmp.index.tolist()
elpd_diff = cmp["elpd_diff"].values
elpd_se = cmp["se"].values

# ArviZ provides ΔELPD relative to best model (0 = best, negative = worse)
model_names_sorted = model_names
elpd_sorted = elpd_diff
se_sorted = elpd_se

colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(model_names_sorted))]

ax.barh(model_names_sorted, elpd_sorted, xerr=se_sorted, 
        capsize=6, color=colors, alpha=0.8, edgecolor="black", linewidth=2)
ax.set_xlabel("$\Delta$ ELPD = ELPD$_{\\text{best}}$ $-$ ELPD$_i$", fontsize=20)
ax.set_title("Leave-One-Out Cross-Validation", fontsize=22)
ax.grid(axis="x", alpha=0.3, linestyle="--")

# Increase tick label sizes and make winning model bold
ax.tick_params(axis='x', which='major', labelsize=15)
ax.set_yticklabels(model_names_sorted, fontsize=15)
ax.invert_yaxis()
# Make the first (best) model label bold
ytick_labels = ax.get_yticklabels()


# Calculate x-axis limits to include text labels and full error bars
min_x = min(elpd_sorted - se_sorted) - 5  # include left error bars
max_x = max(elpd_sorted + se_sorted) * 1.25  # 25% extra space for text
ax.set_xlim(left=min_x, right=max_x)

for i, (name, delta, se) in enumerate(zip(model_names_sorted, elpd_sorted, se_sorted)):
    ax.text(delta + se + 0.7, i, f"{delta:.1f}±{se:.1f}", 
            va="center", fontsize=15)

plt.tight_layout()
# plt.savefig("model_comparison_loo.png", dpi=300, bbox_inches="tight")
plt.show()

# ---- Plot 2: Model Weights (BB-Pseudo-BMA) ----
fig, ax = plt.subplots(figsize=(9, 5))

weights = cmp["weight"].values
model_names = cmp.index.tolist()

sorted_idx = np.argsort(-weights)  # sort descending
model_names_sorted = [model_names[i] for i in sorted_idx]
weights_sorted = weights[sorted_idx]

colors_grad = plt.cm.viridis(np.linspace(0.3, 0.9, len(model_names_sorted)))

bars = ax.bar(model_names_sorted, weights_sorted, color=colors_grad, 
              alpha=0.85, edgecolor="black", linewidth=2, width=0.65)

ax.set_ylabel("Model Weight (Pseudo-BMA)", fontsize=20)
ax.set_xlabel("  ", fontsize=20)
ax.set_title("Posterior Model Probabilities", fontsize=22)
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.3, linestyle="--")

# Increase tick label sizes and make winning model bold
ax.tick_params(axis='y', which='major', labelsize=15)
ax.set_xticklabels(model_names_sorted, fontsize=15)
# Make the first (best) model label bold
xtick_labels = ax.get_xticklabels()
xtick_labels[0].set_fontweight('bold')

# Add value labels on bars
for bar, w in zip(bars, weights_sorted):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2., height,
            f"{w:.3f}", ha="center", va="bottom", fontsize=15)

plt.tight_layout()
# plt.savefig("model_weights.png", dpi=300, bbox_inches="tight")
plt.show()



# %% BELIEF_RE + X MODEL COMPARISON (NUTS + PSIS-LOO)
# ==================================================

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. DATA PREPARATION
# --------------------------------------------------

required_cols = [
    "subj_id", "agent_id", "participant_forages",
    "weather_type", "OP_V",
    "R", "S", "Tpay", "P"
]

missing = [c for c in required_cols if c not in dat_REV.columns]
if missing:
    raise RuntimeError(f"Missing required columns: {missing}")

df = df_cmp.copy().reset_index(drop=True)

df["subj_idx"] = df["subj_id"].astype("category").cat.codes
df["agent_idx"] = df["agent_id"].astype("category").cat.codes

y = df["participant_forages"].astype("int8").values
subj_idx = df["subj_idx"].values
agent_idx = df["agent_idx"].values

n_subj = df["subj_idx"].nunique()
n_agents = df["agent_idx"].nunique()
n_obs = len(y)

# --------------------------------------------------
# 2. ORTHOGONAL PREDICTORS
# --------------------------------------------------

def zscore(x):
    return (x - x.mean()) / x.std()

# EV with fixed prior (no belief leakage)
EV_fixed = (
    0.5 * df["R"].values + 0.5 * df["S"].values
    - (0.5 * df["Tpay"].values + 0.5 * df["P"].values)
)

# X_EV = zscore(EV_fixed)[:, None]
x_op = df["OP_V"].values
x_op = (x_op - x_op.mean()) / x_op.std()
X_OP = x_op[:, None]
x_weather = df["weather_type"].astype("float32").values
W = x_weather[:, None]

# --------------------------------------------------
# 3. HELPERS (BLUEPRINT-COMPATIBLE)
# --------------------------------------------------

def to_idata(trace, model):
    try:
        return pm.to_inference_data(trace, model=model)
    except Exception:
        return az.from_pymc(trace=trace, model=model)


def ensure_loglik(idata, model):
    if hasattr(idata, "log_likelihood"):
        return idata
    return pm.compute_log_likelihood(idata, model=model)

# --------------------------------------------------
# 4. BELIEF_RE + X MODEL FACTORY
# --------------------------------------------------

def fit_belief_re_model(X=None, model_name="model"):

    if X is None:
        X = np.zeros((n_obs, 0))

    n_preds = X.shape[1]

    with pm.Model(name=model_name) as model:

        # Subject baseline
        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

        # Latent belief per subject × agent
        mu_b = pm.Normal("mu_b", 0.0, 1.0)
        sigma_b = pm.HalfNormal("sigma_b", 1.0)
        z_b = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj, n_agents))

        belief_sa = mu_b + sigma_b * z_b

        lin = a_s[subj_idx] + belief_sa[subj_idx, agent_idx]

        if n_preds > 0:
            beta = pm.Normal("beta", 0.0, 1.0, shape=n_preds)
            lin = lin + pt.dot(X, beta)

        pm.Bernoulli("y", logit_p=lin, observed=y)

        idata = sample_standardized_nuts(model=model)

    idata = to_idata(idata, model)
    idata = ensure_loglik(idata, model)
    return idata

# --------------------------------------------------
# 5. FIT MODELS
# --------------------------------------------------

if "idata_belief" not in globals() or idata_belief is None:
    def _to_idata(trace, model):
        try:
            return pm.to_inference_data(trace, model=model)
        except Exception:
            return az.from_pymc(trace=trace, model=model)
        
    print("Fitting Belief_RE baseline...")

    with pm.Model(name="Belief_RE") as model:
        # subject baseline
        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

        # latent belief per subject × agent (logit-scale)
        mu_b = pm.Normal("mu_b", 0.0, 1.0)
        sigma_b = pm.HalfNormal("sigma_b", 1.0)
        z_b = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj, n_agents))
        belief_sa = pm.Deterministic("belief_sa", mu_b + sigma_b * z_b)

        lin = a_s[subj_idx] + belief_sa[subj_idx, agent_idx]
        pm.Bernoulli("y", logit_p=lin, observed=y)

        idata_belief = sample_standardized_nuts(model=model)

    idata_belief = _to_idata(idata_belief, model)
    print("✓ Stored fitted InferenceData in `idata_belief`")
else:
    print("Using existing `idata_belief` from workspace.")

# print("\nFitting belief_RE + EV_fixed...")
# idata_ev = fit_belief_re_model(
#     X=X_EV,
#     model_name="belief_RE_plus_EV"
# )

print("\nFitting belief_RE + Weather...")
idata_weather = fit_belief_re_model(
    X=W,
    model_name="belief_RE_plus_weather"
)

print("\nFitting belief_RE + Optimal Policy...")
idata_op = fit_belief_re_model(
    X=X_OP,
    model_name="belief_RE_plus_OP"
)

# --------------------------------------------------
# 6. MODEL COMPARISON (PSIS-LOO)
# --------------------------------------------------

cmp = az.compare(
    {
        "Belief (RE)": idata_belief,
        # "Belief_RE + EV": idata_ev,
        "Belief (RE) +\nWeather": idata_weather,
        "Belief (RE) +\nOptimal Policy": idata_op,
    },
    ic="loo",
    method="BB-pseudo-BMA",
)

print("\n=== MODEL COMPARISON (BELIEF_RE + X, NUTS + PSIS-LOO) ===")
print(cmp)

# --------------------------------------------------
# 7. PUBLICATION-READY PLOTS (BELIEF_RE + X)
# --------------------------------------------------

print("\n=== MODEL COMPARISON (BELIEF_RE + X, NUTS + PSIS-LOO) ===")
print(cmp)
print("\nColumns in comparison result:")
print(cmp.columns.tolist())

# ---- Plot 1: Model Comparison (LOO) ----
fig, ax = plt.subplots(figsize=(9.5, 5))

model_names = cmp.index.tolist()
elpd_diff = cmp["elpd_diff"].values
elpd_se = cmp["se"].values

# ArviZ provides ΔELPD relative to best model (0 = best, negative = worse)
model_names_sorted = model_names
elpd_sorted = elpd_diff
se_sorted = elpd_se

colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(model_names_sorted))]

ax.barh(model_names_sorted, elpd_sorted, xerr=se_sorted, 
        capsize=6, color=colors, alpha=0.8, edgecolor="black", linewidth=2)
ax.set_xlabel("$\Delta$ ELPD = ELPD$_{\\text{best}}$ $-$ ELPD$_i$", fontsize=20)
ax.set_title("Leave-One-Out Cross-Validation", fontsize=22)
ax.grid(axis="x", alpha=0.3, linestyle="--")

# Increase tick label sizes and make winning model bold
ax.tick_params(axis='x', which='major', labelsize=15)
ax.set_yticklabels(model_names_sorted, fontsize=15)
ax.invert_yaxis()
# Make the first (best) model label bold
ytick_labels = ax.get_yticklabels()


# Calculate x-axis limits to include text labels and full error bars
min_x = min(elpd_sorted - se_sorted) - 5  # include left error bars
max_x = max(elpd_sorted + se_sorted) * 1.25  # 25% extra space for text
ax.set_xlim(left=min_x, right=max_x)

for i, (name, delta, se) in enumerate(zip(model_names_sorted, elpd_sorted, se_sorted)):
    ax.text(delta + se + 0.7, i, f"{delta:.1f}±{se:.1f}", 
            va="center", fontsize=15)

plt.tight_layout()
# plt.savefig("belief_re_model_comparison_loo.png", dpi=300, bbox_inches="tight")
plt.show()

# ---- Plot 2: Model Weights (BB-Pseudo-BMA) ----
fig, ax = plt.subplots(figsize=(9.5, 5))

weights = cmp["weight"].values
model_names = cmp.index.tolist()

sorted_idx = np.argsort(-weights)  # sort descending
model_names_sorted = [model_names[i] for i in sorted_idx]
weights_sorted = weights[sorted_idx]

colors_grad = plt.cm.viridis(np.linspace(0.3, 0.9, len(model_names_sorted)))

bars = ax.bar(model_names_sorted, weights_sorted, color=colors_grad, 
              alpha=0.85, edgecolor="black", linewidth=2, width=0.65)

ax.set_ylabel("Model Weight\n(Pseudo-BMA)", fontsize=20)
ax.set_xlabel("   ", fontsize=20)
ax.set_title("Posterior Model Probabilities", fontsize=22)
ax.set_ylim(0, max(weights_sorted) * 1.15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

# Increase tick label sizes and make winning model bold
ax.tick_params(axis='y', which='major', labelsize=15)
ax.set_xticklabels(model_names_sorted, fontsize=15)
# Make the first (best) model label bold
xtick_labels = ax.get_xticklabels()
xtick_labels[0].set_fontweight('bold')

# Add value labels on bars
for bar, w in zip(bars, weights_sorted):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2., height,
            f"{w:.3f}", ha="center", va="bottom", fontsize=15)

plt.tight_layout()
# plt.savefig("belief_re_model_weights.png", dpi=300, bbox_inches="tight")
plt.show()

# %%
# %% Check Belief Conervativism
""" Check if belief states are kept uncertain """
# ==============================================================
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
import seaborn as sns

def sample_standardized_nuts(model=None, idata_kwargs=None):
    """Publication-standardized NUTS sampling used across all model fits."""
    kwargs = {"log_likelihood": True} if idata_kwargs is None else idata_kwargs
    return pm.sample(
        draws=NUTS_DRAWS,
        tune=NUTS_TUNE,
        chains=NUTS_CHAINS,
        cores=min(NUTS_CORES, NUTS_CHAINS),
        target_accept=NUTS_TARGET_ACCEPT,
        init="jitter+adapt_diag",
        random_seed=RANDOM_SEED,
        return_inferencedata=True,
        idata_kwargs=kwargs,
        progressbar=True,
    )

# ==============================================================================
# SETTINGS
# ==============================================================================

NUTS_DRAWS = 1000
NUTS_TUNE = 1000
NUTS_CHAINS = 4
NUTS_CORES = 4
NUTS_TARGET_ACCEPT = 0.95
RANDOM_SEED = 42

# ------------------------------
# 0) Data checks / prep
# ------------------------------
required_cols = ["subj_id", "agent_id", "participant_forages"]
missing = [c for c in required_cols if c not in dat_REV.columns]
if missing:
    raise RuntimeError(f"Missing required columns: {missing}")

df = df_cmp.copy().reset_index(drop=True)
df["subj_idx"] = df["subj_id"].astype("category").cat.codes
df["agent_idx"] = df["agent_id"].astype("category").cat.codes

y = df["participant_forages"].astype("int8").values
subj_idx = df["subj_idx"].values
agent_idx = df["agent_idx"].values

n_subj = int(df["subj_idx"].nunique())
n_agents = int(df["agent_idx"].nunique())
n_obs = len(y)

def _to_idata(trace, model):
    try:
        return pm.to_inference_data(trace, model=model)
    except Exception:
        return az.from_pymc(trace=trace, model=model)

def _get_var(post, base_name):
    if base_name in post:
        return post[base_name]
    for v in post.data_vars:
        if v.endswith(f"::{base_name}"):
            return post[v]
    raise KeyError(f"Could not find '{base_name}' in posterior. Available vars include: {list(post.data_vars)[:15]}")

# ------------------------------
# 1) Fit Belief_RE model if not already present
# ------------------------------
print("Fitting Belief_RE model (NUTS)...")

with pm.Model(name="Belief_RE") as model:
    # subject baseline
    a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

    # latent belief per subject × agent (logit-scale)
    mu_b = pm.Normal("mu_b", 0.0, 1.0)
    sigma_b = pm.HalfNormal("sigma_b", 1.0)
    z_b = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj, n_agents))
    belief_sa = pm.Deterministic("belief_sa", mu_b + sigma_b * z_b)

    lin = a_s[subj_idx] + belief_sa[subj_idx, agent_idx]
    pm.Bernoulli("y", logit_p=lin, observed=y)

    idata_belief = sample_standardized_nuts(model=model)

idata_belief = _to_idata(idata_belief, model)
print("✓ Stored fitted InferenceData in `idata_belief`")

# ------------------------------
# 2) Extract posterior samples of belief_sa and transform
# ------------------------------
post = idata_belief.posterior
belief_sa = _get_var(post, "belief_sa").values  # (chain, draw, subj, agent)

if belief_sa.ndim != 4:
    raise RuntimeError(f"Unexpected belief_sa shape: {belief_sa.shape} (expected 4D: chain, draw, subj, agent)")

n_chain, n_draw, n_subj2, n_agents2 = belief_sa.shape
if n_subj2 != n_subj or n_agents2 != n_agents:
    print("Note: posterior dims differ from current encoding; using posterior dims for plotting.")

belief_flat = belief_sa.reshape(n_chain * n_draw, n_subj2, n_agents2)
belief_all = belief_flat.reshape(-1)

# probability-scale version (interpretability/extremes)
p_flat = 1.0 / (1.0 + np.exp(-belief_flat))
p_all = p_flat.reshape(-1)

# posterior means by (subj, agent)
belief_mean_sa = belief_flat.mean(axis=0)  # (subj, agent)
p_mean_sa = p_flat.mean(axis=0)

agent_names = ["All Cooperate", "Random", "All Defect"]
print("\nBelief summary across agents (probability scale):")
for agent_idx, agent_name in enumerate(agent_names[:n_agents2]):
    agent_values = p_flat[:, :, agent_idx].reshape(-1)
    median_val = float(np.median(agent_values))
    ci_low, ci_high = np.percentile(agent_values, [2.5, 97.5])
    print(
        f"  {agent_name}: median={median_val:.3f}, "
        f"95% CI=[{ci_low:.3f}, {ci_high:.3f}]"
    )

# ------------------------------
# 3) Publication-Ready Plots
# ------------------------------

# Set publication style
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 2,
    "lines.markersize": 6,
})

# 3.1 Histogram: logit-scale beliefs
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(belief_all, bins=60, color="#3498db", alpha=0.8, edgecolor="black", linewidth=1.5)
ax.axvline(0.0, linestyle="--", color="black", linewidth=2)
ax.set_xlabel("Belief index (logit scale)", fontsize=20)
ax.set_ylabel("Count", fontsize=20)
ax.set_title("Posterior Distribution of Belief Indices", fontsize=22)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
# plt.savefig("belief_histogram_logit.png", dpi=300, bbox_inches="tight")
plt.show()

# 3.2 Histogram: probability-scale beliefs
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(p_all, bins=60, color="#2ecc71", alpha=0.8, edgecolor="black", linewidth=1.5)
ax.axvline(0.5, linestyle="--", color="black", linewidth=2)
ax.set_xlabel("Belief index (probability scale)", fontsize=20)
ax.set_ylabel("Count", fontsize=20)
ax.set_title("Posterior Distribution of Belief Indices", fontsize=22)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
# plt.savefig("belief_histogram_prob.png", dpi=300, bbox_inches="tight")
plt.show()

# 3.3 Per-agent boxplots of posterior means (logit)
fig, ax = plt.subplots(figsize=(6, 5))
bp = ax.boxplot([belief_mean_sa[:, a] for a in range(n_agents2)],
                 labels=agent_names,
                 showfliers=False,
                 patch_artist=True,
                 boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
                 whiskerprops=dict(linewidth=2),
                 capprops=dict(linewidth=2),
                 medianprops=dict(color="red", linewidth=2.5))
ax.axhline(0.0, linestyle="--", color="black", linewidth=2)
ax.set_ylabel("Posterior Mean Belief Index", fontsize=20)
ax.set_title("Belief Indices by Agent Type (Logit Scale)", fontsize=22)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
# plt.savefig("belief_by_agent_logit.png", dpi=300, bbox_inches="tight")
plt.show()

# 3.4 Per-agent boxplots of posterior means (probability)
fig, ax = plt.subplots(figsize=(6, 5))
agent_names = ["All Cooperate", "Random", "All Defect"]
bp = ax.boxplot([p_mean_sa[:, a] for a in range(n_agents2)],
                 labels=agent_names,
                 showfliers=False,
                 patch_artist=True,
                 boxprops=dict(facecolor="#2ecc71", alpha=0.7, linewidth=2),
                 whiskerprops=dict(linewidth=2),
                 capprops=dict(linewidth=2),
                 medianprops=dict(color="red", linewidth=2.5))
ax.axhline(0.5, linestyle="--", color="black", linewidth=2)
ax.set_ylabel("Posterior Mean Belief Index", fontsize=20)
ax.set_title("Belief Indices by Agent Type", fontsize=22)
ax.set_ylim(0, 1)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
# plt.savefig("belief_by_agent_prob.png", dpi=300, bbox_inches="tight")
plt.show()

# ------------------------------
# 4) Conservatism summary (probability-scale; not "behavior", just extremeness)
# ------------------------------
extreme_lo, extreme_hi = 0.10, 0.90
mid_lo, mid_hi = 0.20, 0.80

frac_extreme = float(np.mean((p_all < extreme_lo) | (p_all > extreme_hi)))
frac_mid = float(np.mean((p_all >= mid_lo) & (p_all <= mid_hi)))

print("\nConservatism summary (probability scale):")
print(f"  Mass in mid-range [{mid_lo:.2f}, {mid_hi:.2f}]: {frac_mid:.3f}")
print(f"  Mass in extremes (<{extreme_lo:.2f} or >{extreme_hi:.2f}): {frac_extreme:.3f}")

# ------------------------------
# 5) Significance tests for p_mean_sa columns
# ------------------------------
from scipy import stats
from itertools import combinations

if p_mean_sa.ndim != 2:
    raise RuntimeError(f"Expected p_mean_sa to be 2D (subj, agent), got shape {p_mean_sa.shape}")

if n_agents2 < 2:
    print("\nSignificance tests skipped: need at least 2 agent columns in p_mean_sa.")
else:
    col_names = ["All Cooperate", "Random", "All Defect"] if n_agents2 == 3 else [f"Agent {i}" for i in range(n_agents2)]

    print("\n=== Significance tests for p_mean_sa columns ===")

    # Omnibus repeated-measures test across columns
    friedman_res = stats.friedmanchisquare(*[p_mean_sa[:, a] for a in range(n_agents2)])
    print("Friedman test across agent columns:")
    print(f"  chi2 = {friedman_res.statistic:.4f}, p = {friedman_res.pvalue:.4e}")

    # Pairwise paired t-tests with Holm correction
    pair_results = []
    for i, j in combinations(range(n_agents2), 2):
        t_res = stats.ttest_rel(p_mean_sa[:, i], p_mean_sa[:, j], nan_policy="omit")
        pair_results.append({
            "i": i,
            "j": j,
            "name_i": col_names[i],
            "name_j": col_names[j],
            "mean_diff": float(np.nanmean(p_mean_sa[:, i] - p_mean_sa[:, j])),
            "t": float(t_res.statistic),
            "p_raw": float(t_res.pvalue),
        })

    # Holm-Bonferroni adjusted p-values
    m = len(pair_results)
    order = np.argsort([r["p_raw"] for r in pair_results])
    p_holm = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        p_holm[idx] = min(1.0, (m - rank) * pair_results[idx]["p_raw"])
    # enforce monotonicity in sorted order
    for k in range(1, m):
        idx_prev = order[k - 1]
        idx_curr = order[k]
        p_holm[idx_curr] = max(p_holm[idx_curr], p_holm[idx_prev])

    print("\nPairwise paired t-tests (Holm-corrected):")
    for r, p_adj in zip(pair_results, p_holm):
        sig = "*" if p_adj < 0.05 else "ns"
        print(
            f"  {r['name_i']} vs {r['name_j']}: "
            f"mean_diff={r['mean_diff']:.4f}, t={r['t']:.4f}, "
            f"p_raw={r['p_raw']:.4e}, p_holm={p_adj:.4e} [{sig}]"
        )

# %% BELIEF-WEIGHTED MDP AXIS DOMINANCE
""" BELIEF-WEIGHTED MDP AXIS DOMINANCE """
# =====================================================
np.random.seed(123)

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------------------------------------------
# 0) CANONICAL DATA (MUST ALREADY EXIST)
# ------------------------------------------------------------
# Required from your canonical preprocessing:
#   act_all      : (S, T)
#   agent_all    : (S, T)
#   n_subj, T_len, n_agents
#
# These must be the SAME objects used in PyMC belief models
# Ensure subj_data exists (from earlier preprocessing)
if "subj_data" not in globals():
    raise RuntimeError("subj_data not found. Run data preparation first.")

n_subj = len(subj_data)
T_min = max(len(subj["part_action"]) for subj in subj_data)

print(f"Creating canonical arrays: n_subj={n_subj}, T_min={T_min}")

# Initialize arrays
act_all = np.zeros((n_subj, T_min), dtype="int32")
agent_all = np.zeros((n_subj, T_min), dtype="int32")

# Fill arrays from subj_data
for si, subj in enumerate(subj_data):
    T_s = len(subj["part_action"])
    
    # Participant actions
    act_all[si, :T_s] = subj["part_action"]
    
    # Agent types
    agent_all[si, :T_s] = subj["agent_id"]

print(f"✓ Created act_all shape {act_all.shape}")
print(f"✓ Created agent_all shape {agent_all.shape}")
print(f"  act_all range: [{act_all.min()}, {act_all.max()}]")
print(f"  agent_all range: [{agent_all.min()}, {agent_all.max()}]")

assert "act_all" in globals()
assert "agent_all" in globals()

n_subj, T_len = act_all.shape
n_agents = int(agent_all.max()) + 1

# ------------------------------------------------------------
# 1) BUILD LONG-FORM DATA (NO REORDERING)
# ------------------------------------------------------------

# Observed choices
y = act_all.reshape(-1).astype("int8")   # (S*T,)

# Subject index: deterministic by tensor position
subj_idx = np.repeat(
    np.arange(n_subj, dtype="int32"),
    T_len
)

# Agent index: flatten in SAME order as y
agent_idx = agent_all.reshape(-1).astype("int32")

n_obs = y.size

print("✓ Belief_RE using canonical tensors")
print("  n_subj  =", n_subj)
print("  n_agents=", n_agents)
print("  n_obs   =", n_obs)

# ------------------------------------------------------------
# 2) FIT Belief_RE (STATIC SUBJECT × AGENT BELIEF)
# ------------------------------------------------------------

print("Fitting Belief_RE (NUTS)...")

with pm.Model(name="Belief_RE") as model:

    # Subject baseline
    a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

    # Hierarchical belief random effect (logit scale)
    mu_b    = pm.Normal("mu_b", 0.0, 1.0)
    sigma_b = pm.HalfNormal("sigma_b", 1.0)
    z_b     = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj, n_agents))

    belief_sa = pm.Deterministic(
        "belief_sa",
        mu_b + sigma_b * z_b
    )

    logits = a_s[subj_idx] + belief_sa[subj_idx, agent_idx]

    pm.Bernoulli(
        "y",
        logit_p=logits,
        observed=y
    )

    idata_belief = sample_standardized_nuts(model=model)

idata_belief = pm.to_inference_data(idata_belief, model=model)
print("✓ Stored idata_belief")

# ------------------------------------------------------------
# 3) EXTRACT MEAN BELIEFS b(s,a)
# ------------------------------------------------------------

post = idata_belief.posterior

belief_sa = post["Belief_RE::belief_sa"].values

belief_sa_mean = belief_sa.mean(axis=(0, 1))  # (subj, agent)

# Convert from logit to probability
b_sa_mean = 1.0 / (1.0 + np.exp(-belief_sa_mean))

# ------------------------------------------------------------
# 4) LOAD PURE MDP AND COMPUTE BELIEF-WEIGHTED ΔQ
# ------------------------------------------------------------

YX = pure_MDP()
if isinstance(YX, tuple):
    Y = YX[0]
else:
    Y = YX

# Expect: (state=9, weather=2, day=4, outcome=4)
if Y.shape != (9, 2, 4, 4):
    raise RuntimeError(f"Unexpected pure_MDP Y shape: {Y.shape}")

# Decision days only
days = [0, 1, 2]

# Keep states {4,5,7,8}
state_idx = [4, 5, 7, 8]

# SAFE slicing (no advanced-index broadcasting issue)
Q = np.take(Y, state_idx, axis=0)  # (4, 2, 4, 4)
Q = np.take(Q, days, axis=2)       # (4, 2, 3, 4)

# reshape state axis -> energy_self x energy_other
# state order [4,5,7,8] maps to [[(1,1),(1,2)], [(2,1),(2,2)]]
Q = Q.reshape(2, 2, 2, 3, 4)
# dims: (e_self, e_other, weather, day, outcome)

iR, iS, iT, iP = 0, 1, 2, 3

# Broadcast beliefs
b = b_sa_mean[:, :, None, None, None, None]  # (subj, agent, 1,1,1,1)

Q_R = Q[None, None, :, :, :, :, iR]
Q_S = Q[None, None, :, :, :, :, iS]
Q_T = Q[None, None, :, :, :, :, iT]
Q_P = Q[None, None, :, :, :, :, iP]

Q_coop = b * Q_R + (1.0 - b) * Q_S
Q_def  = b * Q_T + (1.0 - b) * Q_P

DeltaQ = Q_coop - Q_def
# shape: (subj, agent, e_self=2, e_other=2, weather=2, day=3)

# ------------------------------------------------------------
# 5) AXIS DOMINANCE METRIC
# ------------------------------------------------------------

def axis_importance(delta):
    arr = np.asarray(delta)
    total_var = float(np.var(arr))
    if total_var <= 0 or not np.isfinite(total_var):
        return dict(
            energy_self=np.nan,
            energy_other=np.nan,
            weather=np.nan,
            day=np.nan,
            total_var=total_var,
        )

    es_means = arr.mean(axis=(1, 2, 3))  # energy_self
    eo_means = arr.mean(axis=(0, 2, 3))  # energy_other
    w_means = arr.mean(axis=(0, 1, 3))   # weather
    d_means = arr.mean(axis=(0, 1, 2))   # day

    return dict(
        energy_self=float(np.var(es_means)) / total_var,
        energy_other=float(np.var(eo_means)) / total_var,
        weather=float(np.var(w_means)) / total_var,
        day=float(np.var(d_means)) / total_var,
        total_var=total_var
    )

rows = []
for si in range(n_subj):
    for ai in range(n_agents):
        imp = axis_importance(DeltaQ[si, ai])
        rows.append(
            dict(
                subj_idx=si,
                agent_idx=ai,
                belief_mean=float(b_sa_mean[si, ai]),
                **imp
            )
        )

imp_df = pd.DataFrame(rows)

# ------------------------------------------------------------
# 6) REPORT
# ------------------------------------------------------------

axis_cols = ["energy_self", "energy_other", "weather", "day"]

axis_medians = imp_df[axis_cols].median()
axis_iqrs = (
    imp_df[axis_cols].quantile(0.75)
    - imp_df[axis_cols].quantile(0.25)
)
dominant_axis = axis_medians.idxmax()

print("\n=== Axis dominance in belief-weighted MDP policy table ===")
print("Median variance fractions:", axis_medians.to_dict())
print("IQR variance fractions:", axis_iqrs.to_dict())
print("Dominant axis:", dominant_axis)

print("\nDistribution summary:")
print(
    imp_df[axis_cols]
    .describe()
    .to_string(float_format=lambda x: f"{x:.3f}")
)

summary_table = (
    imp_df
    .groupby("agent_idx")[axis_cols]
    .agg(["median", "quantile"])
)

print(summary_table)

# ------------------------------------------------------------
# 7) PLOTS
# ------------------------------------------------------------

# Plot 1: Boxplot of axis dominance
fig, ax = plt.subplots(figsize=(7.5, 5))
bp = ax.boxplot(
    [imp_df[a].dropna() for a in axis_cols],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5)
)
ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Value Surface Feature Importance", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
# plt.savefig("axis_dominance_boxplot.png", dpi=300, bbox_inches="tight")
plt.show()

# Plot 2: Weather dominance vs belief direction
fig, ax = plt.subplots(figsize=(5, 3))
x = imp_df["belief_mean"] - 0.5     # signed belief deviation
y = imp_df["weather"]               # WEATHER dominance

x_arr = np.asarray(x)
y_arr = np.asarray(y)

ax.scatter(x_arr, y_arr, c="#e74c3c", s=60, alpha=0.7, edgecolor="black", linewidth=1.5)
ax.axvline(0.0, color="black", linestyle="--", linewidth=2)

ax.set_xlabel("Belief − 0.5 (signed deviation)", fontsize=20)
ax.set_ylabel("Value Space\nVariance Fraction", fontsize=20)
ax.set_title("Weather Dominance", fontsize=22)
ax.set_ylim(0, 1)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("weather_dominance_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# Plot 3: Energy-self dominance vs belief bias
fig, ax = plt.subplots(figsize=(5, 3))
x = imp_df["belief_mean"] - 0.5     # signed belief deviation
y = imp_df["energy_self"]           # ENERGY SELF dominance

x_arr = np.asarray(x)
y_arr = np.asarray(y)

ax.scatter(x_arr, y_arr, c="#ffa500", s=60, alpha=0.7, edgecolor="black", linewidth=1.5)
ax.axvline(0.0, color="black", linestyle="--", linewidth=2)

ax.set_xlabel("Belief − 0.5 (signed deviation)", fontsize=20)
ax.set_ylabel("Value Space\nVariance Fraction", fontsize=20)
ax.set_title("Energy-Self Dominance", fontsize=22)
ax.set_ylim(0, 1)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("energy_self_dominance_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# Plot 4: Energy-other dominance vs belief bias
fig, ax = plt.subplots(figsize=(5, 3))
x = imp_df["belief_mean"] - 0.5
y = imp_df["energy_other"]

x_arr = np.asarray(x)
y_arr = np.asarray(y)

ax.scatter(x_arr, y_arr, c="#3498db", s=60, alpha=0.7, edgecolor="black", linewidth=1.5)
ax.axvline(0.0, color="black", linestyle="--", linewidth=2)

ax.set_xlabel("Belief − 0.5 (signed deviation)", fontsize=20)
ax.set_ylabel("Value Space\nVariance Fraction", fontsize=20)
ax.set_title("Energy-Other Dominance", fontsize=22)
ax.set_ylim(0, 1)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("energy_other_dominance_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# %% BELIEF-WEIGHTED POLICY-SURFACE AXIS DOMINANCE
""" BELIEF-WEIGHTED POLICY-SURFACE AXIS DOMINANCE """
# =========================================================
# This section complements the ΔQ (value-geometry) analysis
# by evaluating axis dominance on the POLICY SURFACE π = σ(ΔQ)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit  # stable sigmoid

# ------------------------------------------------------------
# ASSUMPTIONS
# ------------------------------------------------------------
# The following objects must already exist from your pipeline:
#   - DeltaQ        : (subj, agent, e_self=2, e_other=2, weather=2, day=3)
#   - b_sa_mean     : (subj, agent) belief means in [0,1]
#   - n_subj, n_agents

# ------------------------------------------------------------
# 1) SOFTMAX POLICY SURFACES
# ------------------------------------------------------------

# Finite-temperature robustness checks
beta_list = [5.0, 10.0, 20.0]

pi_soft_dict = {}
for beta in beta_list:
    pi_soft_dict[beta] = expit(beta * DeltaQ)

# ------------------------------------------------------------
# 2) AXIS DOMINANCE METRIC (POLICY SURFACE)
# ------------------------------------------------------------

def axis_importance_policy(arr):
    """
    Compute between-axis variance fractions on the policy surface π.
    """
    total_var = float(np.var(arr))
    if total_var <= 0 or not np.isfinite(total_var):
        return dict(
            energy_self=np.nan,
            energy_other=np.nan,
            weather=np.nan,
            day=np.nan,
            total_var=total_var,
        )

    # Collapse across remaining dimensions
    es_means = arr.mean(axis=(1, 2, 3))  # energy_self
    eo_means = arr.mean(axis=(0, 2, 3))  # energy_other
    w_means = arr.mean(axis=(0, 1, 3))   # weather
    d_means = arr.mean(axis=(0, 1, 2))   # day

    return dict(
        energy_self=float(np.var(es_means)) / total_var,
        energy_other=float(np.var(eo_means)) / total_var,
        weather=float(np.var(w_means)) / total_var,
        day=float(np.var(d_means)) / total_var,
        total_var=total_var
    )

# ------------------------------------------------------------
# 3) COLLECT POLICY-SURFACE DOMINANCE STATISTICS
# ------------------------------------------------------------

def collect_dominance(pi_surface, label):
    rows = []
    for si in range(n_subj):
        for ai in range(n_agents):
            imp = axis_importance_policy(pi_surface[si, ai])
            rows.append(
                dict(
                    subj_idx=si,
                    agent_idx=ai,
                    belief_mean=float(b_sa_mean[si, ai]),
                    model=label,
                    **imp
                )
            )
    return pd.DataFrame(rows)

# Softmax dominance
policy_soft_dfs = []
for beta in beta_list:
    df_beta = collect_dominance(pi_soft_dict[beta], label=f"soft_beta_{beta}")
    policy_soft_dfs.append(df_beta)

policy_imp_df = pd.concat(policy_soft_dfs, ignore_index=True)

# ------------------------------------------------------------
# 4) SUMMARY REPORT
# ------------------------------------------------------------

print("\n=== POLICY-SURFACE AXIS DOMINANCE SUMMARY ===")

for label, df_model in policy_imp_df.groupby("model"):
    axis_cols = ["energy_self", "energy_other", "weather", "day"]
    axis_medians = df_model[axis_cols].median()
    axis_iqrs = (
        df_model[axis_cols].quantile(0.75)
        - df_model[axis_cols].quantile(0.25)
    )
    dominant_axis = axis_medians.idxmax()

    summary_table = (
        df_model
        .groupby("agent_idx")[axis_cols]
        .agg(["median", "quantile"])
    )

    print(f"\nModel: {label}")
    print("Median variance fractions:", axis_medians.to_dict())
    print("IQR variance fractions:", axis_iqrs.to_dict())
    print("Dominant axis:", dominant_axis)
    print("\nDistribution summary:")
    print(
        df_model[axis_cols]
        .describe()
        .to_string(float_format=lambda x: f"{x:.3f}")
    )
    print("\nPer-agent summary:")
    print(summary_table)

# ------------------------------------------------------------
# 5) BELIEF-DEPENDENT DOMINANCE PLOTS (PUBLICATION-READY)
# ------------------------------------------------------------

# Plot only softmax policy for beta=20
plot_beta = 20.0
soft_df = policy_imp_df[policy_imp_df["model"] == f"soft_beta_{plot_beta}"]

# ------------------------------------------------------------
# 5A) FEATURE-IMPORTANCE BOXPLOTS (SOFTMAX POLICY SURFACE)
# ------------------------------------------------------------

# Overall axis-importance boxplot (weather/day/state)
fig, ax = plt.subplots(figsize=(7.5, 5))
bp = ax.boxplot(
    [
        soft_df["energy_self"].dropna(),
        soft_df["energy_other"].dropna(),
        soft_df["weather"].dropna(),
        soft_df["day"].dropna(),
    ],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5),
)
ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Policy Surface Feature Importance", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
# plt.savefig("policy_surface_axis_importance_boxplot.png", dpi=300, bbox_inches="tight")
plt.show()

# Per-agent boxplots for each axis importance
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
agent_names = ["All Cooperate", "Random", "All Defect"]
if n_agents != 3:
    agent_names = [f"Agent {i}" for i in range(n_agents)]

for ax, col, ttl, color in zip(
    axes.ravel(),
    ["energy_self", "energy_other", "weather", "day"],
    ["Energy-Self Importance", "Energy-Other Importance", "Weather Importance", "Day Importance"],
    ["#ffa500", "#3498db", "#e74c3c", "#7f8c8d"],
):
    box_data = [
        soft_df.loc[soft_df["agent_idx"] == ai, col].dropna().values
        for ai in range(n_agents)
    ]
    ax.boxplot(
        box_data,
        labels=agent_names,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor=color, alpha=0.7, linewidth=2),
        whiskerprops=dict(linewidth=2),
        capprops=dict(linewidth=2),
        medianprops=dict(color="red", linewidth=2.5),
    )
    ax.set_title(ttl, fontsize=22)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(0, 1)

axes[0, 0].set_ylabel("Variance Fraction", fontsize=20)
axes[1, 0].set_ylabel("Variance Fraction", fontsize=20)
plt.tight_layout()
# plt.savefig("policy_surface_axis_importance_by_agent.png", dpi=300, bbox_inches="tight")
plt.show()

# Signed belief deviation
x = soft_df["belief_mean"] - 0.5

# Weather dominance on policy surface
fig, ax = plt.subplots(figsize=(5, 3))
x_arr = np.asarray(x)
y_arr = np.asarray(soft_df["weather"])

ax.scatter(x_arr, y_arr, c="#e74c3c", s=60, alpha=0.7, edgecolor="black", linewidth=1.5)
ax.axvline(0.0, color="black", linestyle="--", linewidth=2)

ax.set_xlabel("Belief − 0.5 (signed deviation)", fontsize=20)
ax.set_ylabel("Policy Space\nVariance Fraction", fontsize=20)
ax.set_title("Weather Dominance", fontsize=22)
ax.set_ylim(0, 1)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("policy_weather_dominance_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# Energy-self dominance on policy surface
fig, ax = plt.subplots(figsize=(5, 3))
x_arr = np.asarray(x)
y_arr = np.asarray(soft_df["energy_self"])

ax.scatter(x_arr, y_arr, c="#ffa500", s=60, alpha=0.7, edgecolor="black", linewidth=1.5)
ax.axvline(0.0, color="black", linestyle="--", linewidth=2)

ax.set_xlabel("Belief − 0.5 (signed deviation)", fontsize=20)
ax.set_ylabel("Policy Space\nVariance Fraction", fontsize=20)
ax.set_title("Energy-Self Dominance", fontsize=22)
ax.set_ylim(0, 1)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("policy_energy_self_dominance_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# Energy-other dominance on policy surface
fig, ax = plt.subplots(figsize=(5, 3))
x_arr = np.asarray(x)
y_arr = np.asarray(soft_df["energy_other"])

ax.scatter(x_arr, y_arr, c="#3498db", s=60, alpha=0.7, edgecolor="black", linewidth=1.5)
ax.axvline(0.0, color="black", linestyle="--", linewidth=2)

ax.set_xlabel("Belief − 0.5 (signed deviation)", fontsize=20)
ax.set_ylabel("Policy Space\nVariance Fraction", fontsize=20)
ax.set_title("Energy-Other Dominance", fontsize=22)
ax.set_ylim(0, 1)
ax.tick_params(axis='both', which='major', labelsize=15)
ax.grid(alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("policy_energy_other_dominance_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# %% PURE MDP AXIS DOMINANCE (AGGREGATED)
"""=== Check pure MDP dominance across agent types ==="""
# ====================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit

print("\n=== PURE MDP AXIS DOMINANCE (AGGREGATED, FIXED) ===")

# ------------------------------------------------------------
# 1) LOAD PURE MDP
# ------------------------------------------------------------

YX = pure_MDP()
Y = YX[0] if isinstance(YX, tuple) else YX

if Y.shape != (9, 2, 4, 4):
    raise RuntimeError(f"Unexpected shape: {Y.shape}")

days = [0, 1, 2]
state_idx = [4, 5, 7, 8]

Q = np.take(Y, state_idx, axis=0)
Q = np.take(Q, days, axis=2)
Q = Q.reshape(2, 2, 2, 3, 4)

iR, iS, iT, iP = 0, 1, 2, 3

# ------------------------------------------------------------
# 2) TRUE AGENT BELIEFS
# ------------------------------------------------------------

beliefs = [1.0, 0.5, 0.0]  # AllC, Random, AllD

# ------------------------------------------------------------
# 3) AXIS IMPORTANCE FUNCTION (UNCHANGED)
# ------------------------------------------------------------

def axis_importance(arr):
    arr = np.asarray(arr)
    total_var = float(np.var(arr))

    if total_var <= 0 or not np.isfinite(total_var):
        return dict(
            energy_self=np.nan,
            energy_other=np.nan,
            weather=np.nan,
            day=np.nan,
        )

    es_means = arr.mean(axis=(1, 2, 3))
    eo_means = arr.mean(axis=(0, 2, 3))
    w_means  = arr.mean(axis=(0, 1, 3))
    d_means  = arr.mean(axis=(0, 1, 2))

    return dict(
        energy_self=float(np.var(es_means)) / total_var,
        energy_other=float(np.var(eo_means)) / total_var,
        weather=float(np.var(w_means)) / total_var,
        day=float(np.var(d_means)) / total_var,
    )

# ------------------------------------------------------------
# 4) COMPUTE PER-AGENT IMPORTANCE
# ------------------------------------------------------------

rows_val = []
rows_pol = []

beta = 20.0

for b in beliefs:

    Q_R = Q[..., iR]
    Q_S = Q[..., iS]
    Q_T = Q[..., iT]
    Q_P = Q[..., iP]

    Q_coop = b * Q_R + (1 - b) * Q_S
    Q_def  = b * Q_T + (1 - b) * Q_P

    DeltaQ = Q_coop - Q_def
    pi = expit(beta * DeltaQ)

    rows_val.append(axis_importance(DeltaQ))
    rows_pol.append(axis_importance(pi))

val_df = pd.DataFrame(rows_val)
pol_df = pd.DataFrame(rows_pol)

# ------------------------------------------------------------
# 5) VALUE SPACE PLOT (MATCH STYLE)
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.5, 5))

bp = ax.boxplot(
    [
        val_df["energy_self"],
        val_df["energy_other"],
        val_df["weather"],
        val_df["day"],
    ],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5),
)

ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Value Surface Feature Importance", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6) POLICY SPACE PLOT (MATCH STYLE)
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.5, 5))

bp = ax.boxplot(
    [
        pol_df["energy_self"],
        pol_df["energy_other"],
        pol_df["weather"],
        pol_df["day"],
    ],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5),
)

ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Policy Surface Feature Importance", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()

# %% OP_V / OP_C AXIS DOMINANCE (AGENT-AVERAGED, SAFE)
"""=== Data-driven feature dominance (agent-averaged, robust) ==="""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("\n=== OP_V / OP_C AXIS DOMINANCE (AGENT-AVERAGED, SAFE) ===")

df = df.copy()

required_cols = [
    "agent_id",
    "energy_self",
    "energy_other",
    "weather",
    "day",
    "OP_V",
    "OP_C",
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise RuntimeError(f"Missing columns: {missing}")

# ------------------------------------------------------------
# 1) AXIS IMPORTANCE FUNCTION (IDENTICAL TO MDP)
# ------------------------------------------------------------

def axis_importance(arr):
    arr = np.asarray(arr)
    total_var = float(np.var(arr))

    if total_var <= 0 or not np.isfinite(total_var):
        return None

    es_means = arr.mean(axis=(1, 2, 3))
    eo_means = arr.mean(axis=(0, 2, 3))
    w_means  = arr.mean(axis=(0, 1, 3))
    d_means  = arr.mean(axis=(0, 1, 2))

    return dict(
        energy_self=float(np.var(es_means)) / total_var,
        energy_other=float(np.var(eo_means)) / total_var,
        weather=float(np.var(w_means)) / total_var,
        day=float(np.var(d_means)) / total_var,
    )

# ------------------------------------------------------------
# 2) DETECT LEVELS (NO HARDCODING)
# ------------------------------------------------------------

es_levels = sorted(df["energy_self"].unique())
eo_levels = sorted(df["energy_other"].unique())
w_levels  = sorted(df["weather"].unique())
d_levels  = sorted(df["day"].unique())

print("Detected levels:")
print("energy_self:", es_levels)
print("energy_other:", eo_levels)
print("weather:", w_levels)
print("day:", d_levels)

if not (len(es_levels) == len(eo_levels) == len(w_levels) == 2 and len(d_levels) == 3):
    raise RuntimeError("Unexpected number of levels — check coding.")

# expected full index
expected_index = pd.MultiIndex.from_product(
    [es_levels, eo_levels, w_levels],
    names=["energy_self", "energy_other", "weather"]
)

# ------------------------------------------------------------
# 3) COMPUTE PER-AGENT
# ------------------------------------------------------------

agent_results_val = []
agent_results_pol = []

agents = sorted(df["agent_id"].unique())

for agent in agents:

    df_a = df[df["agent_id"] == agent]

    try:
        val_grid = df_a.pivot_table(
            index=["energy_self", "energy_other", "weather"],
            columns="day",
            values="OP_V",
            aggfunc="mean"
        )

        pol_grid = df_a.pivot_table(
            index=["energy_self", "energy_other", "weather"],
            columns="day",
            values="OP_C",
            aggfunc="mean"
        )

    except Exception:
        continue

    # enforce full structure + correct ordering
    val_grid = val_grid.reindex(expected_index)
    pol_grid = pol_grid.reindex(expected_index)

    val_grid = val_grid[d_levels]
    pol_grid = pol_grid[d_levels]

    # skip incomplete agents
    if val_grid.isnull().values.any() or pol_grid.isnull().values.any():
        print(f"Skipping agent {agent} (incomplete grid)")
        continue

    try:
        val_arr = val_grid.values.reshape(len(es_levels), len(eo_levels), len(w_levels), len(d_levels))
        pol_arr = pol_grid.values.reshape(len(es_levels), len(eo_levels), len(w_levels), len(d_levels))
    except Exception:
        print(f"Reshape failed for agent {agent}")
        continue

    res_val = axis_importance(val_arr)
    res_pol = axis_importance(pol_arr)

    if res_val is not None:
        agent_results_val.append(res_val)

    if res_pol is not None:
        agent_results_pol.append(res_pol)

val_df = pd.DataFrame(agent_results_val)
pol_df = pd.DataFrame(agent_results_pol)

if len(val_df) == 0 or len(pol_df) == 0:
    raise RuntimeError("No valid agent grids found.")

axis_cols = ["energy_self", "energy_other", "weather", "day"]

# ------------------------------------------------------------
# 4) EXPLICIT AVERAGING
# ------------------------------------------------------------

val_mean = val_df[axis_cols].mean()
pol_mean = pol_df[axis_cols].mean()

print("\n=== VALUE SPACE (MEAN ACROSS AGENTS) ===")
print(val_mean)

print("\n=== POLICY SPACE (MEAN ACROSS AGENTS) ===")
print(pol_mean)

# -------------------------------------------------------
# 5) BOXPLOTS WITH PUBLICATION STYLING (MAIN FIGURE)
# -------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.5, 5))

bp = ax.boxplot(
    [
        val_df["energy_self"],
        val_df["energy_other"],
        val_df["weather"],
        val_df["day"],
    ],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5),
)

ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Value Surface Feature Importance (Data-Driven)", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(7.5, 5))

bp = ax.boxplot(
    [
        pol_df["energy_self"],
        pol_df["energy_other"],
        pol_df["weather"],
        pol_df["day"],
    ],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5),
)

ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Policy Surface Feature Importance (Data-Driven)", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()

# -------------------------------------------------------
# 6) OPTIONAL: VARIABILITY WITH PUBLICATION STYLING
# -------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.5, 5))

bp = ax.boxplot(
    [val_df[c] for c in axis_cols],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5),
)

ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Value Feature Importance - Agent Variability", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(7.5, 5))

bp = ax.boxplot(
    [pol_df[c] for c in axis_cols],
    labels=["Energy Self", "Energy Other", "Weather", "Day"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#3498db", alpha=0.7, linewidth=2),
    whiskerprops=dict(linewidth=2),
    capprops=dict(linewidth=2),
    medianprops=dict(color="red", linewidth=2.5),
)

ax.set_ylabel("Variance Fraction", fontsize=20)
ax.set_title("Policy Feature Importance - Agent Variability", fontsize=22)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.tick_params(axis='both', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()

# %% LINSPACE MDP GEOMETRY
""" BELIEF LINSPACE MDP GEOMETRY """
# ==============================================================================
#
# Computes feature dominance across the full belief range.
#
# DeltaQ(b)
# = b(QR-QT) + (1-b)(QS-QP)
#
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Get MDP
# ------------------------------------------------------------
YX = pure_MDP()
if isinstance(YX, tuple):
    Y = YX[0]
else:
    Y = YX

# Expect: (state=9, weather=2, day=4, outcome=4)
if Y.shape != (9, 2, 4, 4):
    raise RuntimeError(f"Unexpected pure_MDP Y shape: {Y.shape}")

# Decision days only
days = [0, 1, 2]

# Keep states {4,5,7,8}
state_idx = [4, 5, 7, 8]

# SAFE slicing (no advanced-index broadcasting issue)
Q = np.take(Y, state_idx, axis=0)  # (4, 2, 4, 4)
Q = np.take(Q, days, axis=2)       # (4, 2, 3, 4)

# reshape state axis -> energy_self x energy_other
# state order [4,5,7,8] maps to [[(1,1),(1,2)], [(2,1),(2,2)]]
Q = Q.reshape(2, 2, 2, 3, 4)
# dims: (e_self, e_other, weather, day, outcome)

iR, iS, iT, iP = 0, 1, 2, 3

# Broadcast beliefs
b = b_sa_mean[:, :, None, None, None, None]  # (subj, agent, 1,1,1,1)

Q_R = Q[None, None, :, :, :, :, iR]
Q_S = Q[None, None, :, :, :, :, iS]
Q_T = Q[None, None, :, :, :, :, iT]
Q_P = Q[None, None, :, :, :, :, iP]

# ------------------------------------------------------------
# AXIS DOMINANCE FUNCTION
# ------------------------------------------------------------

def axis_importance(delta):

    arr = np.asarray(delta)

    total_var = float(np.var(arr))

    if total_var <= 0 or not np.isfinite(total_var):
        return dict(
            energy_self=np.nan,
            energy_other=np.nan,
            weather=np.nan,
            day=np.nan,
            total_var=np.nan,
        )

    es_means = arr.mean(axis=(1,2,3))
    eo_means = arr.mean(axis=(0,2,3))
    w_means  = arr.mean(axis=(0,1,3))
    d_means  = arr.mean(axis=(0,1,2))

    return dict(
        energy_self=float(np.var(es_means))/total_var,
        energy_other=float(np.var(eo_means))/total_var,
        weather=float(np.var(w_means))/total_var,
        day=float(np.var(d_means))/total_var,
        total_var=total_var,
    )

# ------------------------------------------------------------
# OUTCOME TABLES
# ------------------------------------------------------------

Q_R = Q[:,:,:,:,iR]
Q_S = Q[:,:,:,:,iS]
Q_T = Q[:,:,:,:,iT]
Q_P = Q[:,:,:,:,iP]

# ------------------------------------------------------------
# BELIEF LINSPACE
# ------------------------------------------------------------

belief_grid = np.linspace(
    0.0,
    1.0,
    201
)

rows = []

for b in belief_grid:

    Q_coop = b * Q_R + (1.0 - b) * Q_S

    Q_def = b * Q_T + (1.0 - b) * Q_P

    DeltaQ = Q_coop - Q_def

    imp = axis_importance(DeltaQ)

    rows.append(
        dict(
            belief=b,
            **imp
        )
    )

lin_df = pd.DataFrame(rows)

print("\n=== Belief Linspace Summary ===")
print(lin_df)

# ------------------------------------------------------------
# DOMINANT FEATURE TRANSITIONS
# ------------------------------------------------------------

feature_cols = [
    "energy_self",
    "energy_other",
    "weather",
    "day"
]

lin_df["dominant_feature"] = (
    lin_df[feature_cols]
    .idxmax(axis=1)
)

print("\nDominant features across belief range:")
print(
    lin_df["dominant_feature"]
    .value_counts()
)

# ------------------------------------------------------------
# PLOT 1
# Feature importance trajectories
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8,6))

ax.plot(
    lin_df["belief"],
    lin_df["weather"],
    linewidth=4,
    label="Weather"
)

ax.plot(
    lin_df["belief"],
    lin_df["energy_self"],
    linewidth=4,
    label="Energy Self"
)

ax.plot(
    lin_df["belief"],
    lin_df["energy_other"],
    linewidth=4,
    label="Energy Other"
)

ax.plot(
    lin_df["belief"],
    lin_df["day"],
    linewidth=4,
    label="Day"
)

ax.set_xlabel(
    "Belief",
    fontsize=20,

)

ax.set_ylabel(
    "Variance Fraction",
    fontsize=20,

)

ax.set_title(
    "Policy Geometry Across Belief States",
    fontsize=22,

)

ax.set_ylim(0,1)

ax.tick_params(
    axis='both',
    labelsize=15
)

ax.grid(
    alpha=0.3,
    linestyle="--"
)

ax.legend(
    fontsize=14,
    frameon=False
)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# PLOT 2
# Winner-takes-all phase diagram
# ------------------------------------------------------------

feature_map = {
    "weather":0,
    "energy_self":1,
    "energy_other":2,
    "day":3
}

winner = (
    lin_df["dominant_feature"]
    .map(feature_map)
    .values
)

fig, ax = plt.subplots(figsize=(8,2))

ax.scatter(
    lin_df["belief"],
    winner,
    s=30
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
    fontsize=18,

)

ax.set_title(
    "Dominant Feature Across Belief States",
    fontsize=20,

)

plt.tight_layout()
plt.show()

# ==============================================================================
# BELIEF LINSPACE POLICY GEOMETRY
# ==============================================================================
#
# Policy-space version
#
# DeltaQ(b)
# = b(QR-QT) + (1-b)(QS-QP)
#
# Policy = sigmoid(beta * DeltaQ)
#
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# POLICY TRANSFORM
# ------------------------------------------------------------

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

# ------------------------------------------------------------
# AXIS DOMINANCE FUNCTION
# ------------------------------------------------------------

def axis_importance(arr):

    arr = np.asarray(arr)

    total_var = float(np.var(arr))

    if total_var <= 0 or not np.isfinite(total_var):
        return dict(
            energy_self=np.nan,
            energy_other=np.nan,
            weather=np.nan,
            day=np.nan,
            total_var=np.nan,
        )

    es_means = arr.mean(axis=(1,2,3))
    eo_means = arr.mean(axis=(0,2,3))
    w_means  = arr.mean(axis=(0,1,3))
    d_means  = arr.mean(axis=(0,1,2))

    return dict(
        energy_self=float(np.var(es_means))/total_var,
        energy_other=float(np.var(eo_means))/total_var,
        weather=float(np.var(w_means))/total_var,
        day=float(np.var(d_means))/total_var,
        total_var=total_var,
    )

# ------------------------------------------------------------
# OUTCOME TABLES
# ------------------------------------------------------------

Q_R = Q[:,:,:,:,iR]
Q_S = Q[:,:,:,:,iS]
Q_T = Q[:,:,:,:,iT]
Q_P = Q[:,:,:,:,iP]

# ------------------------------------------------------------
# BELIEF GRID
# ------------------------------------------------------------

belief_grid = np.linspace(
    0.0,
    1.0,
    201
)

# ------------------------------------------------------------
# POLICY TEMPERATURE
# ------------------------------------------------------------

beta = 20.0

# ------------------------------------------------------------
# COMPUTE POLICY GEOMETRY
# ------------------------------------------------------------

rows = []

for b in belief_grid:

    Q_coop = b * Q_R + (1.0 - b) * Q_S

    Q_def = b * Q_T + (1.0 - b) * Q_P

    DeltaQ = Q_coop - Q_def

    Policy = sigmoid(beta * DeltaQ)

    imp = axis_importance(Policy)

    rows.append(
        dict(
            belief=b,
            **imp
        )
    )

policy_df = pd.DataFrame(rows)

print("\n=== POLICY GEOMETRY SUMMARY ===")
print(policy_df.head())

# ------------------------------------------------------------
# DOMINANT FEATURE
# ------------------------------------------------------------

feature_cols = [
    "energy_self",
    "energy_other",
    "weather",
    "day"
]

policy_df["dominant_feature"] = (
    policy_df[feature_cols]
    .idxmax(axis=1)
)

print("\nDominant feature counts:")
print(
    policy_df["dominant_feature"]
    .value_counts()
)

# ------------------------------------------------------------
# PLOT 1
# FEATURE TRAJECTORIES
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8,6))

ax.plot(
    policy_df["belief"],
    policy_df["weather"],
    linewidth=4,
    label="Weather"
)

ax.plot(
    policy_df["belief"],
    policy_df["energy_self"],
    linewidth=4,
    label="Energy Self"
)

ax.plot(
    policy_df["belief"],
    policy_df["energy_other"],
    linewidth=4,
    label="Energy Other"
)

ax.plot(
    policy_df["belief"],
    policy_df["day"],
    linewidth=4,
    label="Day"
)

ax.set_xlabel(
    "Belief",
    fontsize=20,

)

ax.set_ylabel(
    "Variance Fraction",
    fontsize=20,

)

ax.set_title(
    "Policy Space Geometry Across Belief States",
    fontsize=22,

)

ax.set_ylim(0,1)

ax.tick_params(
    axis='both',
    labelsize=15
)

ax.grid(
    alpha=0.3,
    linestyle="--"
)

ax.legend(
    fontsize=14,
    frameon=False
)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# PLOT 2
# DOMINANT FEATURE PHASE DIAGRAM
# ------------------------------------------------------------

feature_map = {
    "weather":0,
    "energy_self":1,
    "energy_other":2,
    "day":3
}

winner = (
    policy_df["dominant_feature"]
    .map(feature_map)
    .values
)

fig, ax = plt.subplots(figsize=(8,2))

ax.scatter(
    policy_df["belief"],
    winner,
    s=30
)

ax.set_yticks([0,1,2,3])

ax.set_yticklabels([
    "Weather",
    "Energy Self",
    "Energy Other",
    "Day"
])

ax.set_xlabel(
    "Belief",
    fontsize=18,

)

ax.set_title(
    "Dominant Policy Feature Across Belief States",
    fontsize=20,

)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# REPORT TRANSITION POINTS
# ------------------------------------------------------------

changes = (
    policy_df["dominant_feature"]
    != policy_df["dominant_feature"].shift()
)

transition_df = policy_df.loc[
    changes,
    ["belief", "dominant_feature"]
]

print("\n=== POLICY PHASE TRANSITIONS ===")
print(transition_df.to_string(index=False))

# %%
# %% ARBITRATION ANALYSIS: BELIEF × POLICY × DAY MODEL
""" ARBITRATION ANALYSIS: BELIEF × POLICY × DAY MODEL """
# ============================================================

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import pandas as pd

# ------------------------------------------------------------
# 1. DATA
# ------------------------------------------------------------

df = df_cmp.copy().reset_index(drop=True)

df["subj_idx"]  = df["subj_id"].astype("category").cat.codes.astype("int32")
df["agent_idx"] = df["agent_id"].astype("category").cat.codes.astype("int32")

y = df["participant_forages"].astype("int8").values
subj_idx  = df["subj_idx"].values
agent_idx = df["agent_idx"].values

n_subj   = df["subj_idx"].nunique()
n_agents = df["agent_idx"].nunique()

# ------------------------------------------------------------
# 2. FEATURES
# ------------------------------------------------------------

# Energy (standardized)
x_energy = zscore(df["current_energy_participant"].values)

# Weather (dummy coded: 0=bad, 1=good)
x_weather = df["weather_type"].astype("float32").values
W = x_weather[:, None]

n_weather = W.shape[1]

# Day (standardized)
x_day = zscore(df["day_idx"].values)

# ------------------------------------------------------------
# 3. MODEL
# ------------------------------------------------------------

with pm.Model(name="Belief_Policy_Day_Full") as model:

    # ----------------------------
    # Subject intercept
    # ----------------------------
    a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

    # ----------------------------
    # Latent belief (subject × agent)
    # ----------------------------
    mu_b    = pm.Normal("mu_b", 0.0, 1.0)
    sigma_b = pm.HalfNormal("sigma_b", 1.0)

    z_b = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj, n_agents))

    belief_sa = pm.Deterministic(
        "belief_sa",
        mu_b + sigma_b * z_b
    )

    belief = belief_sa[subj_idx, agent_idx]
    belief_c = belief - belief.mean()

    # ========================================================
    # MAIN EFFECTS
    # ========================================================

    beta_belief  = pm.Normal("beta_belief",  0.0, 1.0)
    beta_energy  = pm.Normal("beta_energy",  0.0, 1.0)
    beta_weather = pm.Normal("beta_weather", 0.0, 1.0, shape=n_weather)
    beta_day     = pm.Normal("beta_day",     0.0, 1.0)

    # ========================================================
    # TWO-WAY INTERACTIONS
    # ========================================================

    gamma_energy  = pm.Normal("gamma_energy",  0.0, 1.0)
    gamma_weather = pm.Normal("gamma_weather", 0.0, 1.0, shape=n_weather)

    delta_energy_day  = pm.Normal("delta_energy_day",  0.0, 1.0)
    delta_weather_day = pm.Normal("delta_weather_day", 0.0, 1.0, shape=n_weather)

    # ========================================================
    # THREE-WAY INTERACTIONS (CRITICAL)
    # ========================================================

    theta_energy = pm.Normal("theta_energy", 0.0, 1.0)
    theta_weather = pm.Normal("theta_weather", 0.0, 1.0, shape=n_weather)

    # ========================================================
    # SLOPES (observation-specific)
    # ========================================================

    energy_slope = (
        beta_energy
        + gamma_energy * belief_c
        + delta_energy_day * x_day
        + theta_energy * belief_c * x_day
    )

    weather_slope = (
        beta_weather
        + gamma_weather * belief_c[:, None]
        + delta_weather_day * x_day[:, None]
        + theta_weather * belief_c[:, None] * x_day[:, None]
    )

    weather_term = pt.sum(W * weather_slope, axis=1)

    # ========================================================
    # LINEAR PREDICTOR
    # ========================================================

    logits = (
        a_s[subj_idx]
        + beta_belief * belief_c
        + beta_day * x_day
        + energy_slope * x_energy
        + weather_term
    )

    pm.Bernoulli("y", logit_p=logits, observed=y)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------
    idata_full = sample_standardized_nuts(model=model)

idata_full = pm.to_inference_data(idata_full, model=model)
idata_full = pm.compute_log_likelihood(idata_full, model=model)

print("✓ Belief × Policy × Day model fitted.")

interaction_summary = az.summary(
    idata_full,
    var_names=[
        v for v in idata_full.posterior.data_vars
        if any(k in v for k in [
            "beta_belief",
            "beta_energy",
            "gamma_energy",
            "delta_energy_day",
            "theta_energy",
            "beta_weather",
            "gamma_weather",
            "delta_weather_day",
  
dP_VCat_REV['deltaQ']
          "theta_weather",
            "beta_day"
        ])
    ],
    hdi_prob=0.95
)

interaction_summary.to_csv("full_model_rep.csv"deltaQ", index=True)
print("✓ Exported full model summary to full_model_rep.csv")

# %% Arbitration Analysis Results
""" Arbitration Analysis Results """
# Plot results arbitration analysis
# ------------------------------------------------------------
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.labelsize": 20,
    "axes.titlesize": 22,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})

# Load summary source robustly
summary_candidates = ["full_model.csv", "full_model_rep.csv"]
summary_path = next((p for p in summary_candidates if os.path.exists(p)), None)

if summary_path is not None:
    df = pd.read_csv(summary_path)
    print(f"✓ Loaded full model summary from {summary_path}")
elif "interaction_summary" in globals():
    df = interaction_summary.reset_index().rename(columns={"index": "term"})
    print("✓ Loaded full model summary from in-memory `interaction_summary`")
else:
    raise FileNotFoundError(
        "Could not find a full-model summary table. "
        "Expected one of: full_model.csv, full_model_rep.csv. "
        "Run the full model fit block first."
    )

# Detect label column automatically
label_col = df.columns[0]

raw_labels = df[label_col].astype(str).values
means = df["mean"].values
hdi_lower = df["hdi_2.5%"].values
hdi_upper = df["hdi_97.5%"].values

rename_map = {
    "Belief_Policy_Day_Full::beta_belief": "Belief (Main Effect)",
    "Belief_Policy_Day_Full::beta_energy": "Energy (Main Effect)",
    "Belief_Policy_Day_Full::beta_weather[0]": "Weather (Main Effect)",
    "Belief_Policy_Day_Full::beta_day": "Day (Main Effect)",
    "Belief_Policy_Day_Full::gamma_energy": "Belief × Energy",
    "Belief_Policy_Day_Full::gamma_weather[0]": "Belief × Weather",
    "Belief_Policy_Day_Full::delta_energy_day": "Energy × Day",
    "Belief_Policy_Day_Full::delta_weather_day[0]": "Weather × Day",
    "Belief_Policy_Day_Full::theta_energy": "Belief × Energy × Day",
    "Belief_Policy_Day_Full::theta_weather[0]": "Belief × Weather × Day",
}

labels = [rename_map.get(lbl, lbl) for lbl in raw_labels]

# Main effects first
is_main = np.array(["(Main Effect)" in lbl for lbl in labels])
order = np.r_[np.where(is_main)[0], np.where(~is_main)[0]]

labels = [labels[i] for i in order]
means = means[order]
hdi_lower = hdi_lower[order]
hdi_upper = hdi_upper[order]

# Plot
fig, ax = plt.subplots(figsize=(12, 6))
y_pos = np.arange(len(labels))

for i in range(len(labels)):
    ax.hlines(
        y=y_pos[i],
        xmin=hdi_lower[i],
        xmax=hdi_upper[i],
        color="#2ecc71",
        linewidth=2,
        alpha=0.65
    )

ax.scatter(
    means,
    y_pos,
    color="#2ecc71",
    edgecolor="black",
    s=140,
    linewidth=1.8,
    zorder=3
)

ax.axvline(0, linestyle="--", color="gray", linewidth=1.5, alpha=0.8)

ax.set_yticks(y_pos)
ax.set_yticklabels(labels)
ax.invert_yaxis()  # first entries at top

ax.set_xlabel("Coefficient Estimate (95% HDI)")
ax.set_title("Belief × Policy × Day Model")
ax.tick_params(axis="both", which="major", labelsize=15)
ax.grid(axis="x", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()

# %% Visualize Arbitration Analysis Interactions
""" Visualize Arbitration Analysis Interactions """
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit, logit
import arviz as az

# ------------------------------------------------------------
# Styling (identical to histogram template)
# ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.labelsize": 20,
    "axes.titlesize": 22,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "axes.linewidth": 1.5,
})

# ------------------------------------------------------------
# Helper: extract posterior variable, collapsing chain/draw
# ------------------------------------------------------------

posterior = idata_full.posterior

def _get_var(base_name):
    for v in posterior.data_vars:
        if v.endswith(base_name):
            arr = posterior[v].values
            if arr.ndim <= 1:
                return arr.reshape(-1)
            return arr.reshape(-1, *arr.shape[2:])
    raise ValueError(f"{base_name} not found in posterior")

def _squeeze_weather(arr):
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    return arr

# ------------------------------------------------------------
# Extract posterior samples
# ------------------------------------------------------------

beta_belief = _get_var("beta_belief")
beta_energy = _get_var("beta_energy")
gamma_energy = _get_var("gamma_energy")
delta_energy_day = _get_var("delta_energy_day")
theta_energy = _get_var("theta_energy")

beta_weather = _squeeze_weather(_get_var("beta_weather"))
gamma_weather = _squeeze_weather(_get_var("gamma_weather"))
delta_weather_day = _squeeze_weather(_get_var("delta_weather_day"))
theta_weather = _squeeze_weather(_get_var("theta_weather"))

beta_day = _get_var("beta_day")

belief_samples = _get_var("belief_sa")
belief_mean_logit = belief_samples.mean()

# ------------------------------------------------------------
# Grids
# ------------------------------------------------------------

belief_grid = np.linspace(0.05, 0.95, 80)
belief_grid_logit = logit(belief_grid)

fit_df = df_cmp
energy_levels_orig = np.array([1.0, 2.0])
energy_mu = fit_df["current_energy_participant"].mean()
energy_sd = fit_df["current_energy_participant"].std()
energy_levels_z = (energy_levels_orig - energy_mu) / energy_sd

day_levels_orig = np.array([1.0, 2.0, 3.0])
day_mu = fit_df["day_idx"].mean()
day_sd = fit_df["day_idx"].std()
day_levels_z = ((day_levels_orig - 1.0) - day_mu) / day_sd

weather_levels_orig = np.array([0.0, 1.0])
weather_mu = fit_df["weather_type"].mean()
weather_sd = fit_df["weather_type"].std()
weather_levels_z = (weather_levels_orig - weather_mu) / weather_sd

b_c = belief_grid_logit

# ============================================================
# FIGURE 1 - MAIN BELIEF EFFECT
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

logits = beta_belief[:, None] * b_c
prob = expit(logits)

mean_prob = prob.mean(axis=0)
hdi = az.hdi(prob, hdi_prob=0.95)

ax.plot(belief_grid, mean_prob, color="#3498db", linewidth=3)
ax.fill_between(belief_grid, hdi[:, 0], hdi[:, 1], alpha=0.3, color="#3498db")

ax.set_xlabel("Belief (Cooperation Probability)")
ax.set_ylabel("P(Forage)")
ax.set_title("Main Effect of Belief")
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig1_main_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 2 - BELIEF x ENERGY
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

for E_val, col, lab in zip(
    energy_levels_z,
    ["#e74c3c", "#2ecc71"],
    ["Energy 1 (low)", "Energy 2 (high)"]
):
    slope = beta_energy[:, None] + gamma_energy[:, None] * b_c
    logits = beta_belief[:, None] * b_c + slope * E_val
    prob = expit(logits)

    mean_prob = prob.mean(axis=0)
    hdi = az.hdi(prob, hdi_prob=0.95)

    ax.plot(belief_grid, mean_prob, linewidth=3, color=col, label=lab)
    ax.fill_between(belief_grid, hdi[:, 0], hdi[:, 1], alpha=0.15, color=col)

ax.set_xlabel("Belief")
ax.set_ylabel("P(Forage)")
ax.set_title("Belief x Energy Interaction")
ax.legend(title="Energy Level (1 = low, 2 = high)")
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig2_belief_energy.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 3 - BELIEF x WEATHER
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

for W_val, col, lab in zip(
    weather_levels_z,
    ["#e74c3c", "#2ecc71"],
    ["Bad Weather", "Good Weather"]
):
    slope = beta_weather[:, None] + gamma_weather[:, None] * b_c
    logits = beta_belief[:, None] * b_c + slope * W_val
    prob = expit(logits)

    mean_prob = prob.mean(axis=0)
    hdi = az.hdi(prob, hdi_prob=0.95)

    ax.plot(belief_grid, mean_prob, linewidth=3, color=col, label=lab)
    ax.fill_between(belief_grid, hdi[:, 0], hdi[:, 1], alpha=0.15, color=col)

ax.set_xlabel("Belief")
ax.set_ylabel("P(Forage)")
ax.set_title("Belief x Weather Interaction")
ax.legend(title="Weather (0 = bad, 1 = good)")
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig3_belief_weather.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 4 - ENERGY POLICY RESTRUCTURING
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

for D_val, col, lab in zip(
    day_levels_z,
    ["#e74c3c", "#7f8c8d", "#3498db"],
    ["Day 1", "Day 2", "Day 3"]
):
    slope = (
        beta_energy[:, None]
        + gamma_energy[:, None] * b_c
        + delta_energy_day[:, None] * D_val
        + theta_energy[:, None] * b_c * D_val
    )

    mean_slope = slope.mean(axis=0)
    hdi = az.hdi(slope, hdi_prob=0.95)

    ax.plot(belief_grid, mean_slope, linewidth=3, color=col, label=lab)
    ax.fill_between(belief_grid, hdi[:, 0], hdi[:, 1], alpha=0.15, color=col)

ax.axhline(0, linestyle="--", color="black", linewidth=2)
ax.set_xlabel("Belief")
ax.set_ylabel("Energy Policy Weight (logit)")
ax.set_title("Belief x Day x Energy")
ax.legend(title="Day (1–3)")
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig4_energy_restructuring.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 5 - WEATHER POLICY RESTRUCTURING
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

for D_val, col, lab in zip(
    day_levels_z,
    ["#e74c3c", "#7f8c8d", "#3498db"],
    ["Day 1", "Day 2", "Day 3"]
):
    slope = (
        beta_weather[:, None]
        + gamma_weather[:, None] * b_c
        + delta_weather_day[:, None] * D_val
        + theta_weather[:, None] * b_c * D_val
    )

    mean_slope = slope.mean(axis=0)
    hdi = az.hdi(slope, hdi_prob=0.95)

    ax.plot(belief_grid, mean_slope, linewidth=3, color=col, label=lab)
    ax.fill_between(belief_grid, hdi[:, 0], hdi[:, 1], alpha=0.15, color=col)

ax.axhline(0, linestyle="--", color="black", linewidth=2)
ax.set_xlabel("Belief")
ax.set_ylabel("Weather Policy Weight (logit)")
ax.set_title("Belief x Day x Weather")
ax.legend(title="Day (1–3)")
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig5_weather_restructuring.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 6 - POLICY IMPORTANCE VS BELIEF (DAY = MEAN)
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

beta_total_energy_draws = beta_energy[:, None] + gamma_energy[:, None] * b_c
beta_total_weather_draws = beta_weather[:, None] + gamma_weather[:, None] * b_c

energy_importance_draws = np.abs(beta_total_energy_draws)
weather_importance_draws = np.abs(beta_total_weather_draws)

energy_mean = np.mean(energy_importance_draws, axis=0)
energy_hdi = az.hdi(energy_importance_draws, hdi_prob=0.95)

weather_mean = np.mean(weather_importance_draws, axis=0)
weather_hdi = az.hdi(weather_importance_draws, hdi_prob=0.95)

ax.plot(belief_grid, energy_mean, color="#e74c3c", linewidth=3, label="Energy Importance")
ax.fill_between(belief_grid, energy_hdi[:, 0], energy_hdi[:, 1], alpha=0.2, color="#e74c3c")

ax.plot(belief_grid, weather_mean, color="#2ecc71", linewidth=3, label="Weather Importance")
ax.fill_between(belief_grid, weather_hdi[:, 0], weather_hdi[:, 1], alpha=0.2, color="#2ecc71")

ax.set_xlabel("Belief")
ax.set_ylabel("|Policy Weight| (logit)")
ax.set_title("Policy Importance vs Belief (Day = Mean)")
ax.legend()
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig6_policy_importance_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 7 - RAW POLICY WEIGHTS VS BELIEF (DAY = MEAN)
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

energy_slope = beta_energy[:, None] + gamma_energy[:, None] * b_c
energy_mean = energy_slope.mean(axis=0)
energy_hdi = az.hdi(energy_slope, hdi_prob=0.95)

weather_slope = beta_weather[:, None] + gamma_weather[:, None] * b_c
weather_mean = weather_slope.mean(axis=0)
weather_hdi = az.hdi(weather_slope, hdi_prob=0.95)

ax.plot(belief_grid, energy_mean, color="#e74c3c", linewidth=3, label="Energy Weight")
ax.fill_between(belief_grid, energy_hdi[:, 0], energy_hdi[:, 1], alpha=0.2, color="#e74c3c")

ax.plot(belief_grid, weather_mean, color="#2ecc71", linewidth=3, label="Weather Weight")
ax.fill_between(belief_grid, weather_hdi[:, 0], weather_hdi[:, 1], alpha=0.2, color="#2ecc71")

ax.axhline(0, linestyle="--", color="black", linewidth=2)
ax.set_xlabel("Belief")
ax.set_ylabel("Policy Weight (logit)")
ax.set_title("Energy vs Weather Weight by Belief (Day = Mean)")
ax.legend()
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig7_policy_weights_vs_belief.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 8 - DAY-SENSITIVE POLICY IMPORTANCE VS BELIEF
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

day_colors = ["#e74c3c", "#7f8c8d", "#3498db"]
day_labels = ["Day 1", "Day 2", "Day 3"]

for D_val, col, lab in zip(day_levels_z, day_colors, day_labels):
    beta_total_energy_draws = (
        beta_energy[:, None]
        + gamma_energy[:, None] * b_c
        + delta_energy_day[:, None] * D_val
        + theta_energy[:, None] * b_c * D_val
    )

    beta_total_weather_draws = (
        beta_weather[:, None]
        + gamma_weather[:, None] * b_c
        + delta_weather_day[:, None] * D_val
        + theta_weather[:, None] * b_c * D_val
    )

    energy_importance_draws = np.abs(beta_total_energy_draws)
    weather_importance_draws = np.abs(beta_total_weather_draws)

    energy_mean = np.mean(energy_importance_draws, axis=0)
    energy_hdi = az.hdi(energy_importance_draws, hdi_prob=0.95)

    weather_mean = np.mean(weather_importance_draws, axis=0)
    weather_hdi = az.hdi(weather_importance_draws, hdi_prob=0.95)

    axes[0].plot(belief_grid, energy_mean, color=col, linewidth=3, label=lab)
    axes[0].fill_between(belief_grid, energy_hdi[:, 0], energy_hdi[:, 1], alpha=0.15, color=col)

    axes[1].plot(belief_grid, weather_mean, color=col, linewidth=3, label=lab)
    axes[1].fill_between(belief_grid, weather_hdi[:, 0], weather_hdi[:, 1], alpha=0.15, color=col)

axes[0].set_xlabel("Belief")
axes[0].set_ylabel("|Policy Weight| (logit)")
axes[0].set_title("Energy Importance by Day")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3, linestyle="--")

axes[1].set_xlabel("Belief")
axes[1].set_title("Weather Importance by Day")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig8_policy_importance_by_day.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# FIGURE 9 - DAY-SENSITIVE RAW POLICY WEIGHTS VS BELIEF
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for D_val, col, lab in zip(day_levels_z, day_colors, day_labels):
    energy_slope_day = (
        beta_energy[:, None]
        + gamma_energy[:, None] * b_c
        + delta_energy_day[:, None] * D_val
        + theta_energy[:, None] * b_c * D_val
    )

    weather_slope_day = (
        beta_weather[:, None]
        + gamma_weather[:, None] * b_c
        + delta_weather_day[:, None] * D_val
        + theta_weather[:, None] * b_c * D_val
    )

    energy_mean = energy_slope_day.mean(axis=0)
    energy_hdi = az.hdi(energy_slope_day, hdi_prob=0.95)

    weather_mean = weather_slope_day.mean(axis=0)
    weather_hdi = az.hdi(weather_slope_day, hdi_prob=0.95)

    axes[0].plot(belief_grid, energy_mean, color=col, linewidth=3, label=lab)
    axes[0].fill_between(belief_grid, energy_hdi[:, 0], energy_hdi[:, 1], alpha=0.15, color=col)

    axes[1].plot(belief_grid, weather_mean, color=col, linewidth=3, label=lab)
    axes[1].fill_between(belief_grid, weather_hdi[:, 0], weather_hdi[:, 1], alpha=0.15, color=col)

axes[0].axhline(0, linestyle="--", color="black", linewidth=2)
axes[1].axhline(0, linestyle="--", color="black", linewidth=2)

axes[0].set_xlabel("Belief")
axes[0].set_ylabel("Policy Weight (logit)")
axes[0].set_title("Energy Weight by Day")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3, linestyle="--")

axes[1].set_xlabel("Belief")
axes[1].set_title("Weather Weight by Day")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
# plt.savefig("fig9_policy_weights_by_day.png", dpi=300, bbox_inches="tight")
plt.show()

# %% FEATURE IMPORTANCE ALIGNMENT ANALYSIS
""" Compare normative vs empirical feature importance (energy vs weather) """
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import pearsonr
from scipy.special import expit

if "dat_REV" not in globals() or not isinstance(dat_REV, pd.DataFrame):
    raise RuntimeError("`dat_REV` is not available. Run data preparation first.")

if "idata_belief" not in globals() or idata_belief is None:
    raise RuntimeError("`idata_belief` is required for belief-weighted deltaQ computation.")

if "pure_MDP" not in globals():
    raise RuntimeError("`pure_MDP()` is not available. Run MDP block first.")

def _resolve_belief_var(post_obj):
    for candidate in ["belief_sa", "Belief_RE_model::belief_sa", "Belief_RE::belief_sa"]:
        if candidate in post_obj.data_vars:
            return candidate
    for v in post_obj.data_vars:
        if v.endswith("::belief_sa"):
            return v
    raise KeyError("Could not find `belief_sa` in idata_belief.posterior.")

df_fi = dat_REV.copy()

if "subj_idx" not in df_fi.columns:
    df_fi["subj_idx"] = df_fi["subj_id"].astype("category").cat.codes.astype(int)
if "agent_idx" not in df_fi.columns:
    df_fi["agent_idx"] = df_fi["agent_id"].astype("category").cat.codes.astype(int)

if "day_idx" not in df_fi.columns:
    if "current_day" not in df_fi.columns:
        raise RuntimeError("Need `day_idx` or `current_day` to compute belief-weighted deltaQ.")
    df_fi["day_idx"] = (df_fi["current_day"].astype(int) - 1).clip(0, 2)

state_for_q_col = "state_self" if "state_self" in df_fi.columns else "participant_state_start"

post_belief = idata_belief.posterior
belief_var_name = _resolve_belief_var(post_belief)
belief_sa = np.asarray(post_belief[belief_var_name].values)  # chain, draw, subj, agent
belief_mean = belief_sa.mean(axis=(0, 1))

Y, _ = pure_MDP()
days = [0, 1, 2]
Q = Y[:, :, days, :]

iR, iS, iT, iP = 0, 1, 2, 3

s_idx = df_fi[state_for_q_col].astype(int).values
w_idx = df_fi["weather_type"].astype(int).values
d_idx = df_fi["day_idx"].astype(int).values
subj_idx_vals = df_fi["subj_idx"].astype(int).values
agent_idx_vals = df_fi["agent_idx"].astype(int).values

if s_idx.min() < 0 or s_idx.max() >= Q.shape[0]:
    raise RuntimeError(f"State index out of bounds for Q table: min={s_idx.min()}, max={s_idx.max()}, Q_states={Q.shape[0]}")
if w_idx.min() < 0 or w_idx.max() >= Q.shape[1]:
    raise RuntimeError(f"Weather index out of bounds for Q table: min={w_idx.min()}, max={w_idx.max()}, Q_weather={Q.shape[1]}")
if d_idx.min() < 0 or d_idx.max() >= Q.shape[2]:
    raise RuntimeError(f"Day index out of bounds for Q table: min={d_idx.min()}, max={d_idx.max()}, Q_days={Q.shape[2]}")
if subj_idx_vals.min() < 0 or subj_idx_vals.max() >= belief_mean.shape[0]:
    raise RuntimeError("Subject index out of bounds for belief_mean.")
if agent_idx_vals.min() < 0 or agent_idx_vals.max() >= belief_mean.shape[1]:
    raise RuntimeError("Agent index out of bounds for belief_mean.")

b_obs = belief_mean[subj_idx_vals, agent_idx_vals]

Q_R = Q[s_idx, w_idx, d_idx, iR]
Q_S = Q[s_idx, w_idx, d_idx, iS]
Q_T = Q[s_idx, w_idx, d_idx, iT]
Q_P = Q[s_idx, w_idx, d_idx, iP]

Q_coop = b_obs * Q_R + (1.0 - b_obs) * Q_S
Q_def = b_obs * Q_T + (1.0 - b_obs) * Q_P

df_fi["deltaQ"] = (Q_coop - Q_def).astype(float)

required_cols_fi = [
    "subj_id",
    "agent_id",
    "participant_state_start",
    "weather_type",
    "participant_forages",
    "deltaQ",
]
missing_cols_fi = [c for c in required_cols_fi if c not in df_fi.columns]
if missing_cols_fi:
    raise RuntimeError(
        f"Missing required columns for feature-importance alignment: {missing_cols_fi}"
    )

eps = 1e-8
rows_fi = []
rows_fi_ps = []

def _sqdiff_importance(group_means):
    vals = np.asarray(group_means, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return 0.0
    return float((vals.max() - vals.min()) ** 2)

for (subj_id, agent_id), df_sa in df_fi.groupby(["subj_id", "agent_id"], sort=True):
    df_sa = df_sa.dropna(
        subset=[
            "participant_state_start",
            "weather_type",
            "participant_forages",
            "deltaQ",
        ]
    )
    if len(df_sa) == 0:
        continue

    deltaq_energy_means = (
        df_sa.groupby("participant_state_start")["deltaQ"].mean().values.astype(float)
    )
    deltaq_weather_means = (
        df_sa.groupby("weather_type")["deltaQ"].mean().values.astype(float)
    )

    forage_energy_means = (
        df_sa.groupby("participant_state_start")["participant_forages"].mean().values.astype(float)
    )
    forage_weather_means = (
        df_sa.groupby("weather_type")["participant_forages"].mean().values.astype(float)
    )

    imp_value_energy = _sqdiff_importance(deltaq_energy_means)
    imp_value_weather = _sqdiff_importance(deltaq_weather_means)

    imp_emp_energy = _sqdiff_importance(forage_energy_means)
    imp_emp_weather = _sqdiff_importance(forage_weather_means)

    fi_value = imp_value_energy / (imp_value_energy + imp_value_weather + eps)
    fi_emp = imp_emp_energy / (imp_emp_energy + imp_emp_weather + eps)

    if np.isfinite(fi_value) and np.isfinite(fi_emp):
        rows_fi.append(
            {
                "subj_id": subj_id,
                "agent_id": agent_id,
                "FI_value": fi_value,
                "FI_emp": fi_emp,
            }
        )

    # Policy-space pipeline: softmax transform of deltaQ with beta=20
    pi_soft = expit(20.0 * df_sa["deltaQ"].values.astype(float))
    pi_df = df_sa.copy()
    pi_df["pi_soft"] = pi_soft

    pi_energy_means = (
        pi_df.groupby("participant_state_start")["pi_soft"].mean().values.astype(float)
    )
    pi_weather_means = (
        pi_df.groupby("weather_type")["pi_soft"].mean().values.astype(float)
    )

    imp_value_energy_ps = _sqdiff_importance(pi_energy_means)
    imp_value_weather_ps = _sqdiff_importance(pi_weather_means)
    fi_value_ps = imp_value_energy_ps / (imp_value_energy_ps + imp_value_weather_ps + eps)

    if np.isfinite(fi_value_ps) and np.isfinite(fi_emp):
        rows_fi_ps.append(
            {
                "subj_id": subj_id,
                "agent_id": agent_id,
                "FI_policy": fi_value_ps,
                "FI_emp": fi_emp,
            }
        )

fi_alignment_df = pd.DataFrame(rows_fi)

if len(fi_alignment_df) < 3:
    raise RuntimeError(
        "Need at least 3 valid subject×agent points for FI alignment analysis."
    )

x = fi_alignment_df["FI_value"].values.astype(float)
y = fi_alignment_df["FI_emp"].values.astype(float)

r_val, p_val = pearsonr(x, y)

X = sm.add_constant(x)
fi_model = sm.OLS(y, X).fit(
    cov_type="cluster",
    cov_kwds={"groups": fi_alignment_df["subj_id"]}
)

print("=" * 70)
print("FEATURE IMPORTANCE ALIGNMENT ANALYSIS")
print("=" * 70)
print(f"n subject×agent pairs: {len(fi_alignment_df)}")
print(f"Pearson r = {r_val:.4f}, p = {p_val:.4e}")
print(fi_model.summary())

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(
    x,
    y,
    s=90,
    alpha=0.65,
    color="#3498db",
    edgecolor="black",
    linewidth=1.0,
    label="Subject–Agent pairs",
)

x_line = np.linspace(np.min(x), np.max(x), 100)
y_line = fi_model.params[0] + fi_model.params[1] * x_line
ax.plot(
    x_line,
    y_line,
    color="#e74c3c",
    linewidth=2.5,
    label=rf"$\it{{\beta}}$ = {fi_model.params[1]:.2f}, p = {fi_model.pvalues[1]:.2f}",
)

ax.set_xlabel(r"Normative Feature Importance ($FI_{value}$)")
ax.set_ylabel(r"Empirical Feature Importance ($FI_{emp}$)")
ax.set_title("Value-Space Normative vs Empirical Feature Importance")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True)

plt.tight_layout()
plt.show()

# -------- Policy-space version (beta=20 on deltaQ) --------

fi_alignment_ps_df = pd.DataFrame(rows_fi_ps)

if len(fi_alignment_ps_df) < 3:
    raise RuntimeError(
        "Need at least 3 valid subject×agent points for FI policy-space alignment analysis."
    )

x_ps = fi_alignment_ps_df["FI_policy"].values.astype(float)
y_ps = fi_alignment_ps_df["FI_emp"].values.astype(float)

r_val_ps, p_val_ps = pearsonr(x_ps, y_ps)

X_ps = sm.add_constant(x_ps)
fi_model_ps = sm.OLS(y_ps, X_ps).fit(
    cov_type="cluster",
    cov_kwds={"groups": fi_alignment_ps_df["subj_id"]}
)

print("=" * 70)
print("FEATURE IMPORTANCE ALIGNMENT ANALYSIS (POLICY SPACE, beta=20)")
print("=" * 70)
print(f"n subject×agent pairs: {len(fi_alignment_ps_df)}")
print(f"Pearson r = {r_val_ps:.4f}, p = {p_val_ps:.4e}")
print(fi_model_ps.summary())

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(
    x_ps,
    y_ps,
    s=90,
    alpha=0.65,
    color="#1abc9c",
    edgecolor="black",
    linewidth=1.0,
    label="Subject–Agent pairs",
)

x_line_ps = np.linspace(np.min(x_ps), np.max(x_ps), 100)
y_line_ps = fi_model_ps.params[0] + fi_model_ps.params[1] * x_line_ps
ax.plot(
    x_line_ps,
    y_line_ps,
    color="#8e44ad",
    linewidth=2.5,
    label=rf"$\it{{\beta}}$ = {fi_model_ps.params[1]:.2f}, p = {fi_model_ps.pvalues[1]:.2f}",
)

ax.set_xlabel(r"Normative Feature Importance ($FI_{policy}$)")
ax.set_ylabel(r"Empirical Feature Importance ($FI_{emp}$)")
ax.set_title("Policy-Space Normative vs Empirical Feature Importance")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True)

plt.tight_layout()
plt.show()

# %% FEATURE IMPORTANCE ALIGNMENT ANALYSIS (SPEARMAN)
""" Spearman rank-alignment for normative vs empirical feature importance """
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import spearmanr
from scipy.special import expit

print("=" * 70)
print("FEATURE IMPORTANCE ALIGNMENT ANALYSIS (SPEARMAN, VALUE SPACE)")
print("=" * 70)

x_spear = fi_alignment_df["FI_value"].values.astype(float)
y_spear = fi_alignment_df["FI_emp"].values.astype(float)

valid_spear = np.isfinite(x_spear) & np.isfinite(y_spear)
x_spear = x_spear[valid_spear]
y_spear = y_spear[valid_spear]

if x_spear.size != y_spear.size or x_spear.size < 3:
    raise RuntimeError(
        f"Spearman value-space needs matched vectors with n>=3; got n_x={x_spear.size}, n_y={y_spear.size}."
    )

rho_val, p_spear_val = spearmanr(x_spear, y_spear)
print(f"n subject×agent pairs: {len(fi_alignment_df)}")
print(f"Spearman rho = {rho_val:.4f}, p = {p_spear_val:.4e}")

x_rank = pd.Series(x_spear).rank(method="average").values.astype(float)
y_rank = pd.Series(y_spear).rank(method="average").values.astype(float)

X_rank = sm.add_constant(x_rank)
spear_model_val = sm.OLS(y_rank, X_rank).fit(
    cov_type="cluster",
    cov_kwds={"groups": fi_alignment_df["subj_id"]}
)

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(
    x_rank,
    y_rank,
    s=90,
    alpha=0.65,
    color="#3498db",
    edgecolor="black",
    linewidth=1.0,
    label="Subject–Agent pairs",
)

x_line_rank = np.linspace(np.min(x_rank), np.max(x_rank), 100)
y_line_rank = spear_model_val.params[0] + spear_model_val.params[1] * x_line_rank
ax.plot(
    x_line_rank,
    y_line_rank,
    color="#e74c3c",
    linewidth=2.5,
    label=rf"$\rho$ = {rho_val:.2f}, p = {spear_model_val.pvalues[1]:.2f}",
)

ax.set_xlabel(r"Rank Normative Feature Importance ($FI_{value}$)")
ax.set_ylabel(r"Rank Empirical Feature Importance ($FI_{emp}$)")
ax.set_title("Value-Space Rank Alignment (Spearman)")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True)

plt.tight_layout()
plt.show()

print("=" * 70)
print("FEATURE IMPORTANCE ALIGNMENT ANALYSIS (SPEARMAN, POLICY SPACE, beta=20)")
print("=" * 70)

x_ps_spear = fi_alignment_ps_df["FI_policy"].values.astype(float)
y_ps_spear = fi_alignment_ps_df["FI_emp"].values.astype(float)

valid_ps_spear = np.isfinite(x_ps_spear) & np.isfinite(y_ps_spear)
x_ps_spear = x_ps_spear[valid_ps_spear]
y_ps_spear = y_ps_spear[valid_ps_spear]

if x_ps_spear.size != y_ps_spear.size or x_ps_spear.size < 3:
    raise RuntimeError(
        f"Spearman policy-space needs matched vectors with n>=3; got n_x={x_ps_spear.size}, n_y={y_ps_spear.size}."
    )

rho_ps, p_spear_ps = spearmanr(x_ps_spear, y_ps_spear)
print(f"n subject×agent pairs: {len(fi_alignment_ps_df)}")
print(f"Spearman rho = {rho_ps:.4f}, p = {p_spear_ps:.4e}")

x_ps_rank = pd.Series(x_ps_spear).rank(method="dense").values.astype(float)
y_ps_rank = pd.Series(y_ps_spear).rank(method="dense").values.astype(float)

X_ps_rank = sm.add_constant(x_ps_rank)
spear_model_ps = sm.OLS(y_ps_rank, X_ps_rank).fit(
    cov_type="cluster",
    cov_kwds={"groups": fi_alignment_ps_df["subj_id"]}
)

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(
    x_ps_rank,
    y_ps_rank,
    s=90,
    alpha=0.65,
    color="#1abc9c",
    edgecolor="black",
    linewidth=1.0,
    label="Subject–Agent pairs",
)

x_line_ps_rank = np.linspace(np.min(x_ps_rank), np.max(x_ps_rank), 100)
y_line_ps_rank = spear_model_ps.params[0] + spear_model_ps.params[1] * x_line_ps_rank
ax.plot(
    x_line_ps_rank,
    y_line_ps_rank,
    color="#8e44ad",
    linewidth=2.5,
    label=rf"$\rho$ = {rho_ps:.2f}, p = {p_spear_ps:.2f}",
)

ax.set_xlabel(r"Rank Normative Feature Importance ($FI_{policy}$)")
ax.set_ylabel(r"Rank Empirical Feature Importance ($FI_{emp}$)")
ax.set_title("Policy-Space Rank Alignment (Spearman)")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True)

plt.tight_layout()
plt.show()

# %% VALUE-SPACE vs POLICY-SPACE ALIGNMENT ANALYSIS
"""
MAXIMAL NORMATIVE ALIGNMENT ANALYSIS (VALUE vs POLICY SPACE)

Rigorous alignment analysis comparing value-space (ΔQ) and policy-space (π)
predictors of participants' choices.
"""
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import ttest_rel, ttest_1samp

if "dat_REV" not in globals() or not isinstance(dat_REV, pd.DataFrame):
    raise RuntimeError("`dat_REV` is not available. Run data preparation first.")

required_align_cols = ["subj_id", "agent_id", "participant_forages"]
missing_align_cols = [c for c in required_align_cols if c not in dat_REV.columns]
if missing_align_cols:
    raise RuntimeError(f"Missing required columns for alignment analysis: {missing_align_cols}")

if "OP_V" in dat_REV.columns:
    value_col = "OP_V"
elif "deltaQ" in dat_REV.columns:
    value_col = "deltaQ"
else:
    raise RuntimeError(
        "No value-space predictor found. Expected `OP_V` or `deltaQ` in dat_REV."
    )

if "OP_C" not in dat_REV.columns:
    raise RuntimeError("Missing required policy-space predictor `OP_C` in dat_REV.")
policy_col = "OP_C"

base_cols = ["subj_id", "agent_id", "participant_forages", value_col, policy_col]

df_align = dat_REV[base_cols].copy()
df_align = df_align.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

df_align["y"] = (df_align["participant_forages"] > 0).astype(int)
df_align["value_norm"] = df_align[value_col].astype(float)
df_align["pi_norm"] = df_align[policy_col].astype(float)
df_align["cluster_id"] = (
    df_align["subj_id"].astype(str) + "_" + df_align["agent_id"].astype(str)
)

if df_align["y"].nunique() < 2:
    raise RuntimeError("Outcome has no variation after filtering; cannot fit GLMs.")

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _bic_llf(model_fit, n_obs):
    n_params = float(len(model_fit.params))
    return -2.0 * float(model_fit.llf) + n_params * np.log(float(n_obs))


def _mcfadden_r2(model_fit, ll_null):
    return 1.0 - (float(model_fit.llf) / float(ll_null))


def _safe_pair_logit_slope(group_df, predictor_col):
    if len(group_df) < 10:
        return np.nan
    if group_df["y"].nunique() < 2:
        return np.nan
    xx = group_df[predictor_col].astype(float).values
    yy = group_df["y"].astype(float).values
    if np.std(xx) == 0:
        return np.nan
    try:
        x_mat = sm.add_constant(xx)
        fit = sm.GLM(yy, x_mat, family=sm.families.Binomial()).fit()
        return float(fit.params[1])
    except Exception:
        return np.nan


def _safe_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _fisher_z(r):
    r = np.clip(np.asarray(r, dtype=float), -0.999999, 0.999999)
    return np.arctanh(r)


# ------------------------------------------------------------
# MODEL 1 — VALUE SPACE
# logit(P(forage)) = α + β * value_norm
# ------------------------------------------------------------
X_val = sm.add_constant(df_align["value_norm"].values)
y_val = df_align["y"].values

glm_val = sm.GLM(y_val, X_val, family=sm.families.Binomial()).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_align["cluster_id"].values}
)

# ------------------------------------------------------------
# MODEL 2 — POLICY SPACE
# logit(P(forage)) = α + β * pi_norm
# ------------------------------------------------------------
X_pol = sm.add_constant(df_align["pi_norm"].astype(float).values)
y_pol = df_align["y"].values

glm_pol = sm.GLM(y_pol, X_pol, family=sm.families.Binomial()).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_align["cluster_id"].values}
)

# ------------------------------------------------------------
# Model comparison: AIC, BIC(llf), McFadden R², ΔAIC
# ------------------------------------------------------------
X_null = np.ones((len(df_align), 1), dtype=float)
glm_null = sm.GLM(y_val, X_null, family=sm.families.Binomial()).fit()

val_r2_mcf = _mcfadden_r2(glm_val, glm_null.llf)
pol_r2_mcf = _mcfadden_r2(glm_pol, glm_null.llf)

val_bic = _bic_llf(glm_val, len(df_align))
pol_bic = _bic_llf(glm_pol, len(df_align))
delta_aic = float(glm_pol.aic - glm_val.aic)

print("=" * 70)
print("MAXIMAL NORMATIVE ALIGNMENT ANALYSIS (VALUE vs POLICY SPACE)")
print("=" * 70)
print("\nMODEL 1 — VALUE SPACE (ΔQ)")
print(glm_val.summary())
print("\nMODEL 2 — POLICY SPACE (π)")
print(glm_pol.summary())

model_cmp_df = pd.DataFrame(
    {
        "model": ["value_space_deltaQ", "policy_space_pi"],
        "AIC": [glm_val.aic, glm_pol.aic],
        "BIC_llf": [val_bic, pol_bic],
        "McFadden_R2": [val_r2_mcf, pol_r2_mcf],
    }
)
print("\n=== Model information criteria ===")
print(model_cmp_df.to_string(index=False, float_format=lambda z: f"{z:.4f}"))
print(f"ΔAIC (policy - value) = {delta_aic:.4f}")
if delta_aic > 10:
    print("Interpretation: strong evidence for value-space alignment (ΔAIC > 10).")
else:
    print("Interpretation: no strong ΔAIC>10 evidence favoring value-space.")

# ------------------------------------------------------------
# Subject × agent VALUE sensitivity (beta_value)
# ------------------------------------------------------------
rows_beta_val = []
for (sid, aid), g in df_align.groupby(["subj_id", "agent_id"], sort=True):
    rows_beta_val.append(
        {
            "subj_id": sid,
            "agent_id": aid,
            "n_trials": int(len(g)),
            "beta_value": _safe_pair_logit_slope(g, "value_norm"),
        }
    )

df_beta_value = pd.DataFrame(rows_beta_val)
df_beta_value = df_beta_value[df_beta_value["n_trials"] >= 10].copy()
df_beta_value = df_beta_value.replace([np.inf, -np.inf], np.nan).dropna(subset=["beta_value"])

if len(df_beta_value) < 3:
    raise RuntimeError("Not enough subject-agent pairs (n>=10 trials) for value sensitivity analysis.")

t_beta_val = ttest_1samp(df_beta_value["beta_value"].values, popmean=0.0)

# ------------------------------------------------------------
# Subject × agent POLICY sensitivity (beta_policy)
# ------------------------------------------------------------
rows_beta_pol = []
for (sid, aid), g in df_align.groupby(["subj_id", "agent_id"], sort=True):
    rows_beta_pol.append(
        {
            "subj_id": sid,
            "agent_id": aid,
            "n_trials": int(len(g)),
            "beta_policy": _safe_pair_logit_slope(g, "pi_norm"),
        }
    )

df_beta_policy = pd.DataFrame(rows_beta_pol)
df_beta_policy = df_beta_policy[df_beta_policy["n_trials"] >= 10].copy()
df_beta_policy = df_beta_policy.replace([np.inf, -np.inf], np.nan).dropna(subset=["beta_policy"])

beta_merged = pd.merge(
    df_beta_value[["subj_id", "agent_id", "beta_value"]],
    df_beta_policy[["subj_id", "agent_id", "beta_policy"]],
    on=["subj_id", "agent_id"],
    how="inner",
)
if len(beta_merged) < 3:
    raise RuntimeError("Not enough paired subject-agent slopes for beta comparison.")

t_beta_pair = ttest_rel(beta_merged["beta_value"].values, beta_merged["beta_policy"].values)

# ------------------------------------------------------------
# Subject-agent correlations + Fisher z paired test
# ------------------------------------------------------------
rows_align = []
for (sid, aid), g in df_align.groupby(["subj_id", "agent_id"], sort=True):
    yy = g["y"].astype(float).values
    r_val = _safe_corr(yy, g["value_norm"].values)
    r_pi = _safe_corr(yy, g["pi_norm"].values)
    rows_align.append(
        {
            "subj_id": sid,
            "agent_id": aid,
            "n_trials": int(len(g)),
            "r_value": r_val,
            "r_pi": r_pi,
        }
    )

alignment_pair_df = pd.DataFrame(rows_align)
alignment_pair_df = alignment_pair_df[alignment_pair_df["n_trials"] >= 10].copy()
alignment_pair_df = alignment_pair_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["r_value", "r_pi"])

if len(alignment_pair_df) < 3:
    raise RuntimeError("Not enough valid subject-agent correlations for Fisher-z test.")

alignment_pair_df["z_value"] = _fisher_z(alignment_pair_df["r_value"].values)
alignment_pair_df["z_pi"] = _fisher_z(alignment_pair_df["r_pi"].values)
z_test = ttest_rel(alignment_pair_df["z_value"].values, alignment_pair_df["z_pi"].values)

print("\n=== Subject-agent sensitivity and correlation analyses ===")
print(
    f"Value sensitivity (beta_value): mean={df_beta_value['beta_value'].mean():.4f}, "
    f"std={df_beta_value['beta_value'].std(ddof=1):.4f}, "
    f"one-sample t vs 0: t={t_beta_val.statistic:.4f}, p={t_beta_val.pvalue:.4e}, n={len(df_beta_value)}"
)
print(
    f"Paired slope test (beta_value vs beta_policy): t={t_beta_pair.statistic:.4f}, "
    f"p={t_beta_pair.pvalue:.4e}, n={len(beta_merged)}"
)
print(
    f"Paired Fisher-z test (z_value vs z_pi): t={z_test.statistic:.4f}, "
    f"p={z_test.pvalue:.4e}, n={len(alignment_pair_df)}"
)

# ------------------------------------------------------------
# VALUE calibration analysis (beta close to 1)
# ------------------------------------------------------------
beta_value_global = float(glm_val.params[1])
if np.isclose(beta_value_global, 1.0, atol=0.1):
    calibration_text = "β ≈ 1: well-calibrated value tracking"
elif beta_value_global < 1.0:
    calibration_text = "β < 1: compressed sensitivity to value"
else:
    calibration_text = "β > 1: exaggerated sensitivity to value"

print("\n=== Value calibration analysis ===")
print(f"Global value beta = {beta_value_global:.4f} -> {calibration_text}")

# ------------------------------------------------------------
# FIGURE 1 — Value-space alignment
# ------------------------------------------------------------
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
    }
)

fig, ax = plt.subplots(figsize=(9, 6))

df_plot_val = df_align.copy()
df_plot_val["dq_bin"] = pd.qcut(df_plot_val["value_norm"], q=20, duplicates="drop")
bin_val = (
    df_plot_val.groupby("dq_bin")
    .agg(deltaQ_mean=("value_norm", "mean"), forage_prob=("y", "mean"))
    .reset_index(drop=True)
)

ax.scatter(
    bin_val["deltaQ_mean"],
    bin_val["forage_prob"],
    s=95,
    alpha=0.75,
    color="#3498db",
    edgecolor="black",
    linewidth=1.0,
    label="Binned empirical forage probability",
)

x_grid_val = np.linspace(df_align["value_norm"].min(), df_align["value_norm"].max(), 250)
X_grid_val = sm.add_constant(x_grid_val)
y_hat_val = glm_val.predict(X_grid_val)

ax.plot(x_grid_val, y_hat_val, color="#e74c3c", linewidth=2.8, label="Logistic fit")
ax.set_xlabel(r"Normative Value Difference ($\Delta Q$)")
ax.set_ylabel("Forage Probability")
ax.set_title("FIGURE 1 — Value-Space Alignment")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# FIGURE 2 — Policy-space alignment
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))

df_plot_pol = df_align.copy()
df_plot_pol["pi_bin"] = pd.qcut(df_plot_pol["pi_norm"], q=20, duplicates="drop")
bin_pol = (
    df_plot_pol.groupby("pi_bin")
    .agg(pi_mean=("pi_norm", "mean"), forage_prob=("y", "mean"))
    .reset_index(drop=True)
)

ax.scatter(
    bin_pol["pi_mean"],
    bin_pol["forage_prob"],
    s=95,
    alpha=0.75,
    color="#3498db",
    edgecolor="black",
    linewidth=1.0,
    label="Binned empirical forage probability",
)

x_grid_pol = np.linspace(df_align["pi_norm"].min(), df_align["pi_norm"].max(), 250)
X_grid_pol = sm.add_constant(x_grid_pol)
y_hat_pol = glm_pol.predict(X_grid_pol)

ax.plot(x_grid_pol, y_hat_pol, color="#e74c3c", linewidth=2.8, label="Logistic fit")
ax.set_xlabel(r"Normative Policy Probability ($\pi$)")
ax.set_ylabel("Forage Probability")
ax.set_title("FIGURE 2 — Policy-Space Alignment")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# FIGURE 3 — Value sensitivity distribution
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))
ax.hist(
    df_beta_value["beta_value"].values,
    bins=20,
    color="#3498db",
    alpha=0.8,
    edgecolor="black",
    linewidth=0.9,
)
ax.axvline(0.0, color="#7f8c8d", linestyle="--", linewidth=1.8, label="Zero slope")
ax.axvline(1.0, color="#e74c3c", linestyle="-", linewidth=2.2, label="Calibration reference (β=1)")
ax.set_xlabel("Subject-Agent Value Sensitivity Slope (beta_value)")
ax.set_ylabel("Count")
ax.set_title("FIGURE 3 — Value Sensitivity Distribution")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True)

plt.tight_layout()
plt.show()

print("\nVALUE ALIGNMENT (ΔQ):")
print(f"  beta = {glm_val.params[1]:.4f}, p = {glm_val.pvalues[1]:.4e}, McFadden R² = {val_r2_mcf:.4f}")
print("POLICY ALIGNMENT (π):")
print(f"  beta = {glm_pol.params[1]:.4f}, p = {glm_pol.pvalues[1]:.4e}, McFadden R² = {pol_r2_mcf:.4f}")
print(f"ΔAIC (policy - value) = {delta_aic:.4f}")
print(f"Mean value sensitivity slope = {df_beta_value['beta_value'].mean():.4f}")

if (delta_aic > 10) and (val_r2_mcf > pol_r2_mcf):
    print("Interpretation: behavior aligns more strongly with value-space than policy-space.")
elif (delta_aic < -10) and (pol_r2_mcf > val_r2_mcf):
    print("Interpretation: behavior aligns more strongly with policy-space than value-space.")
else:
    print("Interpretation: evidence does not strongly separate value-space vs policy-space alignment.")

print(f"  value predictor column: {value_col}")
print(f"  policy predictor column: {policy_col}")

# %% NONLINEAR ALIGNMENT ANALYSIS (GAM ROBUSTNESS CHECK)
"""
Nonlinear alignment analysis between normative and empirical feature importance
using GAM smoothers with subject-cluster bootstrap confidence bands.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from pygam import LinearGAM, s
    _HAS_PYGAM = True
except Exception:
    _HAS_PYGAM = False
    print("pyGAM not installed. Install with: pip install pygam")

# ---------------------------------------------------------
# Extract useful GAM diagnostics
# ---------------------------------------------------------

def _extract_gam_metrics(gam):

    stats = gam.statistics_

    pseudo_r2 = stats.get("pseudo_r2", np.nan)
    if isinstance(pseudo_r2, dict):
        pseudo_r2 = pseudo_r2.get("explained_deviance", np.nan)

    dev_expl = stats.get("explained_deviance", np.nan)

    edof = np.sum(gam.statistics_["edof"]) if "edof" in stats else np.nan

    return float(pseudo_r2), float(dev_expl), float(edof)


# ---------------------------------------------------------
# Cluster bootstrap for GAM curve
# ---------------------------------------------------------

def _cluster_bootstrap_gam_curve(df, x_col, y_col, subj_col, x_grid, n_boot=500, seed=42):

    rng = np.random.default_rng(seed)

    subj_unique = np.unique(df[subj_col])
    boot_preds = []

    for _ in range(n_boot):

        sampled = rng.choice(subj_unique, size=len(subj_unique), replace=True)

        df_boot = pd.concat(
            [df[df[subj_col] == s] for s in sampled],
            ignore_index=True
        )

        xb = df_boot[x_col].values
        yb = df_boot[y_col].values

        valid = np.isfinite(xb) & np.isfinite(yb)

        xb = xb[valid]
        yb = yb[valid]

        if len(xb) < 10 or len(np.unique(xb)) < 4:
            continue

        try:

            gam = LinearGAM(s(0)).gridsearch(
                xb.reshape(-1,1),
                yb,
                progress=False
            )

            pred = gam.predict(x_grid.reshape(-1,1))

            boot_preds.append(pred)

        except Exception:
            continue

    if len(boot_preds) == 0:
        return None

    return np.vstack(boot_preds)


# ---------------------------------------------------------
# Run GAM alignment analysis
# ---------------------------------------------------------

def _run_alignment_gam(df_source, x_col, y_col, subj_col, title, xlabel):

    df = df_source[[x_col, y_col, subj_col]].copy()
    df = df.replace([np.inf,-np.inf],np.nan).dropna()

    if len(df) < 10:
        raise RuntimeError("Not enough data for GAM.")

    x = df[x_col].values
    y = df[y_col].values

    if len(np.unique(x)) < 4:
        raise RuntimeError("Too few unique predictor values.")

    # ----------------------------------
    # Fit tuned GAM
    # ----------------------------------

    gam = LinearGAM(s(0)).gridsearch(
        x.reshape(-1,1),
        y,
        progress=False
    )

    x_grid = np.linspace(x.min(), x.max(), 200)
    y_hat = gam.predict(x_grid.reshape(-1,1))

    # ----------------------------------
    # Cluster bootstrap CI
    # ----------------------------------

    boot = _cluster_bootstrap_gam_curve(
        df,
        x_col,
        y_col,
        subj_col,
        x_grid
    )

    if boot is not None:

        ci_low = np.percentile(boot,2.5,axis=0)
        ci_high = np.percentile(boot,97.5,axis=0)

    else:

        ci_low = None
        ci_high = None

    # ----------------------------------
    # Metrics
    # ----------------------------------

    pseudo_r2, dev_expl, edof = _extract_gam_metrics(gam)

    print("="*70)
    print(title)
    print("="*70)

    print(f"n subject-agent pairs: {len(df)}")
    print(f"Pseudo R²: {pseudo_r2:.4f}")
    print(f"Deviance explained: {dev_expl:.4f}")
    print(f"Effective DoF: {edof:.2f}")

    if boot is not None:
        print(f"Bootstrap curves retained: {boot.shape[0]}")
    else:
        print("Bootstrap failed")

    # ----------------------------------
    # Plot
    # ----------------------------------

    fig, ax = plt.subplots(figsize=(9,6))

    ax.scatter(
        x,
        y,
        s=90,
        alpha=0.65,
        color="#3498db",
        edgecolor="black",
        linewidth=1
    )

    if ci_low is not None:

        ax.fill_between(
            x_grid,
            ci_low,
            ci_high,
            color="#e74c3c",
            alpha=0.2,
            label="95% cluster bootstrap CI"
        )

    ax.plot(
        x_grid,
        y_hat,
        color="#e74c3c",
        linewidth=2.5,
        label="GAM smooth"
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Empirical Feature Importance ($FI_{emp}$)")

    ax.set_title(title)

    ax.grid(alpha=0.3, linestyle="--")
    ax.legend()

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# Run analyses
# ---------------------------------------------------------

if _HAS_PYGAM:

    if "fi_alignment_df" not in globals():
        raise RuntimeError("Run feature importance alignment first.")

    if "fi_alignment_ps_df" not in globals():
        raise RuntimeError("Run feature importance alignment first.")

    _run_alignment_gam(
        fi_alignment_df,
        "FI_value",
        "FI_emp",
        "subj_id",
        "NONLINEAR ALIGNMENT (GAM) — VALUE SPACE",
        r"Normative Feature Importance ($FI_{value}$)"
    )

    _run_alignment_gam(
        fi_alignment_ps_df,
        "FI_policy",
        "FI_emp",
        "subj_id",
        "NONLINEAR ALIGNMENT (GAM) — POLICY SPACE",
        r"Normative Feature Importance ($FI_{policy}$)"
)
# %% ADDITIONAL ANALYSES
""" ADDITIONAL ANALYSES """
# ============================================================

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import zscore, gaussian_kde
import arviz as az
from scipy.special import expit

posterior = idata_full.posterior

# ------------------------------------------------------------
# DATA PREP
# ------------------------------------------------------------

# Resolve analysis dataframe when running this section standalone
if "df_ana" not in globals() or df_ana is None:
    if "df_cmp" in globals() and isinstance(df_cmp, pd.DataFrame):
        df_ana = df_cmp.copy().reset_index(drop=True)
    elif "df" in globals() and isinstance(df, pd.DataFrame):
        df_ana = df.copy().reset_index(drop=True)
    else:
        raise RuntimeError("`df_ana` is not defined. Run the model data-prep block first.")

if "subj_idx" not in df_ana.columns:
    if "subj_id" not in df_ana.columns:
        raise RuntimeError("Missing subject identifier (`subj_id` or `subj_idx`).")
    df_ana["subj_idx"] = df_ana["subj_id"].astype("category").cat.codes.astype("int32")

if "agent_idx" not in df_ana.columns:
    if "agent_id" in df_ana.columns:
        df_ana["agent_idx"] = df_ana["agent_id"].astype("category").cat.codes.astype("int32")
    elif "agent_type" in df_ana.columns:
        df_ana["agent_idx"] = df_ana["agent_type"].astype("category").cat.codes.astype("int32")
    else:
        raise RuntimeError("Missing agent identifier (`agent_id`, `agent_type`, or `agent_idx`).")

if "day_idx" not in df_ana.columns:
    if "current_day" not in df_ana.columns:
        raise RuntimeError("Missing day information.")
    df_ana["day_idx"] = (df_ana["current_day"].astype(int) - 1).clip(0, 2)

subj_idx_ana = df_ana["subj_idx"].values
agent_idx_ana = df_ana["agent_idx"].values

# # ------------------------------------------------------------
# # POSTERIOR-DRAW ALIGNMENT (UNCERTAINTY PROPAGATION)
# # ------------------------------------------------------------

# def _resolve_post_var(posterior_obj, base_name):
#     if base_name in posterior_obj.data_vars:
#         return base_name
#     for var in posterior_obj.data_vars:
#         if var.endswith(f"::{base_name}"):
#             return var
#     raise KeyError(
#         f"Could not find posterior variable '{base_name}'. "
#         f"Available vars include: {list(posterior_obj.data_vars)[:20]}"
#     )

# def _flatten_draws(arr):
#     arr = np.asarray(arr)
#     if arr.ndim < 2:
#         raise RuntimeError(f"Expected posterior array with chain/draw dims, got shape {arr.shape}")
#     return arr.reshape((arr.shape[0] * arr.shape[1],) + arr.shape[2:])

# def _extract_draw_series(posterior_obj, base_name):
#     var_name = _resolve_post_var(posterior_obj, base_name)
#     flat = _flatten_draws(posterior_obj[var_name].values)
#     if flat.ndim == 1:
#         return flat
#     if flat.ndim == 2 and flat.shape[1] == 1:
#         return flat[:, 0]
#     return np.squeeze(flat)

# if "axis_importance" not in globals():
#     def axis_importance(delta):
#         arr = np.asarray(delta)
#         total_var = float(np.var(arr))
#         if total_var <= 0 or not np.isfinite(total_var):
#             return dict(weather=np.nan, day=np.nan, state=np.nan, total_var=total_var)

#         w_means = arr.mean(axis=(0, 2))
#         d_means = arr.mean(axis=(0, 1))
#         s_means = arr.mean(axis=(1, 2))

#         return dict(
#             weather=float(np.var(w_means)) / total_var,
#             day=float(np.var(d_means)) / total_var,
#             state=float(np.var(s_means)) / total_var,
#             total_var=total_var,
#         )

# posterior_full = idata_full.posterior
# posterior_belief = idata_belief.posterior if "idata_belief" in globals() else posterior_full

# belief_sa_draws = _flatten_draws(
#     posterior_belief[_resolve_post_var(posterior_belief, "belief_sa")].values
# )

# beta_energy_draws = _extract_draw_series(posterior_full, "beta_energy")
# gamma_energy_draws = _extract_draw_series(posterior_full, "gamma_energy")
# delta_energy_day_draws = _extract_draw_series(posterior_full, "delta_energy_day")
# theta_energy_draws = _extract_draw_series(posterior_full, "theta_energy")

# beta_weather_draws = _extract_draw_series(posterior_full, "beta_weather")
# gamma_weather_draws = _extract_draw_series(posterior_full, "gamma_weather")
# delta_weather_day_draws = _extract_draw_series(posterior_full, "delta_weather_day")
# theta_weather_draws = _extract_draw_series(posterior_full, "theta_weather")

# beta_weather_draws = np.squeeze(beta_weather_draws)
# gamma_weather_draws = np.squeeze(gamma_weather_draws)
# delta_weather_day_draws = np.squeeze(delta_weather_day_draws)
# theta_weather_draws = np.squeeze(theta_weather_draws)

# n_draws_target = 1000
# n_draws_use = int(min(
#     n_draws_target,
#     belief_sa_draws.shape[0],
#     beta_energy_draws.shape[0],
#     gamma_energy_draws.shape[0],
#     delta_energy_day_draws.shape[0],
#     theta_energy_draws.shape[0],
#     beta_weather_draws.shape[0],
#     gamma_weather_draws.shape[0],
#     delta_weather_day_draws.shape[0],
#     theta_weather_draws.shape[0],
# ))

# rng = np.random.default_rng(42)
# draw_idx_belief = rng.choice(belief_sa_draws.shape[0], size=n_draws_use, replace=False)
# draw_idx_full = rng.choice(beta_energy_draws.shape[0], size=n_draws_use, replace=False)

# df = df_ana
# x_day = zscore(df["day_idx"].values.astype(float))

# required_q_cols = {"R", "S", "Tpay", "P", "weather_type", "current_energy_participant", "day_idx"}
# if not required_q_cols.issubset(df_ana.columns):
#     raise RuntimeError(
#         "Missing required columns for uncertainty-propagation alignment: "
#         "R, S, Tpay, P, weather_type, current_energy_participant, day_idx"
#     )

# rt_diff = (df_ana["R"].values - df_ana["Tpay"].values).astype(float)
# sp_diff = (df_ana["S"].values - df_ana["P"].values).astype(float)

# group_info = []
# pair_surface_info = []
# for (s, a), df_sa in df_ana.groupby(["subj_idx", "agent_idx"], sort=True):
#     idx = df_sa.index.values
#     group_info.append((int(s), int(a), idx))

#     if "state_self" in df_sa.columns:
#         state_vals = df_sa["state_self"].astype(int).values
#     else:
#         state_vals = df_sa["current_energy_participant"].astype(int).values

#     weather_vals = df_sa["weather_type"].astype(int).values
#     day_vals = df_sa["day_idx"].astype(int).values

#     state_levels = np.array(sorted(np.unique(state_vals)), dtype=int)
#     state_map = {val: i for i, val in enumerate(state_levels)}
#     state_codes = np.array([state_map[v] for v in state_vals], dtype=int)

#     pair_surface_info.append(
#         dict(
#             state_codes=state_codes,
#             weather_vals=weather_vals,
#             day_vals=day_vals,
#             n_state=len(state_levels),
#         )
#     )

# n_pairs = len(group_info)
# norm_draw_mat = np.full((n_draws_use, n_pairs), np.nan, dtype=float)
# emp_draw_mat = np.full((n_draws_use, n_pairs), np.nan, dtype=float)

# alpha_alignment = np.full(n_draws_use, np.nan, dtype=float)
# beta_alignment = np.full(n_draws_use, np.nan, dtype=float)
# correlation_alignment = np.full(n_draws_use, np.nan, dtype=float)

# for k in range(n_draws_use):
#     belief_sa_k = belief_sa_draws[draw_idx_belief[k]]
#     belief_obs_k = belief_sa_k[subj_idx_ana, agent_idx_ana]
#     belief_prob_k = expit(belief_obs_k)

#     DeltaQ_k = belief_prob_k * rt_diff + (1.0 - belief_prob_k) * sp_diff
#     belief_c_k = belief_obs_k - belief_obs_k.mean()

#     energy_slope_k = (
#         beta_energy_draws[draw_idx_full[k]]
#         + gamma_energy_draws[draw_idx_full[k]] * belief_c_k
#         + delta_energy_day_draws[draw_idx_full[k]] * x_day
#         + theta_energy_draws[draw_idx_full[k]] * belief_c_k * x_day
#     )
#     weather_slope_k = (
#         beta_weather_draws[draw_idx_full[k]]
#         + gamma_weather_draws[draw_idx_full[k]] * belief_c_k
#         + delta_weather_day_draws[draw_idx_full[k]] * x_day
#         + theta_weather_draws[draw_idx_full[k]] * belief_c_k * x_day
#     )

#     for p_idx, (_, _, idx) in enumerate(group_info):
#         dq_sa = DeltaQ_k[idx]

#         meta = pair_surface_info[p_idx]
#         sum_arr = np.zeros((meta["n_state"], 2, 3), dtype=float)
#         cnt_arr = np.zeros((meta["n_state"], 2, 3), dtype=float)

#         np.add.at(sum_arr, (meta["state_codes"], meta["weather_vals"], meta["day_vals"]), dq_sa)
#         np.add.at(cnt_arr, (meta["state_codes"], meta["weather_vals"], meta["day_vals"]), 1.0)

#         if np.any(cnt_arr == 0):
#             continue

#         DeltaQ_surface = sum_arr / cnt_arr
#         imp = axis_importance(DeltaQ_surface)
#         norm_dom = imp["state"] - imp["weather"]
#         if not np.isfinite(norm_dom):
#             continue

#         belief_sa_local = belief_c_k[idx]
#         D_sa = x_day[idx]
#         emp_dom_k = np.mean(
#             (
#                 beta_energy_draws[draw_idx_full[k]]
#                 + gamma_energy_draws[draw_idx_full[k]] * belief_sa_local
#                 + delta_energy_day_draws[draw_idx_full[k]] * D_sa
#                 + theta_energy_draws[draw_idx_full[k]] * belief_sa_local * D_sa
#             )
#             -
#             (
#                 beta_weather_draws[draw_idx_full[k]]
#                 + gamma_weather_draws[draw_idx_full[k]] * belief_sa_local
#                 + delta_weather_day_draws[draw_idx_full[k]] * D_sa
#                 + theta_weather_draws[draw_idx_full[k]] * belief_sa_local * D_sa
#             )
#         )

#         norm_draw_mat[k, p_idx] = norm_dom
#         emp_draw_mat[k, p_idx] = emp_dom_k

#     valid_k = np.isfinite(norm_draw_mat[k]) & np.isfinite(emp_draw_mat[k])
#     if valid_k.sum() < 3:
#         continue

#     xk = norm_draw_mat[k, valid_k]
#     yk = emp_draw_mat[k, valid_k]
#     if np.var(xk) <= 1e-12:
#         continue

#     Xk = np.column_stack([np.ones_like(xk), xk])
#     params_k = np.linalg.lstsq(Xk, yk, rcond=None)[0]

#     alpha_alignment[k] = float(params_k[0])
#     beta_alignment[k] = float(params_k[1])
#     correlation_alignment[k] = float(np.corrcoef(xk, yk)[0, 1])

# valid_draws = np.isfinite(beta_alignment)
# if valid_draws.sum() < 20:
#     raise RuntimeError(
#         "Too few valid posterior draws for alignment regression. "
#         "Check subject-agent surface coverage."
#     )

# alpha_alignment = alpha_alignment[valid_draws]
# beta_alignment = beta_alignment[valid_draws]
# correlation_alignment = correlation_alignment[valid_draws]
# norm_draw_mat = norm_draw_mat[valid_draws]
# emp_draw_mat = emp_draw_mat[valid_draws]

# beta_hdi = az.hdi(beta_alignment, hdi_prob=0.95)

# print("=" * 70)
# print("Bayesian Normative Alignment")
# print("=" * 70)
# print(f"Posterior draws used: {len(beta_alignment)}")
# print(f"Mean alignment coefficient: {np.mean(beta_alignment):.4f}")
# print(f"95% HDI: [{beta_hdi[0]:.4f}, {beta_hdi[1]:.4f}]")
# print(f"P(beta_alignment > 0): {np.mean(beta_alignment > 0):.4f}")

# norm_diff = np.nanmean(norm_draw_mat, axis=0)
# policy_diff = np.nanmean(emp_draw_mat, axis=0)
    
# # ---- PLOT: Normative Arbitration ----
# fig, ax = plt.subplots(figsize=(9, 6))

# # Scatter plot
# ax.scatter(norm_diff, policy_diff,
#            s=100,
#            alpha=0.6,
#            color="#3498db",
#            edgecolor="black",
#            linewidth=1.5,
#            label="Subject–Agent Pairs")

# # Regression line with posterior uncertainty
# x_plot = np.linspace(norm_diff.min(), norm_diff.max(), 100)
# y_draws = alpha_alignment[:, None] + beta_alignment[:, None] * x_plot[None, :]
# y_pred = y_draws.mean(axis=0)
# y_hdi = az.hdi(y_draws, hdi_prob=0.95)

# ax.plot(
#     x_plot,
#     y_pred,
#     color="#e74c3c",
#     linewidth=3,
#     label=(
#         f"beta mean = {np.mean(beta_alignment):.3f}, "
#         f"P(beta>0) = {np.mean(beta_alignment > 0):.3f}"
#     ),
# )

# ax.fill_between(
#     x_plot,
#     y_hdi[:, 0],
#     y_hdi[:, 1],
#     alpha=0.2,
#     color="#e74c3c",
#     label="95% posterior band",
# )

# # Zero reference lines
# ax.axhline(0, color="black", linestyle="--", linewidth=1.5, alpha=0.5)
# ax.axvline(0, color="black", linestyle="--", linewidth=1.5, alpha=0.5)

# # Labels (now correctly aligned)
# ax.set_xlabel("Normative Feature Dominance\n(Energy − Weather)")
# ax.set_ylabel("Empirical Feature Dominance\n(Energy − Weather)")
# ax.set_title("Policy Arbitration Tracks Normative Importance")

# ax.legend(loc="best", frameon=True, shadow=True)
# ax.grid(alpha=0.3, linestyle="--")

# plt.tight_layout()
# plt.show()

# ---- TEST: Energy x AllD ----
# Simpler test: Is energy reliance stronger against the AllD agent?
try:
    print("=" * 70)
    print("TEST Energy-Heuristic Reliance Against AllD")
    print("=" * 70)

    required_simple_cols = [
        "participant_forages",
        "current_energy_participant",
        "weather_type",
        "day_idx",
        "agent_idx",
        "subj_idx",
    ]
    missing_simple_cols = [c for c in required_simple_cols if c not in df_ana.columns]
    if missing_simple_cols:
        raise RuntimeError(f"[Test 2] Missing required columns: {missing_simple_cols}")

    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    df_test2 = df_ana[required_simple_cols].dropna().copy()
    df_test2["allD"] = (df_test2["agent_idx"].astype(int) == 2).astype(int)

    # Standardized predictors
    df_test2["E_z"] = (
        df_test2["current_energy_participant"].astype(float)
        - df_test2["current_energy_participant"].astype(float).mean()
    ) / (df_test2["current_energy_participant"].astype(float).std() + 1e-8)

    df = df_test2
    x_weather = df["weather_type"].astype("float32").values
    df_test2["W"] = x_weather

    df = df_test2
    x_day = zscore(df["day_idx"].values)
    df_test2["D_z"] = x_day

    print(f"n_obs={len(df_test2)}, n_subj={df_test2['subj_idx'].nunique()}, n_agents={df_test2['agent_idx'].nunique()}")

    # Subject fixed-effects logistic regression
    # Key term: E_z:allD > 0 means stronger energy reliance against AllD.
    formula = "participant_forages ~ E_z + W + D_z + allD + E_z:allD + W:allD + C(subj_idx)"
    model_t2 = smf.glm(
        formula=formula,
        data=df_test2,
        family=sm.families.Binomial()
    ).fit()

    print("\nGLM summary:")
    print(model_t2.summary())

    def _get_term_stats(model_fit, candidates):
        for term in candidates:
            if term in model_fit.params.index:
                return (
                    float(model_fit.params[term]),
                    float(model_fit.pvalues[term]),
                    term,
                )
        return np.nan, np.nan, None

    coef_E_allD, p_E_allD, term_E = _get_term_stats(
        model_t2,
        ["E_z:allD", "allD:E_z", "E_z:allD[T.1]", "allD[T.1]:E_z"],
    )
    coef_W_allD, p_W_allD, term_W = _get_term_stats(
        model_t2,
        ["W:allD", "allD:W", "W:allD[T.1]", "allD[T.1]:W"],
    )

    print("\nKey coefficients:")
    term_E_label = term_E if term_E is not None else "E_z:allD"
    term_W_label = term_W if term_W is not None else "W:allD"
    print(f"  {term_E_label} = {coef_E_allD:.4f}, p = {p_E_allD:.4e}")
    print(f"  {term_W_label} = {coef_W_allD:.4f}, p = {p_W_allD:.4e}")

    if np.isfinite(coef_E_allD) and np.isfinite(p_E_allD):
        if p_E_allD < 0.05:
            direction = "positive" if coef_E_allD > 0 else "negative"
            print(f"\n✓ Significant E_z×AllD interaction detected ({direction}; p < 0.05).")
            if coef_E_allD > 0:
                print("  Interpretation: increased energy alignment against AllD.")
            else:
                print("  Interpretation: reversed energy alignment against AllD (relative to non-AllD).")
        else:
            print("\n✗ No significant E_z×AllD interaction (p ≥ 0.05).")
    else:
        print("\n✗ Could not evaluate E_z:allD coefficient.")

    # Optional lightweight comparison metric
    print(f"\nAIC: {model_t2.aic:.3f}")

except Exception as exc:
    print("[Test 2] Failed:", exc)

# %% BELIEF × OPTIMAL POLICY × DAY MODEL
""" Test reward-contingency effect via belief × optimal × day interaction """
# ============================================================

import numpy as np
import pymc as pm
import arviz as az
import pandas as pd

# ------------------------------------------------------------
# 1. DATA
# ------------------------------------------------------------

df_bod = df_cmp.copy().reset_index(drop=True)

required_cols_bod = [
    "subj_id", "agent_id", "participant_forages", "OP_V"
]
missing_bod = [c for c in required_cols_bod if c not in df_bod.columns]
if missing_bod:
    raise RuntimeError(f"Missing required columns for Belief × OP × Day model: {missing_bod}")

if "day_idx" not in df_bod.columns:
    if "current_day" not in df_bod.columns:
        raise RuntimeError("Missing day information: expected `day_idx` or `current_day`.")
    df_bod["day_idx"] = (df_bod["current_day"].astype(int) - 1).clip(0, 2)

df_bod = df_bod.dropna(subset=["subj_id", "agent_id", "participant_forages", "OP_V", "day_idx"]).reset_index(drop=True)

df_bod["subj_idx"] = df_bod["subj_id"].astype("category").cat.codes.astype("int32")
df_bod["agent_idx"] = df_bod["agent_id"].astype("category").cat.codes.astype("int32")

df = df_bod
y = df["participant_forages"].astype("int8").values
subj_idx_bod = df_bod["subj_idx"].values
agent_idx_bod = df_bod["agent_idx"].values

n_subj_bod = int(df_bod["subj_idx"].nunique())
n_agents_bod = int(df_bod["agent_idx"].nunique())

# Standardized predictors
x_op = df_bod["OP_V"].astype("float32").values
x_op = (x_op - x_op.mean()) / x_op.std()

df = df_bod
x_day = zscore(df["day_idx"].values)


# ------------------------------------------------------------
# 2. MODEL: belief × optimal × day
# ------------------------------------------------------------

with pm.Model(name="Belief_Optimal_Day") as model_bod:

    # Subject baseline
    a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj_bod)

    # Latent belief per subject × agent (agent-type cooperation probability on logit scale)
    mu_b = pm.Normal("mu_b", 0.0, 1.0)
    sigma_b = pm.HalfNormal("sigma_b", 1.0)
    z_b = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj_bod, n_agents_bod))

    belief_sa = pm.Deterministic("belief_sa", mu_b + sigma_b * z_b)
    belief = belief_sa[subj_idx_bod, agent_idx_bod]
    belief_c = belief - belief.mean()

    # Main effects
    beta_belief = pm.Normal("beta_belief", 0.0, 1.0)
    beta_opt = pm.Normal("beta_opt", 0.0, 1.0)
    beta_day = pm.Normal("beta_day", 0.0, 1.0)

    # Two-way interactions
    gamma_belief_opt = pm.Normal("gamma_belief_opt", 0.0, 1.0)
    gamma_belief_day = pm.Normal("gamma_belief_day", 0.0, 1.0)
    gamma_opt_day = pm.Normal("gamma_opt_day", 0.0, 1.0)

    # Three-way interaction (core test)
    theta_belief_opt_day = pm.Normal("theta_belief_opt_day", 0.0, 1.0)

    # Keep logic close to full model: interaction-modulated OP slope
    opt_slope = (
        beta_opt
        + gamma_belief_opt * belief_c
        + gamma_opt_day * x_day
        + theta_belief_opt_day * belief_c * x_day
    )

    logits = (
        a_s[subj_idx_bod]
        + beta_belief * belief_c
        + beta_day * x_day
        + gamma_belief_day * belief_c * x_day
        + opt_slope * x_op
    )

    pm.Bernoulli("y", logit_p=logits, observed=y)

    idata_belief_opt_day = sample_standardized_nuts(model=model_bod)

idata_belief_opt_day = pm.to_inference_data(idata_belief_opt_day, model=model_bod)
idata_belief_opt_day = pm.compute_log_likelihood(idata_belief_opt_day, model=model_bod)

print("✓ Belief × Optimal Policy × Day model fitted.")

# ------------------------------------------------------------
# 3. INTERACTION SUMMARY + TARGETED TEST OUTPUT
# ------------------------------------------------------------

vars_bod = [
    "beta_belief", "beta_opt", "beta_day",
    "gamma_belief_opt", "gamma_belief_day", "gamma_opt_day",
    "theta_belief_opt_day"
]

post_bod = idata_belief_opt_day.posterior
post_vars_bod = list(post_bod.data_vars)

def _resolve_var_name(base_name, available_vars):
    if base_name in available_vars:
        return base_name

    prefixed = [v for v in available_vars if v.endswith(f"::{base_name}")]
    if len(prefixed) == 1:
        return prefixed[0]

    suffix = [v for v in available_vars if v.endswith(base_name)]
    if len(suffix) == 1:
        return suffix[0]

    return None

resolved_vars_bod = [_resolve_var_name(v, post_vars_bod) for v in vars_bod]
missing_vars_bod = [v for v, rv in zip(vars_bod, resolved_vars_bod) if rv is None]
if missing_vars_bod:
    raise KeyError(
        f"Could not resolve variable names {missing_vars_bod} in posterior. "
        f"Available vars include: {post_vars_bod[:20]}"
    )

summary_bod = az.summary(
    idata_belief_opt_day,
    var_names=resolved_vars_bod,
    hdi_prob=0.95,
)

summary_bod.index = [
    idx.split("::")[-1] if isinstance(idx, str) and "::" in idx else idx
    for idx in summary_bod.index
]

# summary_bod.to_csv("belief_optimal_day_model.csv", index=True)
print("✓ Exported interaction summary to belief_optimal_day_model.csv")


# ------------------------------------------------------------
# 4. TEST ALL MODEL TERMS (DIRECTION + HDI-BASED SIGN TEST)
# ------------------------------------------------------------

evidence_rows = []
for base_name, resolved_name in zip(vars_bod, resolved_vars_bod):
    samples = np.asarray(post_bod[resolved_name].values).reshape(-1)

    p_gt0 = float((samples > 0).mean())
    p_lt0 = float((samples < 0).mean())
    hdi_low, hdi_high = np.percentile(samples, [2.5, 97.5])
    excludes_zero = bool((hdi_low > 0) or (hdi_high < 0))

    if p_gt0 >= p_lt0:
        direction = "positive"
        p_dir = p_gt0
    else:
        direction = "negative"
        p_dir = p_lt0

    evidence_rows.append(
        {
            "term": base_name,
            "mean": float(samples.mean()),
            "hdi_2.5%": float(hdi_low),
            "hdi_97.5%": float(hdi_high),
            "P(>0)": p_gt0,
            "P(<0)": p_lt0,
            "dominant_direction": direction,
            "P(direction)": p_dir,
            "hdi_excludes_zero": excludes_zero,
            "evidence": "strong" if p_dir >= 0.95 else "weak",
        }
    )

evidence_bod = pd.DataFrame(evidence_rows)
# evidence_bod.to_csv("belief_optimal_day_model_evidence.csv", index=False)

print("\n=== BELIEF × OPTIMAL × DAY: TERM-WISE EVIDENCE ===")
print(
    evidence_bod[
        [
            "term",
            "mean",
            "hdi_2.5%",
            "hdi_97.5%",
            "P(>0)",
            "P(<0)",
            "dominant_direction",
            "P(direction)",
            "hdi_excludes_zero",
            "evidence",
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
)

# Keep explicit headline test for reward-contingency (three-way term)
theta_row = evidence_bod[evidence_bod["term"] == "theta_belief_opt_day"].iloc[0]
print("\n=== Reward-Contingency Interaction (Three-Way Term) ===")
print(f"P(theta_belief_opt_day > 0) = {theta_row['P(>0)']:.3f}")
print(f"P(theta_belief_opt_day < 0) = {theta_row['P(<0)']:.3f}")
print(f"95% HDI: [{theta_row['hdi_2.5%']:.3f}, {theta_row['hdi_97.5%']:.3f}]")
print(
    "Interpretation: theta captures whether OP sensitivity depends jointly on belief "
    "(agent cooperation) and day."
)
print("✓ Exported term-wise evidence to belief_optimal_day_model_evidence.csv")

# ------------------------------------------------------------
# 5. PLOTS (same style/specs as other sections)
# ------------------------------------------------------------

import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.labelsize": 20,
    "axes.titlesize": 22,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "axes.linewidth": 1.5,
})

term_label_map = {
    "beta_belief": "Belief (Main Effect)",
    "beta_opt": "Optimal Policy (Main Effect)",
    "beta_day": "Day (Main Effect)",
    "gamma_belief_opt": "Belief × Optimal",
    "gamma_belief_day": "Belief × Day",
    "gamma_opt_day": "Optimal × Day",
    "theta_belief_opt_day": "Belief × Optimal × Day",
}

# (A) Forest-style coefficient summary with 95% HDI
plot_df = evidence_bod.copy()
effect_order = [
    "beta_belief",
    "beta_opt",
    "beta_day",
    "gamma_belief_opt",
    "gamma_belief_day",
    "gamma_opt_day",
    "theta_belief_opt_day",
]
plot_df["term"] = pd.Categorical(plot_df["term"], categories=effect_order, ordered=True)
plot_df = plot_df.sort_values("term")

fig, ax = plt.subplots(figsize=(12, 6))
y_pos = np.arange(len(plot_df))

for i in range(len(plot_df)):
    ax.hlines(
        y=y_pos[i],
        xmin=plot_df["hdi_2.5%"].values[i],
        xmax=plot_df["hdi_97.5%"].values[i],
        color="#2ecc71",
        linewidth=2,
        alpha=0.65,
    )

ax.scatter(
    plot_df["mean"].values,
    y_pos,
    color="#2ecc71",
    edgecolor="black",
    s=140,
    linewidth=1.8,
    zorder=3,
)

ax.axvline(0.0, linestyle="--", color="gray", linewidth=1.5, alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels([term_label_map.get(t, t) for t in plot_df["term"].values])
ax.invert_yaxis()

ax.set_xlabel("Coefficient Estimate (95% HDI)")
ax.set_title("Belief × Optimal × Day Model")
ax.tick_params(axis="both", which="major", labelsize=15)
ax.grid(axis="x", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.show()

# (B) Posterior densities for key interaction terms
resolved_map_bod = dict(zip(vars_bod, resolved_vars_bod))
key_terms = ["gamma_belief_opt", "gamma_belief_day", "gamma_opt_day", "theta_belief_opt_day"]

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
for term, color in zip(key_terms, colors):
    s = np.asarray(post_bod[resolved_map_bod[term]].values).reshape(-1)
    s = s[np.isfinite(s)]
    if s.size < 2 or np.allclose(s.std(), 0.0):
        continue
    x_grid = np.linspace(np.percentile(s, 0.5), np.percentile(s, 99.5), 300)
    try:
        kde = gaussian_kde(s)
        dens = kde(x_grid)
        ax.plot(x_grid, dens, linewidth=3, color=color, label=term_label_map.get(term, term))
        ax.fill_between(x_grid, 0, dens, alpha=0.15, color=color)
    except Exception:
        ax.hist(s, bins=40, density=True, alpha=0.15, color=color, label=term_label_map.get(term, term))

ax.axvline(0.0, color="black", linestyle="--", linewidth=2)
ax.set_xlabel("Parameter value")
ax.set_ylabel("Density")
ax.set_title("Posterior Densities: Interaction Effects")
ax.tick_params(axis="both", which="major", labelsize=15)
ax.legend()
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.show()

# (C) Predicted forage probability by OP × Day at low/high belief
post_means = {
    term: float(np.asarray(post_bod[resolved_map_bod[term]].values).mean())
    for term in vars_bod
}

op_grid = np.linspace(np.percentile(x_op, 2), np.percentile(x_op, 98), 120)
day_levels = np.sort(np.unique(np.asarray(x_day)))
if day_levels.size > 3:
    day_levels = np.array([day_levels.min(), np.median(day_levels), day_levels.max()])

belief_levels = [(-1.0, "Belief low (-1 SD)"), (1.0, "Belief high (+1 SD)")]

fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
day_colors = ["#e74c3c", "#7f8c8d", "#3498db"]

for day_i, (ax, dval, dcol) in enumerate(zip(axes, day_levels, day_colors), start=1):
    for bval, label in belief_levels:
        opt_slope = (
            post_means["beta_opt"]
            + post_means["gamma_belief_opt"] * bval
            + post_means["gamma_opt_day"] * dval
            + post_means["theta_belief_opt_day"] * bval * dval
        )

        logits = (
            post_means["beta_belief"] * bval
            + post_means["beta_day"] * dval
            + post_means["gamma_belief_day"] * bval * dval
            + opt_slope * op_grid
        )

        p = 1.0 / (1.0 + np.exp(-logits))
        line_style = "-" if bval < 0 else "--"
        ax.plot(op_grid, p, linewidth=3, linestyle=line_style, color=dcol, label=label)

    ax.set_title(f"Day {day_i}")
    ax.set_xlabel("Optimal policy value (z)")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="both", which="major", labelsize=15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

axes[0].set_ylabel("P(Forage)")
handles = [
    plt.Line2D([0], [0], color="black", linewidth=3, linestyle="-", label="Belief low (-1 SD)"),
    plt.Line2D([0], [0], color="black", linewidth=3, linestyle="--", label="Belief high (+1 SD)"),
]
axes[-1].legend(handles=handles, title="Belief level")
plt.tight_layout()
plt.show()

# %%
# %% MECHANICS MODEL COMPARISON
"""=== Mechanistic Model Comparison ==="""
# ------------------------------------------------------------------------------

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

# ==============================================================================
# 1. SETTINGS
# ==============================================================================

NUTS_DRAWS = 1000
NUTS_TUNE = 1000
NUTS_CHAINS = 4
NUTS_CORES = 4
NUTS_TARGET_ACCEPT = 0.95
RANDOM_SEED = 42


def sample_nuts(idata_kwargs=None):
    kwargs = {"log_likelihood": True} if idata_kwargs is None else idata_kwargs
    return pm.sample(
        draws=NUTS_DRAWS,
        tune=NUTS_TUNE,
        chains=NUTS_CHAINS,
        cores=min(NUTS_CORES, NUTS_CHAINS),
        target_accept=NUTS_TARGET_ACCEPT,
        init="jitter+adapt_diag",
        random_seed=RANDOM_SEED,
        return_inferencedata=True,
        idata_kwargs=kwargs,
        progressbar=True,
    )


def ensure_log_likelihood(idata, model, var_name="y"):
    try:
        if hasattr(idata, "log_likelihood") and var_name in idata.log_likelihood:
            return idata
    except Exception:
        pass
    try:
        return pm.compute_log_likelihood(idata, model=model)
    except Exception as e:
        print(f"Warning: could not compute log_likelihood: {e}")
        return idata


def print_diagnostics(idata, model_name, var_names):
    print(f"\n=== DIAGNOSTICS: {model_name} ===")
    summ = az.summary(idata, var_names=var_names, round_to=3)
    print(summ)

    if "r_hat" in summ.columns:
        print(f"\nmax r_hat:    {np.nanmax(summ['r_hat'].values):.4f}")
    if "ess_bulk" in summ.columns:
        print(f"min ess_bulk: {np.nanmin(summ['ess_bulk'].values):.1f}")
    if "ess_tail" in summ.columns:
        print(f"min ess_tail: {np.nanmin(summ['ess_tail'].values):.1f}")

    try:
        n_div = int(idata.sample_stats["diverging"].values.sum())
        print(f"divergences:  {n_div}")
    except Exception:
        pass


def _resolve_var(post, name):
    if name in post:
        return post[name]
    for v in post.data_vars:
        if v.endswith(f"::{name}"):
            return post[v]
    raise KeyError(f"{name} not found in posterior")


# ==============================================================================
# 2. DATA PREP
# ==============================================================================
df_mix = df_cmp.copy().reset_index(drop=True)

# Compute missing required columns
# E_z: Standardized current energy of participant
if "current_energy_participant" in df_mix.columns:
    energy = df_mix["current_energy_participant"].astype(float)
    energy_mean = energy.mean()
    energy_std = energy.std()
    if energy_std < 1e-8:
        energy_std = 1e-8
    df_mix["E_z"] = (energy - energy_mean) / energy_std
else:
    print("WARNING: 'current_energy_participant' not found; setting E_z to zeros")
    df_mix["E_z"] = 0.0

# W: Weather type (ensure it exists)
if "weather_type" in df_mix.columns:
    df_mix["W"] = df_mix["weather_type"].astype(float)
else:
    print("WARNING: 'weather_type' not found; setting W to zeros")
    df_mix["W"] = 0.0

# D_z: Standardized day index
if "current_day" in df_mix.columns:
    day_idx = df_mix["current_day"].astype(float)
    day_mean = day_idx.mean()
    day_std = day_idx.std()
    if day_std < 1e-8:
        day_std = 1e-8
    df_mix["D_z"] = (day_idx - day_mean) / day_std
else:
    print("WARNING: 'current_day' not found; setting D_z to zeros")
    df_mix["D_z"] = 0.0

# sa_idx: Subject-Agent pair index
if "subj_idx" in df_mix.columns and "agent_idx" in df_mix.columns:
    df_mix["sa_idx"] = pd.Categorical(
        list(zip(df_mix["subj_idx"].astype(int), df_mix["agent_idx"].astype(int)))
    ).codes.astype("int32")
else:
    print("WARNING: 'subj_idx' or 'agent_idx' not found; setting sa_idx to zeros")
    df_mix["sa_idx"] = 0

required = ["participant_forages", "E_z", "W", "D_z", "sa_idx", "subj_idx", "agent_idx"]
missing = [c for c in required if c not in df_mix.columns]
if missing:
    raise RuntimeError(f"Missing required columns in df_mix: {missing}")

if "idata_belief" not in globals():
    raise RuntimeError("idata_belief not found. Run the independent Belief (RE) model first.")

df_fair = df_mix[required].dropna().copy()

# robust extraction
y = np.asarray(df_fair["participant_forages"]).astype("int8").ravel()
E = np.asarray(df_fair["E_z"]).astype(float).ravel()
W = np.asarray(df_fair["W"]).astype(float).ravel()
D = np.asarray(df_fair["D_z"]).astype(float).ravel()
sa_raw = np.asarray(df_fair["sa_idx"]).astype("int64").ravel()
subj_idx = np.asarray(df_fair["subj_idx"]).astype("int64").ravel()
agent_idx = np.asarray(df_fair["agent_idx"]).astype("int64").ravel()

# remap sa_idx to contiguous 0..n_sa-1
unique_sa = np.sort(np.unique(sa_raw))
sa_lookup = {old: new for new, old in enumerate(unique_sa)}
sa = np.array([sa_lookup[v] for v in sa_raw], dtype="int32")

n_obs = len(y)
n_sa = len(unique_sa)

if y.min() < 0 or y.max() > 1:
    raise RuntimeError("y must be binary (0/1).")
if sa.min() < 0 or sa.max() >= n_sa:
    raise RuntimeError(f"sa_idx out of bounds after remapping: min={sa.min()}, max={sa.max()}, n_sa={n_sa}")

print("\n=== DATA FOR MECHANISTIC COMPARISON ===")
print(f"n_obs = {n_obs}")
print(f"n_sa  = {n_sa}")

coords = {
    "obs_id": np.arange(n_obs),
    "sa_id": np.arange(n_sa),
}

# ==============================================================================
# 3. EXTRACT INDEPENDENT BELIEFS FROM THE SINGLE BELIEF MODEL
# ==============================================================================

belief_post = _resolve_var(idata_belief.posterior, "belief_sa")
belief_vals = np.asarray(belief_post.values)  # expected: (chain, draw, subj, agent)

if belief_vals.ndim != 4:
    raise RuntimeError(
        f"Unexpected belief_sa shape: {belief_vals.shape}. Expected (chain, draw, subj, agent)."
    )

belief_mean_logit = belief_vals.mean(axis=(0, 1))              # (subj, agent)
belief_mean_prob = 1.0 / (1.0 + np.exp(-belief_mean_logit))    # probability scale

# build sa-level mapping from remapped sa
sa_map = (
    pd.DataFrame({
        "sa": sa,
        "subj_idx": subj_idx,
        "agent_idx": agent_idx,
    })
    .drop_duplicates()
    .sort_values("sa")
    .reset_index(drop=True)
)

if not np.array_equal(sa_map["sa"].values, np.arange(n_sa)):
    raise RuntimeError("Remapped sa mapping is not contiguous/sorted as expected.")

belief_sa_prob = belief_mean_prob[
    sa_map["subj_idx"].values,
    sa_map["agent_idx"].values
]

# trial-level belief moderator
belief_trial = belief_sa_prob[sa]
belief_trial_c = belief_trial - belief_trial.mean()

# ==============================================================================
# CERTAINTY MODERATOR
# ==============================================================================

certainty_trial = 2.0 * np.abs(belief_trial - 0.5)
certainty_trial_c = certainty_trial - certainty_trial.mean()

print("\n=== CERTAINTY SUMMARY ===")
print(
    f"certainty range: "
    f"{certainty_trial.min():.3f} - {certainty_trial.max():.3f}"
)

# ==============================================================================
# ==============================================================================
# 4. MODEL FITTING
# ==============================================================================
# ==============================================================================
coords = {
    "obs_id": np.arange(len(y)),
    "subj_id": np.arange(n_subj),
    "sa_id": np.arange(n_sa),
    "policy": ["energy", "weather", "day"],
}

# ==============================================================================
# CONTINUOUS MODEL
#
# BW + CE + BD
#
# Hierarchical random intercept
#
# ==============================================================================

with pm.Model(coords=coords) as continuous_model:

    # ----------------------------------------------------------
    # DATA
    # ----------------------------------------------------------

    y_data = pm.Data(
        "y_data",
        y,
        dims="obs_id"
    )

    subj_data = pm.Data(
        "subj_data",
        subj_idx,
        dims="obs_id"
    )

    E_data = pm.Data(
        "E_data",
        E,
        dims="obs_id"
    )

    W_data = pm.Data(
        "W_data",
        W,
        dims="obs_id"
    )

    D_data = pm.Data(
        "D_data",
        D,
        dims="obs_id"
    )

    B_data = pm.Data(
        "B_data",
        belief_trial_c,
        dims="obs_id"
    )

    C_data = pm.Data(
        "C_data",
        certainty_trial_c,
        dims="obs_id"
    )

    # ----------------------------------------------------------
    # RANDOM INTERCEPT
    # ----------------------------------------------------------

    mu_alpha = pm.Normal(
        "mu_alpha",
        0.0,
        0.5
    )

    sigma_alpha = pm.HalfNormal(
        "sigma_alpha",
        0.5
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0.0,
        1.0,
        dims="subj_id"
    )

    alpha_subj = pm.Deterministic(
        "alpha_subj",
        mu_alpha + sigma_alpha * z_alpha,
        dims="subj_id"
    )

    alpha_obs = alpha_subj[subj_data]

    # ----------------------------------------------------------
    # FIXED EFFECTS
    # ----------------------------------------------------------

    beta_B = pm.Normal(
        "beta_B",
        0.0,
        0.3
    )

    beta_C = pm.Normal(
        "beta_C",
        0.0,
        0.3
    )

    beta_E = pm.Normal(
        "beta_E",
        0.0,
        0.4
    )

    beta_W = pm.Normal(
        "beta_W",
        0.0,
        0.4
    )

    beta_D = pm.Normal(
        "beta_D",
        0.0,
        0.4
    )

    # ----------------------------------------------------------
    # NORMATIVE INTERACTIONS
    # ----------------------------------------------------------

    gamma_WB = pm.Normal(
        "gamma_WB",
        0.0,
        0.2
    )

    gamma_EC = pm.Normal(
        "gamma_EC",
        0.0,
        0.2
    )

    gamma_DB = pm.Normal(
        "gamma_DB",
        0.0,
        0.2
    )

    # ----------------------------------------------------------
    # LINEAR PREDICTOR
    # ----------------------------------------------------------

    logit_p = (
        alpha_obs

        + beta_B * B_data
        + beta_C * C_data

        + (beta_E + gamma_EC * C_data) * E_data

        + (beta_W + gamma_WB * B_data) * W_data

        + (beta_D + gamma_DB * B_data) * D_data
    )

    # ----------------------------------------------------------
    # LIKELIHOOD
    # ----------------------------------------------------------

    pm.Bernoulli(
        "y",
        logit_p=logit_p,
        observed=y_data,
        dims="obs_id"
    )

    idata_cont = sample_nuts()

idata_cont = ensure_log_likelihood(
    idata_cont,
    continuous_model
)

# ==============================================================================
# BIAS MODEL
#
# Belief + Certainty modulate baseline response tendency
#
# Hierarchical random intercept
#
# ==============================================================================

with pm.Model(coords=coords) as bias_model:

    # ----------------------------------------------------------
    # DATA
    # ----------------------------------------------------------

    y_data = pm.Data(
        "y_data",
        y,
        dims="obs_id"
    )

    subj_data = pm.Data(
        "subj_data",
        subj_idx,
        dims="obs_id"
    )

    E_data = pm.Data(
        "E_data",
        E,
        dims="obs_id"
    )

    W_data = pm.Data(
        "W_data",
        W,
        dims="obs_id"
    )

    D_data = pm.Data(
        "D_data",
        D,
        dims="obs_id"
    )

    B_data = pm.Data(
        "B_data",
        belief_trial_c,
        dims="obs_id"
    )

    C_data = pm.Data(
        "C_data",
        certainty_trial_c,
        dims="obs_id"
    )

    # ----------------------------------------------------------
    # RANDOM INTERCEPT
    # ----------------------------------------------------------

    mu_alpha = pm.Normal(
        "mu_alpha",
        0.0,
        0.5
    )

    sigma_alpha = pm.HalfNormal(
        "sigma_alpha",
        0.5
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0.0,
        1.0,
        dims="subj_id"
    )

    alpha_subj = pm.Deterministic(
        "alpha_subj",
        mu_alpha + sigma_alpha * z_alpha,
        dims="subj_id"
    )

    alpha_obs = alpha_subj[subj_data]

    # ----------------------------------------------------------
    # FEATURE EFFECTS
    # ----------------------------------------------------------

    beta_E = pm.Normal(
        "beta_E",
        0.0,
        0.4
    )

    beta_W = pm.Normal(
        "beta_W",
        0.0,
        0.4
    )

    beta_D = pm.Normal(
        "beta_D",
        0.0,
        0.4
    )

    # ----------------------------------------------------------
    # BIAS MODULATION
    # ----------------------------------------------------------

    gamma_bias_B = pm.Normal(
        "gamma_bias_B",
        0.0,
        0.2
    )

    gamma_bias_C = pm.Normal(
        "gamma_bias_C",
        0.0,
        0.2
    )

    # ----------------------------------------------------------
    # LINEAR PREDICTOR
    # ----------------------------------------------------------

    logit_p = (
        alpha_obs

        + gamma_bias_B * B_data
        + gamma_bias_C * C_data

        + beta_E * E_data
        + beta_W * W_data
        + beta_D * D_data
    )

    # ----------------------------------------------------------
    # LIKELIHOOD
    # ----------------------------------------------------------

    pm.Bernoulli(
        "y",
        logit_p=logit_p,
        observed=y_data,
        dims="obs_id"
    )

    idata_bias = sample_nuts()

idata_bias = ensure_log_likelihood(
    idata_bias,
    bias_model
)

# ==============================================================================
# WEATHER-SELECTIVE MODEL
#
# BW ONLY
#
# ==============================================================================
with pm.Model(coords=coords) as weather_model:

    y_data = pm.Data("y_data", y, dims="obs_id")

    subj_data = pm.Data(
        "subj_data",
        subj_idx,
        dims="obs_id"
    )

    E_data = pm.Data("E_data", E, dims="obs_id")
    W_data = pm.Data("W_data", W, dims="obs_id")
    D_data = pm.Data("D_data", D, dims="obs_id")

    B_data = pm.Data(
        "B_data",
        belief_trial_c,
        dims="obs_id"
    )

    # --------------------------------------------------
    # RANDOM INTERCEPT
    # --------------------------------------------------

    mu_alpha = pm.Normal("mu_alpha", 0.0, 0.5)

    sigma_alpha = pm.HalfNormal(
        "sigma_alpha",
        0.5
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0.0,
        1.0,
        dims="subj_id"
    )

    alpha_subj = pm.Deterministic(
        "alpha_subj",
        mu_alpha + sigma_alpha * z_alpha,
        dims="subj_id"
    )

    alpha_obs = alpha_subj[subj_data]

    # --------------------------------------------------
    # FIXED EFFECTS
    # --------------------------------------------------

    beta_B = pm.Normal("beta_B", 0.0, 0.3)

    beta_E = pm.Normal("beta_E", 0.0, 0.4)
    beta_W = pm.Normal("beta_W", 0.0, 0.4)
    beta_D = pm.Normal("beta_D", 0.0, 0.4)

    gamma_WB = pm.Normal(
        "gamma_WB",
        0.0,
        0.2
    )

    logit_p = (
        alpha_obs
        + beta_B * B_data

        + beta_E * E_data

        + (beta_W + gamma_WB * B_data) * W_data

        + beta_D * D_data
    )

    pm.Bernoulli(
        "y",
        logit_p=logit_p,
        observed=y_data,
        dims="obs_id"
    )

    idata_weather = sample_nuts()

idata_weather = ensure_log_likelihood(
    idata_weather,
    weather_model
)

# ==============================================================================
# ENERGY-SELECTIVE MODEL
#
# CE ONLY
#
# ==============================================================================
with pm.Model(coords=coords) as energy_model:

    y_data = pm.Data("y_data", y, dims="obs_id")

    subj_data = pm.Data(
        "subj_data",
        subj_idx,
        dims="obs_id"
    )

    E_data = pm.Data("E_data", E, dims="obs_id")
    W_data = pm.Data("W_data", W, dims="obs_id")
    D_data = pm.Data("D_data", D, dims="obs_id")

    B_data = pm.Data(
        "B_data",
        belief_trial_c,
        dims="obs_id"
    )

    C_data = pm.Data(
        "C_data",
        certainty_trial_c,
        dims="obs_id"
    )

    # --------------------------------------------------
    # RANDOM INTERCEPT
    # --------------------------------------------------

    mu_alpha = pm.Normal("mu_alpha", 0.0, 0.5)

    sigma_alpha = pm.HalfNormal(
        "sigma_alpha",
        0.5
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0.0,
        1.0,
        dims="subj_id"
    )

    alpha_subj = pm.Deterministic(
        "alpha_subj",
        mu_alpha + sigma_alpha * z_alpha,
        dims="subj_id"
    )

    alpha_obs = alpha_subj[subj_data]

    # --------------------------------------------------
    # FIXED EFFECTS
    # --------------------------------------------------

    beta_B = pm.Normal("beta_B", 0.0, 0.3)
    beta_C = pm.Normal("beta_C", 0.0, 0.3)

    beta_E = pm.Normal("beta_E", 0.0, 0.4)
    beta_W = pm.Normal("beta_W", 0.0, 0.4)
    beta_D = pm.Normal("beta_D", 0.0, 0.4)

    gamma_EC = pm.Normal(
        "gamma_EC",
        0.0,
        0.2
    )

    logit_p = (
        alpha_obs

        + beta_B * B_data
        + beta_C * C_data

        + (beta_E + gamma_EC * C_data) * E_data

        + beta_W * W_data

        + beta_D * D_data
    )

    pm.Bernoulli(
        "y",
        logit_p=logit_p,
        observed=y_data,
        dims="obs_id"
    )

    idata_energy = sample_nuts()

idata_energy = ensure_log_likelihood(
    idata_energy,
    energy_model
)

# ==============================================================================
# DAY-SELECTIVE MODEL
#
# BD ONLY
#
# ==============================================================================
with pm.Model(coords=coords) as day_model:

    y_data = pm.Data("y_data", y, dims="obs_id")

    subj_data = pm.Data(
        "subj_data",
        subj_idx,
        dims="obs_id"
    )

    E_data = pm.Data("E_data", E, dims="obs_id")
    W_data = pm.Data("W_data", W, dims="obs_id")
    D_data = pm.Data("D_data", D, dims="obs_id")

    B_data = pm.Data(
        "B_data",
        belief_trial_c,
        dims="obs_id"
    )

    # --------------------------------------------------
    # RANDOM INTERCEPT
    # --------------------------------------------------

    mu_alpha = pm.Normal("mu_alpha", 0.0, 0.5)

    sigma_alpha = pm.HalfNormal(
        "sigma_alpha",
        0.5
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0.0,
        1.0,
        dims="subj_id"
    )

    alpha_subj = pm.Deterministic(
        "alpha_subj",
        mu_alpha + sigma_alpha * z_alpha,
        dims="subj_id"
    )

    alpha_obs = alpha_subj[subj_data]

    # --------------------------------------------------
    # FIXED EFFECTS
    # --------------------------------------------------

    beta_B = pm.Normal("beta_B", 0.0, 0.3)

    beta_E = pm.Normal("beta_E", 0.0, 0.4)
    beta_W = pm.Normal("beta_W", 0.0, 0.4)
    beta_D = pm.Normal("beta_D", 0.0, 0.4)

    gamma_DB = pm.Normal(
        "gamma_DB",
        0.0,
        0.2
    )

    logit_p = (
        alpha_obs

        + beta_B * B_data

        + beta_E * E_data

        + beta_W * W_data

        + (beta_D + gamma_DB * B_data) * D_data
    )

    pm.Bernoulli(
        "y",
        logit_p=logit_p,
        observed=y_data,
        dims="obs_id"
    )

    idata_day = sample_nuts()

idata_day = ensure_log_likelihood(
    idata_day,
    day_model
)

# ==============================================================================
# GAIN MODEL
#
# Belief + Certainty modulate inverse temperature
#
# Hierarchical random intercept
#
# ==============================================================================

with pm.Model(coords=coords) as gain_model:

    # ----------------------------------------------------------
    # DATA
    # ----------------------------------------------------------

    y_data = pm.Data(
        "y_data",
        y,
        dims="obs_id"
    )

    subj_data = pm.Data(
        "subj_data",
        subj_idx,
        dims="obs_id"
    )

    E_data = pm.Data(
        "E_data",
        E,
        dims="obs_id"
    )

    W_data = pm.Data(
        "W_data",
        W,
        dims="obs_id"
    )

    D_data = pm.Data(
        "D_data",
        D,
        dims="obs_id"
    )

    B_data = pm.Data(
        "B_data",
        belief_trial_c,
        dims="obs_id"
    )

    C_data = pm.Data(
        "C_data",
        certainty_trial_c,
        dims="obs_id"
    )

    # ----------------------------------------------------------
    # RANDOM INTERCEPT
    # ----------------------------------------------------------

    mu_alpha = pm.Normal(
        "mu_alpha",
        0.0,
        0.5
    )

    sigma_alpha = pm.HalfNormal(
        "sigma_alpha",
        0.5
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0.0,
        1.0,
        dims="subj_id"
    )

    alpha_subj = pm.Deterministic(
        "alpha_subj",
        mu_alpha + sigma_alpha * z_alpha,
        dims="subj_id"
    )

    alpha_obs = alpha_subj[subj_data]

    # ----------------------------------------------------------
    # FEATURE WEIGHTS
    # ----------------------------------------------------------

    beta_E = pm.Normal(
        "beta_E",
        0.0,
        0.4
    )

    beta_W = pm.Normal(
        "beta_W",
        0.0,
        0.4
    )

    beta_D = pm.Normal(
        "beta_D",
        0.0,
        0.4
    )

    # ----------------------------------------------------------
    # GAIN MODULATION
    # ----------------------------------------------------------

    beta_gain = pm.Normal(
        "beta_gain",
        0.0,
        0.3
    )

    gamma_gain_B = pm.Normal(
        "gamma_gain_B",
        0.0,
        0.2
    )

    gamma_gain_C = pm.Normal(
        "gamma_gain_C",
        0.0,
        0.2
    )

    gain = (
        beta_gain
        + gamma_gain_B * B_data
        + gamma_gain_C * C_data
    )

    # ----------------------------------------------------------
    # FEATURE TERM
    # ----------------------------------------------------------

    feature_term = (
        beta_E * E_data
        + beta_W * W_data
        + beta_D * D_data
    )

    # ----------------------------------------------------------
    # LINEAR PREDICTOR
    # ----------------------------------------------------------

    logit_p = (
        alpha_obs
        + gain * feature_term
    )

    # ----------------------------------------------------------
    # LIKELIHOOD
    # ----------------------------------------------------------

    pm.Bernoulli(
        "y",
        logit_p=logit_p,
        observed=y_data,
        dims="obs_id"
    )

    idata_gain = sample_nuts()

idata_gain = ensure_log_likelihood(
    idata_gain,
    gain_model
)

# ==============================================================================
# BLEND MODEL
#
# Mixture of Energy / Weather / Day policies
#
# Hierarchical random intercept
# Hierarchical policy mixture
#
# ==============================================================================

with pm.Model(coords=coords) as blend_model:

    # ----------------------------------------------------------
    # DATA
    # ----------------------------------------------------------

    y_data = pm.Data(
        "y_data",
        y,
        dims="obs_id"
    )

    subj_data = pm.Data(
        "subj_data",
        subj_idx,
        dims="obs_id"
    )

    E_data = pm.Data(
        "E_data",
        E,
        dims="obs_id"
    )

    W_data = pm.Data(
        "W_data",
        W,
        dims="obs_id"
    )

    D_data = pm.Data(
        "D_data",
        D,
        dims="obs_id"
    )

    sa_data = pm.Data(
        "sa_data",
        sa,
        dims="obs_id"
    )

    # ----------------------------------------------------------
    # RANDOM INTERCEPT
    # ----------------------------------------------------------

    mu_alpha = pm.Normal(
        "mu_alpha",
        0.0,
        0.5
    )

    sigma_alpha = pm.HalfNormal(
        "sigma_alpha",
        0.5
    )

    z_alpha = pm.Normal(
        "z_alpha",
        0.0,
        1.0,
        dims="subj_id"
    )

    alpha_subj = pm.Deterministic(
        "alpha_subj",
        mu_alpha + sigma_alpha * z_alpha,
        dims="subj_id"
    )

    alpha_obs = alpha_subj[subj_data]

    # ----------------------------------------------------------
    # POLICY COMPONENTS
    # ----------------------------------------------------------

    beta_E = pm.Normal(
        "beta_E",
        0.0,
        0.4
    )

    beta_W = pm.Normal(
        "beta_W",
        0.0,
        0.4
    )

    beta_D = pm.Normal(
        "beta_D",
        0.0,
        0.4
    )

    # ----------------------------------------------------------
    # POLICY MIXTURE
    # ----------------------------------------------------------

    mu_pi = pm.Normal(
        "mu_pi",
        0.0,
        0.5,
        dims="policy"
    )

    sigma_pi = pm.HalfNormal(
        "sigma_pi",
        0.5,
        dims="policy"
    )

    z_pi = pm.Normal(
        "z_pi",
        0.0,
        1.0,
        dims=("sa_id", "policy")
    )

    pi_raw = (
        mu_pi[None, :]
        + sigma_pi[None, :] * z_pi
    )

    pi_sa = pm.Deterministic(
        "pi_sa",
        pm.math.softmax(
            pi_raw,
            axis=1
        ),
        dims=("sa_id", "policy")
    )

    pi_obs = pi_sa[sa_data]

    # ----------------------------------------------------------
    # POLICY CHANNELS
    # ----------------------------------------------------------

    p_energy = pm.math.sigmoid(
        alpha_obs
        + beta_E * E_data
    )

    p_weather = pm.math.sigmoid(
        alpha_obs
        + beta_W * W_data
    )

    p_day = pm.math.sigmoid(
        alpha_obs
        + beta_D * D_data
    )

    # ----------------------------------------------------------
    # BLEND
    # ----------------------------------------------------------

    p_blend = (
        pi_obs[:, 0] * p_energy
        + pi_obs[:, 1] * p_weather
        + pi_obs[:, 2] * p_day
    )

    p_blend = pm.math.clip(
        p_blend,
        1e-6,
        1.0 - 1e-6
    )

    # ----------------------------------------------------------
    # LIKELIHOOD
    # ----------------------------------------------------------

    pm.Bernoulli(
        "y",
        p=p_blend,
        observed=y_data,
        dims="obs_id"
    )

    idata_blend = sample_nuts()

idata_blend = ensure_log_likelihood(
    idata_blend,
    blend_model,
    var_name="y"
)

# ==============================================================================
# 5. MODEL COMPARISON (FULL MECHANISTIC SET)
# ==============================================================================

cmp = az.compare(
    {
        "continuous": idata_cont,
        "weather": idata_weather,
        "energy": idata_energy,
        "day": idata_day,
        "gain": idata_gain,
        "bias": idata_bias,
        "blend": idata_blend,
    },
    var_name="y",
    ic="loo",
    method="BB-pseudo-BMA",
)

print("\n=== FULL MECHANISTIC MODEL COMPARISON ===")
print(cmp)

print("\n=== LOO RANKING ===")
print(
    cmp[
        ["rank", "elpd_loo", "elpd_diff", "weight"]
    ]
)

# ==============================================================================
# 6. DIAGNOSTICS (ALL MODELS)
# ==============================================================================

model_dict = {

    "continuous": (
        idata_cont,
        [
            "mu_alpha",
            "sigma_alpha",
            "beta_B",
            "beta_C",
            "beta_E",
            "beta_W",
            "beta_D",
            "gamma_WB",
            "gamma_EC",
            "gamma_DB",
        ]
    ),

    "weather": (
        idata_weather,
        [
            "mu_alpha",
            "sigma_alpha",
            "beta_B",
            "beta_E",
            "beta_W",
            "beta_D",
            "gamma_WB",
        ]
    ),

    "energy": (
        idata_energy,
        [
            "mu_alpha",
            "sigma_alpha",
            "beta_B",
            "beta_C",
            "beta_E",
            "beta_W",
            "beta_D",
            "gamma_EC",
        ]
    ),

    "day": (
        idata_day,
        [
            "mu_alpha",
            "sigma_alpha",
            "beta_B",
            "beta_E",
            "beta_W",
            "beta_D",
            "gamma_DB",
        ]
    ),

    "gain": (
        idata_gain,
        [
            "mu_alpha",
            "sigma_alpha",
            "beta_E",
            "beta_W",
            "beta_D",
            "beta_gain",
            "gamma_gain_B",
            "gamma_gain_C",
        ]
    ),

    "bias": (
        idata_bias,
        [
            "mu_alpha",
            "sigma_alpha",
            "beta_E",
            "beta_W",
            "beta_D",
            "gamma_bias_B",
            "gamma_bias_C",
        ]
    ),

    "blend": (
        idata_blend,
        [
            "mu_alpha",
            "sigma_alpha",
            "beta_E",
            "beta_W",
            "beta_D",
            "mu_pi",
            "sigma_pi",
        ]
    ),
}

for name, (idata, vars_) in model_dict.items():

    available = set(idata.posterior.data_vars)

    vars_present = [
        v for v in vars_
        if v in available
    ]

    print_diagnostics(
        idata,
        name,
        var_names=vars_present
    )

# ==============================================================================
# 7. POSTERIOR SUMMARIES
# ==============================================================================

print("\n=== CONTINUOUS MODEL (FULL NORMATIVE INTERACTIONS) ===")

print(
    az.summary(
        idata_cont,
        var_names=[
            "gamma_WB",
            "gamma_EC",
            "gamma_DB",
        ],
        hdi_prob=0.95,
        round_to=3,
    )
)

print("\n=== WEATHER MODEL ===")

print(
    az.summary(
        idata_weather,
        var_names=["gamma_WB"],
        hdi_prob=0.95,
        round_to=3,
    )
)

print("\n=== ENERGY MODEL ===")

print(
    az.summary(
        idata_energy,
        var_names=["gamma_EC"],
        hdi_prob=0.95,
        round_to=3,
    )
)

print("\n=== DAY MODEL ===")

print(
    az.summary(
        idata_day,
        var_names=["gamma_DB"],
        hdi_prob=0.95,
        round_to=3,
    )
)

print("\n=== GAIN MODEL ===")

print(
    az.summary(
        idata_gain,
        var_names=[
            "gamma_gain_B",
            "gamma_gain_C",
        ],
        hdi_prob=0.95,
        round_to=3,
    )
)

print("\n=== BIAS MODEL ===")

print(
    az.summary(
        idata_bias,
        var_names=[
            "gamma_bias_B",
            "gamma_bias_C",
        ],
        hdi_prob=0.95,
        round_to=3,
    )
)

print("\n=== BLEND MODEL ===")

print(
    az.summary(
        idata_blend,
        var_names=[
            "mu_pi",
            "sigma_pi",
        ],
        hdi_prob=0.95,
        round_to=3,
    )
)

# ==============================================================================
# 8. SELECT WINNING MODEL AUTOMATICALLY
# ==============================================================================

best_model_name = cmp.index[0]
best_model_weight = cmp["weight"].iloc[0]

print(
    f"\nBest model: {best_model_name} "
    f"(Pseudo-BMA weight = {best_model_weight:.3f})"
)

model_lookup = {
    "continuous": idata_cont,
    "weather": idata_weather,
    "energy": idata_energy,
    "day": idata_day,
    "gain": idata_gain,
    "bias": idata_bias,
    "blend": idata_blend,
}

idata_best = model_lookup[best_model_name]

print(f"\nUsing winning model: {best_model_name}")

# ==============================================================================
# AUTOMATIC PARAMETER EXTRACTION
# ==============================================================================

posterior = idata_best.posterior
vars_available = set(posterior.data_vars)

print("\nAvailable parameters:")
print(sorted(vars_available))

def get_param(name):
    if name in vars_available:
        return posterior[name].values.flatten()
    return None

# ------------------------------------------------------------
# HIERARCHICAL INTERCEPT
# ------------------------------------------------------------

mu_alpha = get_param("mu_alpha")
sigma_alpha = get_param("sigma_alpha")

# ------------------------------------------------------------
# COMMON MAIN EFFECTS
# ------------------------------------------------------------

beta_B = get_param("beta_B")
beta_C = get_param("beta_C")

beta_E = get_param("beta_E")
beta_W = get_param("beta_W")
beta_D = get_param("beta_D")

# ------------------------------------------------------------
# CONTINUOUS / SELECTIVE INTERACTIONS
# ------------------------------------------------------------

gamma_WB = get_param("gamma_WB")
gamma_EC = get_param("gamma_EC")
gamma_DB = get_param("gamma_DB")

# ------------------------------------------------------------
# GAIN MODEL PARAMETERS
# ------------------------------------------------------------

beta_gain = get_param("beta_gain")

gamma_gain_B = get_param("gamma_gain_B")
gamma_gain_C = get_param("gamma_gain_C")

# ------------------------------------------------------------
# BIAS MODEL PARAMETERS
# ------------------------------------------------------------

gamma_bias_B = get_param("gamma_bias_B")
gamma_bias_C = get_param("gamma_bias_C")

# ------------------------------------------------------------
# BLEND MODEL PARAMETERS
# ------------------------------------------------------------

mu_pi = get_param("mu_pi")
sigma_pi = get_param("sigma_pi")

pi_sa = None

if "pi_sa" in vars_available:
    pi_sa = posterior["pi_sa"].values

# ------------------------------------------------------------
# MODEL FLAGS
# ------------------------------------------------------------

has_BW = gamma_WB is not None
has_EC = gamma_EC is not None
has_DB = gamma_DB is not None

has_gain = gamma_gain_B is not None
has_bias = gamma_bias_B is not None

has_blend = pi_sa is not None

print("\nDetected model structure:")
print(f"BW interaction:    {has_BW}")
print(f"CE interaction:    {has_EC}")
print(f"BD interaction:    {has_DB}")
print(f"Gain model:        {has_gain}")
print(f"Bias model:        {has_bias}")
print(f"Blend model:       {has_blend}")

# %% Visualize Effects of Winning Model
""" Winning model visualization: how do the key interactions modulate features """
# ==============================================================================
# VISUALIZATION SECTION
# Continuous Model (Winning Model)
# ==============================================================================

import numpy as np
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

sns.set_style("whitegrid")

posterior = idata_cont.posterior

# ==============================================================================
# FIGURE 1
# MODEL COMPARISON
# ==============================================================================

cmp_plot = cmp.sort_values("elpd_loo", ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))

colors = [
    "#3498db" if m == "continuous" else "#bdbdbd"
    for m in cmp_plot.index
]

ax.barh(
    cmp_plot.index,
    cmp_plot["elpd_diff"],
    color=colors,
    edgecolor="black",
    linewidth=1.5
)

ax.set_xlabel("Δ ELPD (relative to best model)",
              fontsize=16,
          )

ax.set_ylabel("")

ax.set_title(
    "Mechanistic Model Comparison",
    fontsize=18,

)

sns.despine()
plt.tight_layout()
plt.show()

# ============================================================
# 2. COEFFICIENT FOREST PLOT
# ============================================================

import arviz as az
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

summ = az.summary(
    idata_cont,
    var_names=[
        "beta_B",
        "beta_C",
        "beta_E",
        "beta_W",
        "beta_D",
        "gamma_WB",
        "gamma_EC",
        "gamma_DB",
    ],
    hdi_prob=.95,
    round_to=4
)

labels = {
    "beta_B": "Belief",
    "beta_C": "Certainty",
    "beta_E": "Energy",
    "beta_W": "Weather",
    "beta_D": "Day",
    "gamma_WB": "Belief × Weather",
    "gamma_EC": "Certainty × Energy",
    "gamma_DB": "Belief × Day",
}

params = list(labels.keys())

means = summ.loc[params, "mean"].values
low = summ.loc[params, "hdi_2.5%"].values
high = summ.loc[params, "hdi_97.5%"].values

fig, ax = plt.subplots(figsize=(8,5))

y = np.arange(len(params))

colors = [
    "#1b7837"
    if (l > 0 or h < 0)
    else "#bdbdbd"
    for l, h in zip(low, high)
]

for i in range(len(params)):
    ax.plot(
        [low[i], high[i]],
        [y[i], y[i]],
        color=colors[i],
        linewidth=3
    )

ax.scatter(
    means,
    y,
    s=140,
    color=colors,
    edgecolor="black",
    linewidth=1.5,
    zorder=5
)

ax.axvline(
    0,
    linestyle="--",
    color="gray",
    linewidth=2,
    alpha=.7
)

ax.set_yticks(y)
ax.set_yticklabels(
    [labels[p] for p in params],
    fontsize=15,

)

ax.invert_yaxis()

ax.set_xlabel(
    "Parameter Estimate (95% HDI)",
    fontsize=20,

)

ax.set_title(
    "Continuous Model Coefficients",
    fontsize=22,

)

ax.tick_params(axis='x', labelsize=15)

ax.grid(axis="x", alpha=.3, linestyle="--")

sns.despine()

plt.tight_layout()
plt.show()

# ============================================================
# 3. BELIEF × WEATHER INTERACTION
# ============================================================

post = idata_cont.posterior

mu_alpha = post["mu_alpha"].values.flatten()

beta_B = post["beta_B"].values.flatten()
beta_C = post["beta_C"].values.flatten()

beta_E = post["beta_E"].values.flatten()
beta_W = post["beta_W"].values.flatten()
beta_D = post["beta_D"].values.flatten()

gamma_WB = post["gamma_WB"].values.flatten()

B_levels = np.percentile(
    belief_trial_c,
    [20,50,80]
)

W_vals = np.sort(np.unique(W))

fig, ax = plt.subplots(figsize=(7,5))

colors = [
    "#762a2a",
    "#fdae61",
    "#1b7837"
]

for b, col in zip(B_levels, colors):

    logits = (
        mu_alpha[:,None]
        + beta_B[:,None] * b

        + beta_C[:,None] * 0

        + beta_E[:,None] * 0

        + (
            beta_W[:,None]
            + gamma_WB[:,None] * b
        ) * W_vals[None,:]

        + beta_D[:,None] * 0
    )

    p = 1/(1+np.exp(-logits))

    mean = p.mean(axis=0)
    low = np.percentile(p,5,axis=0)
    high = np.percentile(p,95,axis=0)

    ax.plot(
        W_vals,
        mean,
        color=col,
        linewidth=3,
        label=f"Belief = {b:.2f}"
    )

    ax.fill_between(
        W_vals,
        low,
        high,
        color=col,
        alpha=.2
    )

ax.set_xlabel(
    "Weather",
    fontsize=20,

)

ax.set_ylabel(
    "Probability of Foraging",
    fontsize=20,

)

ax.set_title(
    "Belief-Dependent Modulation of Weather",
    fontsize=22,

)

ax.tick_params(axis='both', labelsize=15)

ax.grid(True, linestyle="--", alpha=.25)

ax.legend(frameon=False)

sns.despine()

plt.tight_layout()
plt.show()

# ============================================================
# 4. CERTAINTY × ENERGY INTERACTION
# ============================================================

gamma_EC = post["gamma_EC"].values.flatten()

C_levels = np.percentile(
    certainty_trial_c,
    [20,50,80]
)

E_grid = np.linspace(
    E.min(),
    E.max(),
    40
)

fig, ax = plt.subplots(figsize=(7,5))

colors = [
    "#2c7bb6",
    "#fdae61",
    "#d7191c"
]

for c, col in zip(C_levels, colors):

    logits = (
        mu_alpha[:,None]

        + beta_B[:,None] * 0

        + beta_C[:,None] * c

        + (
            beta_E[:,None]
            + gamma_EC[:,None] * c
        ) * E_grid

        + beta_W[:,None] * 0

        + beta_D[:,None] * 0
    )

    p = 1/(1+np.exp(-logits))

    mean = p.mean(axis=0)
    low = np.percentile(p,5,axis=0)
    high = np.percentile(p,95,axis=0)

    ax.plot(
        E_grid,
        mean,
        color=col,
        linewidth=3,
        label=f"Certainty = {c:.2f}"
    )

    ax.fill_between(
        E_grid,
        low,
        high,
        color=col,
        alpha=.2
    )

ax.set_xlabel(
    "Energy",
    fontsize=20,

)

ax.set_ylabel(
    "Probability of Foraging",
    fontsize=20,

)

ax.set_title(
    "Certainty-Dependent Modulation of Energy",
    fontsize=22,

)

ax.tick_params(axis='both', labelsize=15)

ax.grid(True, linestyle="--", alpha=.25)

ax.legend(frameon=False)

sns.despine()

plt.tight_layout()
plt.show()

print("\n=== CONTINUOUS MODEL VISUALIZATION COMPLETE ===")

# %% BELIEF MODULATION TEST (DISCRETE WEATHER)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

print("\n=== BELIEF × WEATHER MODULATION (FINAL) ===")

# ------------------------------------------------------------
# 1. RESOLVE DATA COLUMNS
# ------------------------------------------------------------
def _get_weather_array(df):
    for c in ["weather", "W", "weather_z", "W_z"]:
        if c in df.columns:
            print(f"Using weather column: {c}")
            return df[c].values.astype(float)
    raise KeyError(f"No weather column found: {list(df.columns)}")

def _get_energy_array(df):
    for c in ["energy", "E", "energy_z", "E_z"]:
        if c in df.columns:
            print(f"Using energy column: {c}")
            return df[c].values.astype(float)
    raise KeyError(f"No energy column found: {list(df.columns)}")

W_data = _get_weather_array(df_fair)
E_data = _get_energy_array(df_fair)

# ------------------------------------------------------------
# 2. DEFINE TRUE WEATHER STATES (CRITICAL FIX)
# ------------------------------------------------------------
# detect unique weather values (should be 2)
W_unique = np.sort(np.unique(W_data))

print(f"Unique weather values: {W_unique}")

if len(W_unique) != 2:
    print("WARNING: Weather not binary → fallback to grid")
    W_vals = np.linspace(np.min(W_data), np.max(W_data), 50)
    is_binary = False
else:
    W_vals = W_unique
    is_binary = True

# energy reference (robust)
E_val = np.median(E_data)

# ------------------------------------------------------------
# 2b. EXTRACT POSTERIOR SAMPLES & DEFINE BELIEF LEVELS
# ------------------------------------------------------------
post = idata_cont.posterior

# flatten draws
alpha = post["alpha"].values.reshape(-1)
beta_E = post["beta_E"].values.reshape(-1)
beta_W = post["beta_W"].values.reshape(-1)
gamma_E = post["gamma_E"].values.reshape(-1)
gamma_W = post["gamma_W"].values.reshape(-1)

# belief levels (low/high extremes)
b_low = np.percentile(belief_trial_c, 10)   # 10th percentile
b_high = np.percentile(belief_trial_c, 90)  # 90th percentile

print(f"Belief range: {b_low:.3f} (low) to {b_high:.3f} (high)")

# ------------------------------------------------------------
# 3. POSTERIOR PREDICTIONS
# ------------------------------------------------------------
logit_low = (
    alpha[:, None]
    + (beta_W[:, None] + gamma_W[:, None] * b_low) * W_vals[None, :]
    + (beta_E[:, None] + gamma_E[:, None] * b_low) * E_val
)

logit_high = (
    alpha[:, None]
    + (beta_W[:, None] + gamma_W[:, None] * b_high) * W_vals[None, :]
    + (beta_E[:, None] + gamma_E[:, None] * b_high) * E_val
)

p_low_all  = sigmoid(logit_low)
p_high_all = sigmoid(logit_high)

# summaries
p_low_mean  = p_low_all.mean(axis=0)
p_high_mean = p_high_all.mean(axis=0)

p_low_hdi  = np.percentile(p_low_all,  [5, 95], axis=0)
p_high_hdi = np.percentile(p_high_all, [5, 95], axis=0)

delta_p = p_high_mean - p_low_mean

# ------------------------------------------------------------
# 4. EFFECT SIZE REPORT
# ------------------------------------------------------------
print("\n--- EFFECT SIZE ---")
for i, w in enumerate(W_vals):
    print(f"W={w:.3f} → ΔP={delta_p[i]:.4f}")

print(f"\nMax ΔP: {np.max(np.abs(delta_p)):.4f}")
print(f"Mean ΔP: {np.mean(delta_p):.4f}")

# ------------------------------------------------------------
# 5. DISCRETE BAR PLOT (CORRECT VISUALIZATION)
# ------------------------------------------------------------
if is_binary:

    labels = ["Bad weather", "Good weather"]

    x = np.arange(2)
    width = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 5))

    ax.bar(x - width/2, p_low_mean, width,
           label=f"Low belief ({b_low:.2f})", alpha=0.85, edgecolor="black", linewidth=2)
    ax.bar(x + width/2, p_high_mean, width,
           label=f"High belief ({b_high:.2f})", alpha=0.85, edgecolor="black", linewidth=2)

    # error bars
    ax.errorbar(x - width/2, p_low_mean,
                yerr=[p_low_mean - p_low_hdi[0], p_low_hdi[1] - p_low_mean],
                fmt='none', capsize=4, linewidth=2)

    ax.errorbar(x + width/2, p_high_mean,
                yerr=[p_high_mean - p_high_hdi[0], p_high_hdi[1] - p_high_mean],
                fmt='none', capsize=4, linewidth=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=15)
    ax.set_ylabel("P(Forage)", fontsize=20)
    ax.set_title("Belief × Weather Interaction", fontsize=22)
    ax.tick_params(axis='y', which='major', labelsize=15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=15)

    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------
# 6. DIFFERENCE PLOT (CLEAN)
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4, 5))

if is_binary:
    ax.bar([0, 1], delta_p, color=["#e74c3c", "#3498db"], alpha=0.85, 
           edgecolor="black", linewidth=2, width=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Bad", "Good"], fontsize=15)
else:
    ax.plot(W_vals, delta_p, linewidth=2)

ax.axhline(0, linestyle="--", color="black", linewidth=1.5, alpha=0.5)
ax.set_ylabel("Δ P(Forage)", fontsize=20)
ax.set_xlabel("Weather", fontsize=20)
ax.set_title("Belief Effect Size", fontsize=22)
ax.tick_params(axis='y', which='major', labelsize=15)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()

# %% BELIEF × ENERGY (DISCRETE, STANDARDIZED)
# ============================================================

print("\n=== BELIEF × ENERGY (DISCRETE, STANDARDIZED) ===")

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

# ------------------------------------------------------------
# 1. RESOLVE DATA
# ------------------------------------------------------------
E_data = _get_energy_array(df_fair)
W_data = _get_weather_array(df_fair)

# ------------------------------------------------------------
# 2. DEFINE DISCRETE ENERGY STATES (FROM DATA)
# ------------------------------------------------------------
E_unique = np.sort(np.unique(E_data))

if len(E_unique) != 2:
    raise ValueError(f"Expected exactly 2 energy states, got: {E_unique}")

E_vals = E_unique

# assign interpretable labels (low vs high)
if E_vals[0] < E_vals[1]:
    labels = ["Energy 1 (low)", "Energy 2 (high)"]
else:
    labels = ["Energy 2 (high)", "Energy 1 (low)"]

print(f"Using energy states (standardized): {E_vals}")

# ------------------------------------------------------------
# 3. FIX WEATHER (GOOD STATE)
# ------------------------------------------------------------
W_ref = np.max(W_data)
print(f"Reference weather (good): {W_ref:.3f}")

# ------------------------------------------------------------
# 4. POSTERIOR PREDICTIONS
# ------------------------------------------------------------
logit_low = (
    alpha[:, None]
    + (beta_W[:, None] + gamma_W[:, None]*b_low) * W_ref
    + (beta_E[:, None] + gamma_E[:, None]*b_low) * E_vals[None, :]
)

logit_high = (
    alpha[:, None]
    + (beta_W[:, None] + gamma_W[:, None]*b_high) * W_ref
    + (beta_E[:, None] + gamma_E[:, None]*b_high) * E_vals[None, :]
)

p_low_all  = sigmoid(logit_low)
p_high_all = sigmoid(logit_high)

# summaries
p_low_mean  = p_low_all.mean(axis=0)
p_high_mean = p_high_all.mean(axis=0)

p_low_hdi  = np.percentile(p_low_all,  [5, 95], axis=0)
p_high_hdi = np.percentile(p_high_all, [5, 95], axis=0)

delta_p = p_high_mean - p_low_mean

# ------------------------------------------------------------
# 5. EFFECT SIZE REPORT
# ------------------------------------------------------------
print("\n--- Effect size by energy ---")
for i, e in enumerate(E_vals):
    print(f"E={e:.3f} → ΔP={delta_p[i]:.4f}")

print(f"\nMax ΔP: {np.max(np.abs(delta_p)):.4f}")
print(f"Mean ΔP: {np.mean(delta_p):.4f}")

# ------------------------------------------------------------
# 6. BAR PLOT (MAIN FIGURE)
# ------------------------------------------------------------
x = np.arange(2)
width = 0.35

fig, ax = plt.subplots(figsize=(6, 5))

ax.bar(x - width/2, p_low_mean, width,
       label=f"Low belief ({b_low:.2f})")
ax.bar(x + width/2, p_high_mean, width,
       label=f"High belief ({b_high:.2f})")

# error bars
ax.errorbar(x - width/2, p_low_mean,
            yerr=[p_low_mean - p_low_hdi[0], p_low_hdi[1] - p_low_mean],
            fmt='none', capsize=4)

ax.errorbar(x + width/2, p_high_mean,
            yerr=[p_high_mean - p_high_hdi[0], p_high_hdi[1] - p_high_mean],
            fmt='none', capsize=4)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("P(Forage)")
ax.set_title("Belief × Energy Interaction (Discrete)")
ax.legend()

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 7. ΔP DIFFERENCE PLOT
# ------------------------------------------------------------
plt.figure(figsize=(5, 4))

plt.bar(x, delta_p)
plt.axhline(0, linestyle="--")

plt.xticks(x, labels)
plt.ylabel("Δ P(Forage)")
plt.title("Belief Effect by Energy")

plt.tight_layout()
plt.show()

# %% BELIEF × NORMATIVE ALIGNMENT (OP_V × BELIEF TEST)
# ==============================================================================
"""Alignment between belief and optimal policy value (OP_V)"""

import numpy as np
import pymc as pm
import arviz as az
import pandas as pd
import matplotlib.pyplot as plt

# ---- 1. DATA ASSEMBLY ----
# Use OP_V (optimal policy value) as the normative signal
# OP_V represents the true expected value difference for cooperation vs defection

df_fair['OP_V'] = df_mix['OP_V']

if "OP_V" not in df_fair.columns:
    raise RuntimeError("OP_V (optimal policy values) not found in df_fair. Check data preparation.")

# Extract optimal policy values (normative signal)
op_v = np.asarray(df_fair["OP_V"]).astype(float).ravel()
op_v_z = (op_v - op_v.mean()) / (op_v.std() + 1e-8)  # z-score for numerical stability

# Prepare belief (already centered as belief_trial_c)
B_c = belief_trial_c.copy()

# Subject indices from existing data
subj_for_model = subj_idx.copy()

# Ensure valid data
valid_mask = ~(np.isnan(op_v_z) | np.isnan(B_c) | np.isnan(y))
y_valid = y[valid_mask].astype("int8")
op_v_valid = op_v_z[valid_mask].astype(float)
B_valid = B_c[valid_mask].astype(float)
subj_valid = subj_for_model[valid_mask].astype("int32")

n_obs_align = len(y_valid)
n_subj_align = len(np.unique(subj_valid))

print(f"\n=== BELIEF × OPTIMAL POLICY VALUE (OP_V) ALIGNMENT TEST ===")
print(f"n_obs = {n_obs_align}, n_subj = {n_subj_align}")
print(f"OP_V range (z-scored): [{op_v_valid.min():.3f}, {op_v_valid.max():.3f}]")
print(f"Belief range: [{B_valid.min():.3f}, {B_valid.max():.3f}]")


# ---- 2. MODEL ----
coords_align = {
    "obs_id": np.arange(n_obs_align),
    "subj": np.unique(subj_valid),
}

with pm.Model(coords=coords_align) as alignment_model:
    
    y_data = pm.Data("y_data", y_valid, dims="obs_id")
    op_v_data = pm.Data("op_v_data", op_v_valid, dims="obs_id")
    B_data = pm.Data("B_data", B_valid, dims="obs_id")
    subj_data = pm.Data("subj_data", subj_valid, dims="obs_id")

    # random intercepts (subject-level)
    sigma_subj = pm.HalfNormal("sigma_subj", 0.5)
    z_subj = pm.Normal("z_subj", 0, 1, dims="subj")
    alpha_subj = pm.Deterministic("alpha_subj", z_subj * sigma_subj, dims="subj")

    # fixed effects
    alpha = pm.Normal("alpha", 0, 0.5)

    beta_opv = pm.Normal("beta_opv", 0, 1.0)         # normative (OP_V) influence
    beta_B = pm.Normal("beta_B", 0, 0.5)             # baseline belief effect
    beta_int = pm.Normal("beta_int", 0, 0.5)         # 🔥 KEY: belief × OP_V interaction

    logit_p = (
        alpha
        + alpha_subj[subj_data]
        + beta_opv * op_v_data
        + beta_B * B_data
        + beta_int * op_v_data * B_data
    )

    pm.Bernoulli("y", logit_p=logit_p, observed=y_data, dims="obs_id")

    idata_align = pm.sample(
        draws=1000,
        tune=1000,
        chains=4,
        target_accept=0.95,
        random_seed=RANDOM_SEED,
        return_inferencedata=True,
        progressbar=True,
    )


# ---- 3. SUMMARY ----
print("\n=== BELIEF × OP_V ALIGNMENT TEST ===")
print(
    az.summary(
        idata_align,
        var_names=["beta_opv", "beta_B", "beta_int"],
        hdi_prob=0.95,
        round_to=3,
    )
)


# ---- 4. INTERPRETATION ----
beta_int_samples = idata_align.posterior["beta_int"].values.reshape(-1)
beta_opv_samples = idata_align.posterior["beta_opv"].values.reshape(-1)

print("\n=== INTERPRETATION ===")
print(f"Main effect (OP_V): {beta_opv_samples.mean():.3f} [P(>0) = {np.mean(beta_opv_samples > 0):.3f}]")
print(f"Belief × OP_V interaction: {beta_int_samples.mean():.3f} [P(>0) = {np.mean(beta_int_samples > 0):.3f}]")

if np.mean(beta_int_samples > 0) > 0.95:
    print("→ Strong evidence: belief AMPLIFIES sensitivity to optimal policy values")
elif np.mean(beta_int_samples > 0) > 0.75:
    print("→ Moderate evidence for belief-dependent normative alignment")
else:
    print("→ No strong evidence for belief-dependent emphasis on OP_V")


# ---- 5. VISUALIZATION (PUBLICATION-READY) ----
post = idata_align.posterior

beta_opv = post["beta_opv"].values.reshape(-1)
beta_int = post["beta_int"].values.reshape(-1)

# belief levels
b_levels = np.percentile(B_valid, [20, 50, 80])
op_v_grid = np.linspace(np.min(op_v_valid), np.max(op_v_valid), 100)

fig, ax = plt.subplots(figsize=(8, 5.5))

colors = ["#2c7bb6", "#fdae61", "#d7191c"]

for b, col in zip(b_levels, colors):

    slope = beta_opv + beta_int * b
    y_mean = []
    y_low = []
    y_high = []

    for x in op_v_grid:
        logits = slope * x
        p = 1 / (1 + np.exp(-logits))

        y_mean.append(p.mean())
        y_low.append(np.percentile(p, 2.5))
        y_high.append(np.percentile(p, 97.5))

    y_mean = np.array(y_mean)
    y_low = np.array(y_low)
    y_high = np.array(y_high)

    ax.plot(op_v_grid, y_mean, color=col, linewidth=3,
            label=f"Belief = {b + B_c.mean():.2f}")

    ax.fill_between(op_v_grid, y_low, y_high, color=col, alpha=0.2)

# style (publication standards)
ax.set_xlabel("Optimal Policy Value (ΔQ)", fontsize=18)
ax.set_ylabel("P(Forage)", fontsize=18)
ax.set_title("Belief amplifies sensitivity to normative policy value", fontsize=20, pad=15)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", labelsize=14)
ax.grid(alpha=0.3, linestyle="--", axis="y")

ax.legend(frameon=False, fontsize=12, title="Belief Level")

plt.tight_layout()
plt.show()


# %% BELIEF-DRIVEN POLICY ≈ OPTIMAL POLICY VALUE (OP_V) ALIGNMENT TEST
# ==============================================================================
"""Test how well belief-modulated policy aligns with empirical optimal policy values"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

print("\n=== BELIEF-DRIVEN POLICY PREDICTS OP_V ALIGNMENT TEST ===")

# ---- 1. EXTRACT POSTERIOR (flatten draws) ----
post = idata_cont.posterior

beta_E  = post["beta_E"].values.reshape(-1)
beta_W  = post["beta_W"].values.reshape(-1)
gamma_E = post["gamma_E"].values.reshape(-1)
gamma_W = post["gamma_W"].values.reshape(-1)

n_draws = len(beta_E)

# ---- 2. GET OPTIMAL POLICY VALUES FROM DATA ----
if "OP_V" not in df_fair.columns:
    raise RuntimeError("OP_V column not found in df_fair")

op_v_empirical = np.asarray(df_fair["OP_V"]).astype(float).ravel()
op_v_norm = (op_v_empirical - op_v_empirical.mean()) / (op_v_empirical.std() + 1e-8)  # z-score

print(f"OP_V range: [{op_v_norm.min():.3f}, {op_v_norm.max():.3f}]")

# ---- 3. COMPUTE BELIEF-DRIVEN POLICY (PER DRAW) ----
n_obs = len(E)
policy_draws = np.zeros((n_draws, n_obs))

for d in range(n_draws):
    # belief-modulated policy: (beta_E + gamma_E * B)*E + (beta_W + gamma_W * B)*W
    policy_draws[d] = (
        (beta_E[d] + gamma_E[d] * belief_trial) * E +
        (beta_W[d] + gamma_W[d] * belief_trial) * W
    )

print(f"Policy range (posterior mean): [{policy_draws.mean(axis=0).min():.3f}, {policy_draws.mean(axis=0).max():.3f}]")

# ---- 4. POSTERIOR CORRELATION ----
r_vals = np.zeros(n_draws)

for d in range(n_draws):
    if np.std(policy_draws[d]) < 1e-8:
        r_vals[d] = np.nan
    else:
        r_vals[d] = np.corrcoef(policy_draws[d], op_v_norm)[0, 1]

r_vals = r_vals[~np.isnan(r_vals)]

print("\n=== BELIEF POLICY ≈ OP_V (POSTERIOR CORRELATION) ===")
print(f"Mean r: {np.mean(r_vals):.3f}")
print(f"95% CI: [{np.percentile(r_vals,2.5):.3f}, {np.percentile(r_vals,97.5):.3f}]")
print(f"P(r > 0): {np.mean(r_vals > 0):.3f}")

# ---- 5. POSTERIOR REGRESSION (stronger test) ----
slopes = []

for d in range(n_draws):
    if np.std(policy_draws[d]) < 1e-8:
        continue
    slope, _, _, _, _ = stats.linregress(policy_draws[d], op_v_norm)
    slopes.append(slope)

slopes = np.array(slopes)

print("\n=== REGRESSION: OP_V ~ BELIEF POLICY ===")
print(f"Mean slope: {np.mean(slopes):.3f}")
print(f"95% CI: [{np.percentile(slopes,2.5):.3f}, {np.percentile(slopes,97.5):.3f}]")

# ---- 6. MEAN-LEVEL VISUALIZATION DATA ----
policy_mean = policy_draws.mean(axis=0)

# subsample for clean plotting
idx = np.random.choice(n_obs, size=min(1000, n_obs), replace=False)

x = policy_mean[idx]
y_plot = op_v_norm[idx]

# regression line
slope, intercept, r_val, _, _ = stats.linregress(x, y_plot)

x_line = np.linspace(x.min(), x.max(), 100)
y_line = intercept + slope * x_line

# ---- 7. PLOT 1: SCATTER + REGRESSION (PUBLICATION-READY) ----
fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(x, y_plot, s=15, alpha=0.25, color="#2c7bb6", edgecolors="none")
ax.plot(x_line, y_line, color="#d7191c", linewidth=3, label="Posterior mean")

# confidence band (posterior prediction interval)
# plot a subset of posterior regression lines
for d in np.random.choice(n_draws, size=50, replace=False):
    x_tmp = policy_draws[d, idx]
    y_tmp = op_v_norm[idx]
    if np.std(x_tmp) > 1e-8:
        slope_tmp, intercept_tmp, _, _, _ = stats.linregress(x_tmp, y_tmp)
        y_line_tmp = intercept_tmp + slope_tmp * x_line
        ax.plot(x_line, y_line_tmp, color="#d7191c", alpha=0.05, linewidth=1)

ax.set_xlabel("Belief-driven policy signal", fontsize=20)
ax.set_ylabel("Optimal Policy Value (ΔQ)", fontsize=20)
ax.set_title("Belief-modulated policy predicts normative value", fontsize=22, pad=15)

# annotation box
ax.text(
    0.05, 0.95,
    f"r = {np.mean(r_vals):.2f}\n95% CI [{np.percentile(r_vals,2.5):.2f}, {np.percentile(r_vals,97.5):.2f}]",
    transform=ax.transAxes,
    va="top",
    ha="left",
    fontsize=13,
    bbox=dict(facecolor="white", alpha=0.9, edgecolor="black", linewidth=1.5),
    family="serif"
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", labelsize=15)
ax.grid(alpha=0.2, linestyle="--", axis="y")

plt.tight_layout()
plt.show()

# ---- 8. PLOT 2: POSTERIOR DISTRIBUTION OF r ----
fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(r_vals, bins=40, color="#2c7bb6", alpha=0.7, edgecolor="black", linewidth=1.2)
ax.axvline(np.mean(r_vals), color="#d7191c", linestyle="-", linewidth=3, label=f"Mean: {np.mean(r_vals):.3f}")
ax.axvline(0, color="black", linestyle="--", linewidth=2, alpha=0.5)

ax.set_xlabel("Posterior correlation (r)", fontsize=20)
ax.set_ylabel("Posterior samples", fontsize=20)
ax.set_title("Posterior distribution of policy-optimality alignment", fontsize=22, pad=15)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", labelsize=15)
ax.legend(frameon=False, fontsize=13)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.show()

# ---- 9. SUMMARY INTERPRETATION ----
print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)

if np.mean(r_vals) > 0.3:
    strength = "STRONG"
elif np.mean(r_vals) > 0.15:
    strength = "MODERATE"
else:
    strength = "WEAK"

print(f"\n→ {strength} alignment between belief-modulated policy and OP_V")
print(f"  • Posterior mean correlation: {np.mean(r_vals):.3f}")
print(f"  • P(r > 0): {np.mean(r_vals > 0):.1%}")
print(f"  • Posterior regression slope: {np.mean(slopes):.3f}")
print(f"\nConclusion: Belief-driven arbitration {'SUCCESSFULLY PREDICTS' if np.mean(r_vals) > 0.2 else 'FAILS TO PREDICT'} empirical optimal policy values")


# %% Check the exact arbitration mechanism
# ==============================================================================
# X. COMBINED MODEL (BIAS + FEATURE MODULATION)
# ==============================================================================
#
# Interpretation:
# Tests whether belief affects:
# (1) baseline tendency (bias)
# (2) feature sensitivity (energy, weather)
#
# This resolves the ambiguity between the continuous and bias models.
# ------------------------------------------------------------------------------

with pm.Model(coords=coords) as combined_model:

    # --------------------------
    # DATA
    # --------------------------
    y_data = pm.Data("y_data", y, dims="obs_id")
    E_data = pm.Data("E_data", E, dims="obs_id")
    W_data = pm.Data("W_data", W, dims="obs_id")
    D_data = pm.Data("D_data", D, dims="obs_id")
    B_data = pm.Data("B_data", belief_trial_c, dims="obs_id")

    # --------------------------
    # PRIORS (aligned with previous models)
    # --------------------------
    alpha = pm.Normal("alpha", 0.0, 0.5)

    # --- bias component ---
    gamma_bias = pm.Normal("gamma_bias", 0.0, 0.3)

    # --- main effects ---
    beta_D = pm.Normal("beta_D", 0.0, 0.4)
    beta_E = pm.Normal("beta_E", 0.0, 0.4)
    beta_W = pm.Normal("beta_W", 0.0, 0.4)

    # --- belief modulation of features ---
    gamma_E = pm.Normal("gamma_E", 0.0, 0.2)
    gamma_W = pm.Normal("gamma_W", 0.0, 0.2)

    # --------------------------
    # LINEAR PREDICTOR
    # --------------------------
    logit_p = (
        alpha
        + gamma_bias * B_data                      # baseline shift
        + beta_D * D_data
        + (beta_E + gamma_E * B_data) * E_data     # feature modulation
        + (beta_W + gamma_W * B_data) * W_data
    )

    # --------------------------
    # LIKELIHOOD
    # --------------------------
    pm.Bernoulli("y", logit_p=logit_p, observed=y_data, dims="obs_id")

    # --------------------------
    # SAMPLE
    # --------------------------
    idata_combined = sample_nuts()

# ensure log likelihood
idata_combined = ensure_log_likelihood(idata_combined, combined_model)


# ==============================================================================
# X+1. LOO COMPARISON INCLUDING COMBINED MODEL
# ==============================================================================

loo_combined = az.loo(idata_combined, var_name="y")

print("\n=== LOO: COMBINED MODEL ===")
print(loo_combined)

cmp_extended = az.compare(
    {
        "combined": idata_combined,
        "continuous": idata_cont,
        "bias": idata_bias,
        "selective": idata_sel,
        "gain": idata_gain,
        "blend": idata_blend,
    },
    var_name="y",
    ic="loo",
    method="BB-pseudo-BMA",
)

print("\n=== EXTENDED MODEL COMPARISON (WITH COMBINED) ===")
print(cmp_extended)


# ==============================================================================
# X+2. DIAGNOSTICS
# ==============================================================================

print_diagnostics(
    idata_combined,
    "combined_model",
    var_names=[
        "alpha",
        "gamma_bias",
        "beta_D",
        "beta_E",
        "beta_W",
        "gamma_E",
        "gamma_W",
    ],
)


# ==============================================================================
# X+3. KEY PARAMETER TEST (CRITICAL INTERPRETATION)
# ==============================================================================

print("\n=== COMBINED MODEL: MECHANISTIC PARAMETERS ===")

summary_combined = az.summary(
    idata_combined,
    var_names=["gamma_bias", "gamma_E", "gamma_W"],
    hdi_prob=0.95,
    round_to=3,
)

print(summary_combined)


# ==============================================================================
# X+4. INTERPRETATION HELPER (AUTOMATED LOGIC)
# ==============================================================================

gamma_bias_hdi = summary_combined.loc["gamma_bias", ["hdi_2.5%", "hdi_97.5%"]].values
gamma_E_hdi = summary_combined.loc["gamma_E", ["hdi_2.5%", "hdi_97.5%"]].values
gamma_W_hdi = summary_combined.loc["gamma_W", ["hdi_2.5%", "hdi_97.5%"]].values

def credible(hdi):
    return (hdi[0] > 0) or (hdi[1] < 0)

print("\n=== INTERPRETATION ===")

print(f"gamma_bias credible: {credible(gamma_bias_hdi)}")
print(f"gamma_E credible:    {credible(gamma_E_hdi)}")
print(f"gamma_W credible:    {credible(gamma_W_hdi)}")

print("\n--- Conclusion guide ---")

if credible(gamma_bias_hdi) and credible(gamma_W_hdi):
    print("→ BOTH bias and feature modulation are present.")
elif credible(gamma_bias_hdi) and not credible(gamma_W_hdi):
    print("→ Pure bias explanation (no feature modulation).")
elif not credible(gamma_bias_hdi) and credible(gamma_W_hdi):
    print("→ Pure feature modulation (no bias).")
else:
    print("→ Weak / inconclusive effects.")

# %% ARBITRATION TEST: BASELINE vs OPTIMAL NORMATIVE

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from scipy.special import logit

# ------------------------------------------------------------
# 1. HELPER
# ------------------------------------------------------------
def _resolve_var(post, name):
    if name in post:
        return post[name]
    for v in post.data_vars:
        if v.endswith(f"::{name}"):
            return post[v]
    raise KeyError(f"{name} not found")

# ------------------------------------------------------------
# 2. EXTRACT BELIEF (subj × agent)
# ------------------------------------------------------------
belief_post = _resolve_var(idata_belief.posterior, "belief_sa")
belief_vals = np.asarray(belief_post.values)

belief_flat = belief_vals.reshape(-1, *belief_vals.shape[2:])
belief_mean = belief_flat.mean(axis=0)

belief_prob = 1 / (1 + np.exp(-belief_mean))  # (subj, agent)

# ------------------------------------------------------------
# 3. EXTRACT π (SA-level)
# ------------------------------------------------------------
pi_post = _resolve_var(idata_mix.posterior, "pi_sa")
pi_vals = np.asarray(pi_post.values)

pi_flat = pi_vals.reshape(-1, pi_vals.shape[-1])
pi_sa_mean = pi_flat.mean(axis=0)

# ------------------------------------------------------------
# 4. BUILD SA MAP
# ------------------------------------------------------------
sa_map = (
    df_mix[["sa_idx", "subj_idx", "agent_idx"]]
    .drop_duplicates()
    .sort_values("sa_idx")
)

belief_sa = belief_prob[
    sa_map["subj_idx"].values,
    sa_map["agent_idx"].values
]

# ------------------------------------------------------------
# 5. BUILD TRIAL-LEVEL STRUCTURE
# ------------------------------------------------------------
df_tmp = df_mix.copy()

R = df_cmp["R"].values
S = df_cmp["S"].values
T = df_cmp["Tpay"].values
P = df_cmp["P"].values

# belief per trial
belief_trial = belief_sa[df_tmp["sa_idx"].values]

# ------------------------------------------------------------
# 6A. PURE OPTIMAL POLICY (objective task structure)
# ------------------------------------------------------------
dq_pure_trial = df_cmp["OP_V"].values
df_tmp["op_value_pure"] = dq_pure_trial

op_value_pure_sa = (
    df_tmp.groupby("sa_idx")["op_value_pure"]
    .mean()
    .sort_index()
    .values
)

op_value_pure_sa = (op_value_pure_sa - op_value_pure_sa.mean()) / op_value_pure_sa.std()

# ------------------------------------------------------------
# 6B. BELIEF-CONDITIONED OPTIMAL POLICY (subjective structure)
# ------------------------------------------------------------
Q_coop_opt = belief_trial * R + (1 - belief_trial) * S
Q_def_opt  = belief_trial * T + (1 - belief_trial) * P

normative_opt_trial = Q_coop_opt - Q_def_opt

df_tmp["norm_belief"] = normative_opt_trial

norm_belief_sa = (
    df_tmp.groupby("sa_idx")["norm_belief"]
    .mean()
    .sort_index()
    .values
)

norm_belief_sa = (norm_belief_sa - norm_belief_sa.mean()) / norm_belief_sa.std()

# ------------------------------------------------------------
# 7. BUILD DATAFRAMES
# ------------------------------------------------------------
df_base = pd.DataFrame({
    "pi": pi_sa_mean,
    "belief": belief_sa,
    "op_value": op_value_pure_sa,
    "subj": sa_map["subj_idx"].values
})

df_opt = pd.DataFrame({
    "pi": pi_sa_mean,
    "belief": belief_sa,
    "op_value": norm_belief_sa,
    "subj": sa_map["subj_idx"].values
})

df_comp = pd.DataFrame({
    "pi": pi_sa_mean,
    "belief": belief_sa,
    "op_obj": op_value_pure_sa,
    "op_bel": norm_belief_sa,
    "subj": sa_map["subj_idx"].values
})

# standardize predictors
for label, df_ in [
    ("Model A (pure optimal policy)", df_base),
    ("Model B (belief-conditioned optimal policy)", df_opt),
]:
    df_["belief_z"] = (df_["belief"] - df_["belief"].mean()) / df_["belief"].std()
    df_["norm_z"]   = (df_["op_value"] - df_["op_value"].mean()) / df_["op_value"].std()
    print(f"{label} - Correlation (belief, norm):", np.corrcoef(df_["belief_z"], df_["norm_z"])[0, 1])

df_comp["belief_z"] = (df_comp["belief"] - df_comp["belief"].mean()) / df_comp["belief"].std()
df_comp["obj_z"] = (df_comp["op_obj"] - df_comp["op_obj"].mean()) / df_comp["op_obj"].std()
df_comp["bel_z"] = (df_comp["op_bel"] - df_comp["op_bel"].mean()) / df_comp["op_bel"].std()

print("\nCompetition model correlations (belief, OP_objective, OP_belief):")
print(
    df_comp[["belief_z", "obj_z", "bel_z"]]
    .corr()
    .rename(
        columns={"belief_z": "belief", "obj_z": "OP_objective", "bel_z": "OP_belief"},
        index={"belief_z": "belief", "obj_z": "OP_objective", "bel_z": "OP_belief"},
    )
)

# ------------------------------------------------------------
# 8. FUNCTION: FIT MODEL
# ------------------------------------------------------------
def fit_model(df):

    with pm.Model() as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

        beta_belief = pm.Normal("beta_belief", 0.0, 1.0)
        beta_norm   = pm.Normal("beta_norm", 0.0, 1.0)

        sigma = pm.HalfNormal("sigma", 1.0)

        mu = (
            a_s[df["subj"].values] +
            beta_belief * df["belief_z"].values +
            beta_norm   * df["norm_z"].values
        )

        eps = 1e-5
        pi = np.clip(df["pi"].values, eps, 1 - eps)
        y = logit(pi)

        pm.Normal("y", mu=mu, sigma=sigma, observed=y)

        idata = sample_standardized_nuts(model=model)

    return idata


def fit_competition_model(df):

    with pm.Model() as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

        beta_belief = pm.Normal("beta_belief", 0.0, 1.0)
        beta_obj = pm.Normal("beta_obj", 0.0, 1.0)
        beta_bel = pm.Normal("beta_bel", 0.0, 1.0)

        sigma = pm.HalfNormal("sigma", 1.0)

        mu = (
            a_s[df["subj"].values] +
            beta_belief * df["belief_z"].values +
            beta_obj * df["obj_z"].values +
            beta_bel * df["bel_z"].values
        )

        eps = 1e-5
        pi = np.clip(df["pi"].values, eps, 1 - eps)
        y = logit(pi)

        pm.Normal("y", mu=mu, sigma=sigma, observed=y)

        idata = sample_standardized_nuts(model=model)

    return idata

# ------------------------------------------------------------
# 9. FIT MODELS (SEQUENTIAL WITH CLEANUP)
# ------------------------------------------------------------
import gc

print("\nFitting Model A: PURE OPTIMAL POLICY...")
idata_base = fit_model(df_base)
print("\n=== MODEL A: PURE OPTIMAL POLICY ===")
print(az.summary(idata_base, var_names=["beta_belief", "beta_norm"]))
del idata_base
gc.collect()

print("\nFitting Model B: BELIEF-CONDITIONED OPTIMAL POLICY...")
idata_opt = fit_model(df_opt)
print("\n=== MODEL B: BELIEF-CONDITIONED OPTIMAL POLICY ===")
print(az.summary(idata_opt, var_names=["beta_belief", "beta_norm"]))
del idata_opt
gc.collect()

print("\nFitting Model C: COMPETITION (belief + OP_objective + OP_belief)...")
idata_comp = fit_competition_model(df_comp)
print("\n=== MODEL C: COMPETITION MODEL ===")
print(az.summary(idata_comp, var_names=["beta_belief", "beta_obj", "beta_bel"]))
del idata_comp
gc.collect()

# ------------------------------------------------------------
# 11. INTERPRETATION
# ------------------------------------------------------------
print("\n=== INTERPRETATION ===")
print("Model A: Pure optimal policy (objective task structure)")
print("Model B: Belief-conditioned optimal policy (subjective structure)")
print("Model C: Competition model (belief + OP_objective + OP_belief)")

print("\nKey test:")
print("- If beta_belief significant in both → belief drives arbitration")
print("- If beta_norm weak in both → value does NOT drive arbitration")
print("- In Model C, OP_objective and OP_belief compete for shared variance")
print("- The OP term that survives in Model C carries unique explanatory power")


# %% HARD POLICY SPACE ARBITRATION TEST (PURE vs BELIEF-CONDITIONED OPTIMAL)

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from scipy.special import logit

# ------------------------------------------------------------
# 1. HELPERS
# ------------------------------------------------------------
def _resolve_var(post, name):
    if name in post:
        return post[name]
    for v in post.data_vars:
        if v.endswith(f"::{name}"):
            return post[v]
    raise KeyError(f"{name} not found")


def hard_policy(delta, eps=1e-8):
    """
    Map ΔQ → policy:
    ΔQ > 0 → 1 (forage)
    ΔQ < 0 → 0 (loot)
    ΔQ ≈ 0 → 0.5 (indifferent)
    """
    policy = np.zeros_like(delta)

    policy[delta > eps] = 1.0
    policy[delta < -eps] = 0.0
    policy[np.abs(delta) <= eps] = 0.5

    return policy

# ------------------------------------------------------------
# 2. EXTRACT BELIEF
# ------------------------------------------------------------
belief_post = _resolve_var(idata_belief.posterior, "belief_sa")
belief_vals = np.asarray(belief_post.values)

belief_flat = belief_vals.reshape(-1, *belief_vals.shape[2:])
belief_mean = belief_flat.mean(axis=0)

belief_prob = 1 / (1 + np.exp(-belief_mean))

# ------------------------------------------------------------
# 3. EXTRACT π
# ------------------------------------------------------------
pi_post = _resolve_var(idata_mix.posterior, "pi_sa")
pi_vals = np.asarray(pi_post.values)

pi_flat = pi_vals.reshape(-1, pi_vals.shape[-1])
pi_sa_mean = pi_flat.mean(axis=0)

# ------------------------------------------------------------
# 4. SA MAP
# ------------------------------------------------------------
sa_map = (
    df_mix[["sa_idx", "subj_idx", "agent_idx"]]
    .drop_duplicates()
    .sort_values("sa_idx")
)

belief_sa = belief_prob[
    sa_map["subj_idx"].values,
    sa_map["agent_idx"].values
]

# ------------------------------------------------------------
# 5. TRIAL STRUCTURE
# ------------------------------------------------------------
df_tmp = df_mix.copy()

R = df_cmp["R"].values
S = df_cmp["S"].values
T = df_cmp["Tpay"].values
P = df_cmp["P"].values

belief_trial = belief_sa[df_tmp["sa_idx"].values]

# ------------------------------------------------------------
# 6A. PURE OPTIMAL HARD POLICY (objective task structure)
# ------------------------------------------------------------
dq_pure_trial = df_cmp["OP_V"].values
delta_base = dq_pure_trial

policy_base_trial = hard_policy(delta_base)

df_tmp["op_policy_pure"] = policy_base_trial

op_policy_pure_sa = (
    df_tmp.groupby("sa_idx")["op_policy_pure"]
    .mean()
    .sort_index()
    .values
)

op_policy_pure_sa = (op_policy_pure_sa - op_policy_pure_sa.mean()) / op_policy_pure_sa.std()

# ------------------------------------------------------------
# 6B. BELIEF-CONDITIONED OPTIMAL HARD POLICY (subjective structure)
# ------------------------------------------------------------
Q_coop_opt = belief_trial * R + (1 - belief_trial) * S
Q_def_opt  = belief_trial * T + (1 - belief_trial) * P

delta_opt = Q_coop_opt - Q_def_opt

policy_opt_trial = hard_policy(delta_opt)

df_tmp["op_policy_belief"] = policy_opt_trial

op_policy_belief_sa = (
    df_tmp.groupby("sa_idx")["op_policy_belief"]
    .mean()
    .sort_index()
    .values
)

op_policy_belief_sa = (op_policy_belief_sa - op_policy_belief_sa.mean()) / op_policy_belief_sa.std()

# ------------------------------------------------------------
# 7. DATAFRAMES
# ------------------------------------------------------------
df_base = pd.DataFrame({
    "pi": pi_sa_mean,
    "belief": belief_sa,
    "op_policy": op_policy_pure_sa,
    "subj": sa_map["subj_idx"].values
})

df_opt = pd.DataFrame({
    "pi": pi_sa_mean,
    "belief": belief_sa,
    "op_policy": op_policy_belief_sa,
    "subj": sa_map["subj_idx"].values
})

for label, df_ in [
    ("Hard Model A (pure optimal policy)", df_base),
    ("Hard Model B (belief-conditioned optimal policy)", df_opt),
]:
    df_["belief_z"] = (df_["belief"] - df_["belief"].mean()) / df_["belief"].std()
    df_["norm_z"] = (df_["op_policy"] - df_["op_policy"].mean()) / df_["op_policy"].std()
    print(f"{label} - Correlation (belief, norm):", np.corrcoef(df_["belief_z"], df_["norm_z"])[0, 1])

# ------------------------------------------------------------
# 8. MODEL FUNCTION
# ------------------------------------------------------------
def fit_model(df):

    with pm.Model() as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

        beta_belief = pm.Normal("beta_belief", 0.0, 1.0)
        beta_norm = pm.Normal("beta_norm", 0.0, 1.0)

        sigma = pm.HalfNormal("sigma", 1.0)

        mu = (
            a_s[df["subj"].values] +
            beta_belief * df["belief_z"].values +
            beta_norm * df["norm_z"].values
        )

        eps = 1e-5
        pi = np.clip(df["pi"].values, eps, 1 - eps)
        y = logit(pi)

        pm.Normal("y", mu=mu, sigma=sigma, observed=y)

        idata = sample_standardized_nuts(model=model)

    return idata

# ------------------------------------------------------------
# 9. FIT MODELS
# ------------------------------------------------------------
print("\nFitting HARD Model A: PURE OPTIMAL POLICY...")
idata_base = fit_model(df_base)

print("\nFitting HARD Model B: BELIEF-CONDITIONED OPTIMAL POLICY...")
idata_opt = fit_model(df_opt)

# ------------------------------------------------------------
# 10. RESULTS
# ------------------------------------------------------------
print("\n=== HARD MODEL A: PURE OPTIMAL POLICY ===")
print(az.summary(idata_base, var_names=["beta_belief", "beta_norm"]))

print("\n=== HARD MODEL B: BELIEF-CONDITIONED OPTIMAL POLICY ===")
print(az.summary(idata_opt, var_names=["beta_belief", "beta_norm"]))

# ------------------------------------------------------------
# 11. INTERPRETATION
# ------------------------------------------------------------
print("\n=== INTERPRETATION ===")
print("beta_belief → meta-control signal")
print("beta_norm → alignment with argmax policy (sign of ΔQ)")

# %% BELIEF → POLICY ARBITRATION (FULL ANALYSIS: LINEAR vs NONLINEAR)

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. PREPARE DATA (SA LEVEL)
# ------------------------------------------------------------
belief = df_sa["belief"].values
pi = df_sa["pi"].values
subj = df_sa["subj"].values

# avoid boundary issues for Beta likelihood
eps = 1e-5
pi = np.clip(pi, eps, 1 - eps)

# standardize belief
belief_z = (belief - belief.mean()) / belief.std()

# ------------------------------------------------------------
# 2. LINEAR MODEL (BASELINE)
# ------------------------------------------------------------
with pm.Model() as model_linear:

    # subject intercepts
    a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

    beta = pm.Normal("beta", 0.0, 1.0)

    # linear predictor (mapped to (0,1))
    mu = pm.math.sigmoid(
        a_s[subj] +
        beta * belief_z
    )

    # precision
    kappa = pm.HalfNormal("kappa", 10.0)

    # Beta likelihood
    pm.Beta("y", alpha=mu * kappa, beta=(1 - mu) * kappa, observed=pi)

    idata_lin = sample_standardized_nuts(model=model_linear)

# ------------------------------------------------------------
# 3. NONLINEAR (SIGMOIDAL GATING MODEL)
# ------------------------------------------------------------
with pm.Model() as model_nl:

    # subject intercepts
    a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

    # nonlinear mapping parameters
    alpha = pm.Normal("alpha", 0.0, 1.0)
    beta  = pm.Normal("beta", 0.0, 1.0)

    # sigmoid gating
    mu = pm.math.sigmoid(
        a_s[subj] +
        alpha +
        beta * belief_z
    )

    kappa = pm.HalfNormal("kappa", 10.0)

    pm.Beta("y", alpha=mu * kappa, beta=(1 - mu) * kappa, observed=pi)

    idata_nl = sample_standardized_nuts(model=model_nl)

# ------------------------------------------------------------
# 4. MODEL COMPARISON (CRITICAL)
# ------------------------------------------------------------
print("\n=== MODEL COMPARISON ===")
cmp = az.compare(
    {"linear": idata_lin, "nonlinear": idata_nl},
    method="BB-pseudo-BMA",
    ic="loo"
)
print(cmp)

# Clean up linear model to save memory
del idata_lin
gc.collect()

# ------------------------------------------------------------
# 5. EXTRACT POSTERIOR
# ------------------------------------------------------------
alpha_s = idata_nl.posterior["alpha"].values.flatten()
beta_s  = idata_nl.posterior["beta"].values.flatten()

print("\n=== NONLINEAR PARAMETERS ===")
print(f"alpha mean: {alpha_s.mean():.3f}")
print(f"beta mean: {beta_s.mean():.3f}")
print(f"95% CI beta: [{np.percentile(beta_s,2.5):.3f}, {np.percentile(beta_s,97.5):.3f}]")

# ------------------------------------------------------------
# 6. PLOT MAPPING
# ------------------------------------------------------------
x = np.linspace(belief.min(), belief.max(), 200)
x_z = (x - belief.mean()) / belief.std()

# sample curves
curves = []
for a, b in zip(alpha_s[::10], beta_s[::10]):
    curves.append(1 / (1 + np.exp(-(a + b * x_z))))
curves = np.array(curves)

mean_curve = curves.mean(axis=0)
low = np.percentile(curves, 2.5, axis=0)
high = np.percentile(curves, 97.5, axis=0)

fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    belief, pi,
    alpha=0.7, s=70,
    color="#3498db", edgecolor="black", linewidth=1.2,
    label="Subject-agent data"
)

ax.plot(x, mean_curve, linewidth=3.5, color="#e74c3c", label="Posterior mean")
ax.fill_between(x, low, high, alpha=0.2, color="#e74c3c", label="95% credible interval")

ax.set_xlabel("Belief (probability)", fontsize=18)
ax.set_ylabel("BLEND weight (π)", fontsize=18)
ax.set_title("Belief → Policy Arbitration Mapping", fontsize=20)

ax.tick_params(axis="both", which="major", labelsize=14)
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="best", frameon=True, fontsize=12)

plt.tight_layout()
plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 7. OPTIONAL: THRESHOLD (INTERPRETABILITY)
# ------------------------------------------------------------
threshold = -alpha_s / beta_s
print("\n=== IMPLIED THRESHOLD (belief where π=0.5) ===")
print(f"Mean threshold: {threshold.mean():.3f}")
print(f"95% CI: [{np.percentile(threshold,2.5):.3f}, {np.percentile(threshold,97.5):.3f}]")

# ------------------------------------------------------------
# 8. INTERPRETATION
# ------------------------------------------------------------
print("\n=== INTERPRETATION ===")

if cmp.loc["nonlinear", "rank"] == 0:
    print("Nonlinear model preferred → evidence for gating / threshold arbitration.")
else:
    print("No strong evidence for nonlinearity → arbitration likely graded.")

print("Belief acts as a meta-control signal shaping policy arbitration.")

# %% ADDITIONAL ANALYSES: OP vs BELIEF (TRIAL-LEVEL + ORTHOGONALIZATION)
"""=== OP and belief-based OP predict prediction and independence. ==="""
# ============================================================

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

NUTS_DRAWS = 1000
NUTS_TUNE = 1000
NUTS_CHAINS = 4
NUTS_CORES = 4
NUTS_TARGET_ACCEPT = 0.9

print("\n=== ADDITIONAL ANALYSES: OP vs BELIEF (TRIAL-LEVEL + ORTHOGONALIZATION) ===")

# ------------------------------------------------------------
# 0) Sanity checks + data extraction
# ------------------------------------------------------------
if "df_mix" not in globals():
    raise RuntimeError("`df_mix` not found. Run the BLEND section first so trial-level aligned data are available.")

df_mix = df_mix.copy()

def _get_first_existing_col(df_in, candidates, label):
    for c in candidates:
        if c in df_in.columns:
            return c
    raise RuntimeError(f"Missing required column for {label}. Tried: {candidates}")


needs_obj = "dQ_objective" not in df_mix.columns
needs_bel = "dQ_belief" not in df_mix.columns

if needs_obj or needs_bel:
    print("Computing missing trial-level OP predictors from recorded state variables and fitted belief...")

    if all(c in df_mix.columns for c in ["R", "S", "Tpay", "P"]):
        R_trial = df_mix["R"].astype(float).to_numpy()
        S_trial = df_mix["S"].astype(float).to_numpy()
        T_trial = df_mix["Tpay"].astype(float).to_numpy()
        P_trial = df_mix["P"].astype(float).to_numpy()
    else:
        if "mdp_q_table" in globals():
            q_table_additional = np.asarray(mdp_q_table)
        elif "pure_MDP" in globals() and callable(pure_MDP):
            q_table_additional, _ = pure_MDP()
            q_table_additional = np.asarray(q_table_additional)
        else:
            raise RuntimeError(
                "Cannot compute trial payoffs (R,S,T,P): neither payoff columns nor `mdp_q_table`/`pure_MDP` are available."
            )

        if "state_self" in df_mix.columns:
            s_idx_add = pd.to_numeric(df_mix["state_self"], errors="coerce").astype(int).to_numpy()
        else:
            e_self_col = _get_first_existing_col(
                df_mix,
                ["current_energy_participant", "participant_state_start"],
                "participant energy state",
            )
            e_other_col = _get_first_existing_col(
                df_mix,
                ["current_energy_agent", "agent_state_start"],
                "agent energy state",
            )

            e_self = pd.to_numeric(df_mix[e_self_col], errors="coerce").astype(int).to_numpy()
            e_other = pd.to_numeric(df_mix[e_other_col], errors="coerce").astype(int).to_numpy()
            s_idx_add = e_self * 3 + e_other

        weather_col = _get_first_existing_col(df_mix, ["weather_type", "weather_good"], "weather type")
        day_col = _get_first_existing_col(df_mix, ["day_idx", "current_day"], "day index")

        w_raw = pd.to_numeric(df_mix[weather_col], errors="coerce").to_numpy()
        d_raw = pd.to_numeric(df_mix[day_col], errors="coerce").to_numpy()

        w_unique = sorted(pd.Series(w_raw).dropna().unique().tolist())
        if set(w_unique).issubset({0, 1}):
            w_idx_add = w_raw.astype(int)
        elif set(w_unique).issubset({1, 2}):
            w_idx_add = (w_raw.astype(int) - 1)
        else:
            w_idx_add = (w_raw > np.nanmedian(w_raw)).astype(int)

        if np.nanmin(d_raw) >= 1:
            d_idx_add = (d_raw.astype(int) - 1)
        else:
            d_idx_add = d_raw.astype(int)

        s_idx_add = np.clip(s_idx_add, 0, q_table_additional.shape[0] - 1)
        w_idx_add = np.clip(w_idx_add, 0, q_table_additional.shape[1] - 1)
        d_idx_add = np.clip(d_idx_add, 0, q_table_additional.shape[2] - 1)

        q_slice = q_table_additional[s_idx_add, w_idx_add, d_idx_add, :]
        R_trial = q_slice[:, 0].astype(float)
        S_trial = q_slice[:, 1].astype(float)
        T_trial = q_slice[:, 2].astype(float)
        P_trial = q_slice[:, 3].astype(float)

    if needs_obj:
        if "OP_V" in df_mix.columns:
            dq_objective = pd.to_numeric(df_mix["OP_V"], errors="coerce").astype(float).to_numpy()
        else:
            if "agent_id" in df_mix.columns:
                p_agent = pd.to_numeric(df_mix["agent_id"], errors="coerce").map({0: 1.0, 1: 0.5, 2: 0.0}).to_numpy()
            elif "agent_type" in df_mix.columns:
                p_agent = (
                    df_mix["agent_type"]
                    .astype(str)
                    .str.lower()
                    .map({"allc": 1.0, "rand": 0.5, "alld": 0.0})
                    .to_numpy()
                )
            else:
                p_agent = np.full(len(df_mix), 0.5, dtype=float)

            p_agent = np.where(np.isfinite(p_agent), p_agent, 0.5)
            q_coop_obj = p_agent * R_trial + (1.0 - p_agent) * S_trial
            q_def_obj = p_agent * T_trial + (1.0 - p_agent) * P_trial
            dq_objective = q_coop_obj - q_def_obj

        df_mix["dQ_objective"] = dq_objective

    if needs_bel:
        if "idata_belief" not in globals():
            raise RuntimeError(
                "`dQ_belief` is missing and `idata_belief` is unavailable. Run the belief model section first."
            )

        if "subj_idx" in df_mix.columns:
            subj_idx_add = pd.to_numeric(df_mix["subj_idx"], errors="coerce").astype(int).to_numpy()
        elif "subj_id" in df_mix.columns:
            subj_idx_add = df_mix["subj_id"].astype("category").cat.codes.astype(int).to_numpy()
        else:
            raise RuntimeError("Cannot compute belief-based OP: missing `subj_idx` or `subj_id` in df_mix.")

        if "_resolve_var" in globals() and callable(_resolve_var):
            try:
                belief_post_add = _resolve_var(idata_belief.posterior, "belief_sa")
            except Exception:
                belief_post_add = None
        else:
            belief_post_add = None

        if belief_post_add is None:
            if "belief_sa" in idata_belief.posterior:
                belief_post_add = idata_belief.posterior["belief_sa"]
            else:
                prefixed_bel = [v for v in idata_belief.posterior.data_vars if v.endswith("::belief_sa")]
                if len(prefixed_bel) != 1:
                    raise RuntimeError("Could not resolve `belief_sa` in idata_belief posterior.")
                belief_post_add = idata_belief.posterior[prefixed_bel[0]]

        belief_vals_add = np.asarray(belief_post_add.values)
        if belief_vals_add.ndim != 4:
            raise RuntimeError(
                f"Unexpected `belief_sa` shape: {belief_vals_add.shape}; expected (chain, draw, subj, agent)."
            )

        belief_prob_sa = 1.0 / (1.0 + np.exp(-belief_vals_add.reshape(-1, belief_vals_add.shape[-2], belief_vals_add.shape[-1]).mean(axis=0)))
        belief_prob_subj = belief_prob_sa.mean(axis=1)

        if subj_idx_add.max() >= len(belief_prob_subj):
            raise RuntimeError(
                "Subject index in df_mix exceeds fitted belief subjects. "
                f"max subj_idx={subj_idx_add.max()}, available={len(belief_prob_subj)}."
            )

        belief_trial = belief_prob_subj[subj_idx_add]
        q_coop_bel = belief_trial * R_trial + (1.0 - belief_trial) * S_trial
        q_def_bel = belief_trial * T_trial + (1.0 - belief_trial) * P_trial
        df_mix["dQ_belief"] = q_coop_bel - q_def_bel

if "subj_idx" in df_mix.columns:
    df_mix["_subj_idx_additional"] = pd.to_numeric(df_mix["subj_idx"], errors="coerce").astype(int)
elif "subj_id" in df_mix.columns:
    df_mix["_subj_idx_additional"] = df_mix["subj_id"].astype("category").cat.codes.astype(int)
else:
    raise RuntimeError("Missing `subj_idx`/`subj_id` for additional OP/BELIEF trial-level models.")

required_cols_additional = ["participant_forages", "sa_idx", "_subj_idx_additional", "dQ_objective", "dQ_belief"]
missing_cols_additional = [c for c in required_cols_additional if c not in df_mix.columns]
if missing_cols_additional:
    raise RuntimeError(
        "Missing required columns for additional OP/BELIEF analyses after auto-construction: "
        f"{missing_cols_additional}."
    )

df_additional = df_mix[required_cols_additional].copy()
df_additional = df_additional.dropna().reset_index(drop=True)

if len(df_additional) == 0:
    raise RuntimeError("No rows left after dropping NA values in required OP/BELIEF columns.")

y_add = df_additional["participant_forages"].astype(int).to_numpy()
sa_add = df_additional["sa_idx"].astype(int).to_numpy()
subj_add = df_additional["_subj_idx_additional"].astype(int).to_numpy()
dq_obj_raw = df_additional["dQ_objective"].astype(float).to_numpy()
dq_bel_raw = df_additional["dQ_belief"].astype(float).to_numpy()

if not np.isin(y_add, [0, 1]).all():
    raise RuntimeError("`participant_forages` must be binary (0/1) for Bernoulli models.")

n_obs_add = len(y_add)
n_subj_add = int(np.max(subj_add) + 1)
if sa_add.min() < 0:
    raise RuntimeError("`sa_idx` contains negative indices, which is invalid for indexing random effects.")
if subj_add.min() < 0:
    raise RuntimeError("Subject index for additional models contains negative values.")

print(f"n_obs={n_obs_add}, n_subject={n_subj_add}, n_subject_agent={int(np.max(sa_add) + 1)}")


# ------------------------------------------------------------
# 1) Helpers
# ------------------------------------------------------------
def _zscore_safe(x):
    x = np.asarray(x, dtype=float)
    sd = np.std(x)
    if not np.isfinite(sd) or sd < 1e-12:
        raise RuntimeError("Cannot standardize predictor with near-zero variance.")
    return (x - np.mean(x)) / sd


def _resolve_var_local(post, name):
    if "_resolve_var" in globals() and callable(_resolve_var):
        try:
            return _resolve_var(post, name)
        except Exception:
            pass
    if name in post:
        return post[name]
    for var_name in post.data_vars:
        if var_name.endswith(f"::{name}"):
            return post[var_name]
    raise KeyError(f"{name} not found in posterior variables.")


def _finalize_idata_with_loo(idata_obj, model_obj, model_name):
    try:
        if hasattr(idata_obj, "log_likelihood") and ("y" in idata_obj.log_likelihood):
            loo_obj = az.loo(idata_obj, var_name="y", pointwise=False)
            return idata_obj, loo_obj
    except Exception:
        pass

    try:
        idata_obj = pm.compute_log_likelihood(idata_obj, model=model_obj)
    except Exception:
        pass

    if ((not hasattr(idata_obj, "log_likelihood")) or ("y" not in idata_obj.log_likelihood)) and ("_ensure_log_likelihood" in globals()):
        try:
            idata_obj = _ensure_log_likelihood(idata_obj, model=model_obj, var_name="y")
        except Exception:
            pass

    if (not hasattr(idata_obj, "log_likelihood")) or ("y" not in idata_obj.log_likelihood):
        raise RuntimeError(f"Missing trial-level log_likelihood `y` for model: {model_name}")

    loo_obj = az.loo(idata_obj, var_name="y", pointwise=False)

    # Refit problematic observations if Pareto-k is high (best-effort fallback)
    try:
        pareto_k_vals = np.asarray(loo_obj.pareto_k)
        n_bad = int(np.sum(np.isfinite(pareto_k_vals) & (pareto_k_vals > 0.7)))
    except Exception:
        n_bad = 0

    if n_bad > 0:
        print(f"[{model_name}] Pareto-k > 0.7 for {n_bad} observations; attempting reloo...")
        reloo_ok = False
        try:
            if hasattr(pm, "stats") and hasattr(pm.stats, "reloo"):
                loo_obj = pm.stats.reloo(idata_obj, model=model_obj, var_name="y")
                reloo_ok = True
        except Exception:
            reloo_ok = False

        if not reloo_ok:
            try:
                loo_obj = az.reloo(idata_obj)
                reloo_ok = True
            except Exception:
                reloo_ok = False

        if not reloo_ok:
            print(f"[{model_name}] reloo backend unavailable; using original PSIS-LOO estimates.")

    return idata_obj, loo_obj


def _attach_manual_loglik_trial_model(idata_obj, x_dict):
    """Best-effort fallback: manually attach Bernoulli log_likelihood for y."""
    if hasattr(idata_obj, "log_likelihood") and ("y" in idata_obj.log_likelihood):
        return idata_obj

    try:
        import xarray as xr
    except Exception:
        return idata_obj

    try:
        post = idata_obj.posterior
        a_s_post = np.asarray(_resolve_var_local(post, "a_s").values)  # (chain, draw, n_subj)

        eta = a_s_post[..., subj_add]  # (chain, draw, n_obs)
        for beta_name, x_values in x_dict.items():
            beta_post = np.asarray(_resolve_var_local(post, beta_name).values)  # (chain, draw)
            eta = eta + beta_post[..., None] * np.asarray(x_values, dtype=float)[None, None, :]

        p = 1.0 / (1.0 + np.exp(-eta))
        p = np.clip(p, 1e-9, 1.0 - 1e-9)

        y_obs = np.asarray(y_add, dtype=float)[None, None, :]
        loglik = y_obs * np.log(p) + (1.0 - y_obs) * np.log(1.0 - p)

        ll_da = xr.DataArray(
            loglik,
            dims=("chain", "draw", "obs_dim_0"),
            coords={
                "chain": post.coords["chain"].values if "chain" in post.coords else np.arange(loglik.shape[0]),
                "draw": post.coords["draw"].values if "draw" in post.coords else np.arange(loglik.shape[1]),
                "obs_dim_0": np.arange(loglik.shape[2]),
            },
        )

        if hasattr(idata_obj, "log_likelihood"):
            idata_obj.log_likelihood["y"] = ll_da
        else:
            idata_obj.add_groups({"log_likelihood": {"y": ll_da}})
    except Exception:
        pass

    return idata_obj


def _fit_trial_level_model(model_name, x_dict, beta_names):
    with pm.Model(name=model_name) as model_obj:
        # Subject baseline
        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj_add)

        linear_term = a_s[subj_add]
        for beta_name in beta_names:
            pm.Normal(beta_name, 0.0, 1.0)

        for beta_name, x_values in x_dict.items():
            linear_term = linear_term + model_obj[beta_name] * x_values

        pm.Bernoulli("y", logit_p=linear_term, observed=y_add)

        idata_obj = sample_standardized_nuts(model=model_obj, idata_kwargs={"log_likelihood": True})

    if not hasattr(idata_obj, "posterior"):
        try:
            idata_obj = pm.to_inference_data(idata_obj, model=model_obj)
        except Exception:
            try:
                idata_obj = az.from_pymc(trace=idata_obj, model=model_obj)
            except Exception:
                pass

    if (not hasattr(idata_obj, "log_likelihood")) or ("y" not in idata_obj.log_likelihood):
        idata_obj = _attach_manual_loglik_trial_model(idata_obj, x_dict)

    idata_obj, loo_obj = _finalize_idata_with_loo(idata_obj, model_obj, model_name)
    return idata_obj, loo_obj


# ------------------------------------------------------------
# 2) Predictor construction
# ------------------------------------------------------------
dq_obj_z = _zscore_safe(dq_obj_raw)
dq_bel_z = _zscore_safe(dq_bel_raw)

# Orthogonalize objective OP wrt belief OP (on original scale), then standardize residual
X_orth = np.column_stack([np.ones(n_obs_add), dq_bel_raw])
beta_orth = np.linalg.lstsq(X_orth, dq_obj_raw, rcond=None)[0]
dq_obj_resid = dq_obj_raw - X_orth @ beta_orth
dq_obj_resid_z = _zscore_safe(dq_obj_resid)

# Interaction term from standardized components
dq_int_z = _zscore_safe(dq_obj_z * dq_bel_z)


# ------------------------------------------------------------
# 3) Fit requested models
# ------------------------------------------------------------
print("\n=== FITTING: OBJECTIVE OP MODEL ===")
idata_objective_op, loo_objective_op = _fit_trial_level_model(
    model_name="objective_OP_model",
    x_dict={"beta_obj": dq_obj_z},
    beta_names=["beta_obj"],
)

print("\n=== FITTING: BELIEF-BASED OP MODEL ===")
idata_belief_op, loo_belief_op = _fit_trial_level_model(
    model_name="belief_OP_model",
    x_dict={"beta_bel": dq_bel_z},
    beta_names=["beta_bel"],
)

print("\n=== FITTING: COMBINED MODEL ===")
idata_combined, loo_combined = _fit_trial_level_model(
    model_name="combined_OP_model",
    x_dict={"beta_obj": dq_obj_z, "beta_bel": dq_bel_z},
    beta_names=["beta_obj", "beta_bel"],
)

print("\n=== FITTING: ORTHOGONALIZED OP MODEL ===")
idata_orthogonalized_op, loo_orthogonalized_op = _fit_trial_level_model(
    model_name="orthogonalized_OP_model",
    x_dict={"beta_obj_resid": dq_obj_resid_z},
    beta_names=["beta_obj_resid"],
)

print("\n=== FITTING: INTERACTION MODEL ===")
idata_interaction, loo_interaction = _fit_trial_level_model(
    model_name="interaction_OP_model",
    x_dict={"beta_obj": dq_obj_z, "beta_bel": dq_bel_z, "beta_int": dq_int_z},
    beta_names=["beta_obj", "beta_bel", "beta_int"],
)

# Clear intermediate models to save memory
del idata_objective_op, idata_belief_op, idata_combined, idata_orthogonalized_op
gc.collect()

# Keep only final loo objects for comparison
print("\n=== PSIS-LOO SUMMARY ===")
print("(LOO objects retained for model comparison; intermediate InferenceData objects cleared)")


# ------------------------------------------------------------
# 5) Model comparison
# ------------------------------------------------------------
print("\n=== MODEL COMPARISON: OBJECTIVE/BELIEF/COMBINED/ORTH/INTERACTION ===")
cmp_additional = az.compare(
    {
        "objective_OP": idata_objective_op,
        "belief_OP": idata_belief_op,
        "combined": idata_combined,
        "orthogonalized_OP": idata_orthogonalized_op,
        "interaction": idata_interaction,
    },
    var_name="y",
)
print(cmp_additional)


# ------------------------------------------------------------
# 6) Parameter summaries (requested key parameters)
# ------------------------------------------------------------
print("\n=== PARAMETER SUMMARY: beta_obj ===")
try:
    print(az.summary(idata_objective_op, var_names=[_resolve_var_local(idata_objective_op.posterior, "beta_obj").name]))
except Exception:
    try:
        print(az.summary(idata_combined, var_names=[_resolve_var_local(idata_combined.posterior, "beta_obj").name]))
    except Exception:
        print("beta_obj not found in fitted posteriors.")

print("\n=== PARAMETER SUMMARY: beta_bel ===")
try:
    print(az.summary(idata_belief_op, var_names=[_resolve_var_local(idata_belief_op.posterior, "beta_bel").name]))
except Exception:
    try:
        print(az.summary(idata_combined, var_names=[_resolve_var_local(idata_combined.posterior, "beta_bel").name]))
    except Exception:
        print("beta_bel not found in fitted posteriors.")

print("\n=== PARAMETER SUMMARY: beta_obj_resid ===")
try:
    print(
        az.summary(
            idata_orthogonalized_op,
            var_names=[_resolve_var_local(idata_orthogonalized_op.posterior, "beta_obj_resid").name],
        )
    )
except Exception:
    print("beta_obj_resid not found in orthogonalized model posterior.")

print("\n=== PARAMETER SUMMARY: beta_int ===")
try:
    print(az.summary(idata_interaction, var_names=[_resolve_var_local(idata_interaction.posterior, "beta_int").name]))
except Exception:
    print("beta_int not found in interaction model posterior.")

# %% TRIAL-LEVEL NORMATIVE ALIGNMENT TEST (BLEND → OP_V)

import pymc as pm
import numpy as np
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ------------------------------------------------------------
# 1. CHECK INPUTS
# ------------------------------------------------------------
if "OP_V" not in df_cmp.columns:
    raise RuntimeError("df_cmp must contain OP_V")

if len(p_mix_hat) != len(df_mix):
    raise RuntimeError("p_mix_hat length mismatch")

# ------------------------------------------------------------
# 2. BUILD TRIAL-LEVEL DATA
# ------------------------------------------------------------
df_trial = df_mix.copy()

df_trial["OP"] = df_cmp["OP_V"].values
df_trial["p_blend"] = p_mix_hat

# subject index
subj = df_trial["subj_idx"].values.astype("int32")
n_subj = int(df_trial["subj_idx"].nunique())

# standardize predictor
p_z = (df_trial["p_blend"] - df_trial["p_blend"].mean()) / df_trial["p_blend"].std()

# outcome (can standardize if needed)
OP = df_trial["OP"].values

# ------------------------------------------------------------
# 3. HIERARCHICAL REGRESSION
# ------------------------------------------------------------
with pm.Model() as model_align:

    # subject-level intercepts
    a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

    # slope: does blend model predict optimal policy?
    beta_blend = pm.Normal("beta_blend", 0.0, 1.0)

    sigma = pm.HalfNormal("sigma", 1.0)

    mu = a_s[subj] + beta_blend * p_z

    pm.Normal("y", mu=mu, sigma=sigma, observed=OP)

    idata_align = sample_standardized_nuts(model=model_align)

# ------------------------------------------------------------
# 4. RESULTS
# ------------------------------------------------------------
print("\n=== TRIAL-LEVEL ALIGNMENT: BLEND → OP_V ===")
print(az.summary(idata_align, var_names=["beta_blend"]))

# ------------------------------------------------------------
# 5. PLOT (MODEL-BASED, FULL OP RANGE)
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))

# ------------------------------------------------------------
# 1. Prepare grid
# ------------------------------------------------------------
x_grid = np.linspace(df_trial["p_blend"].min(), df_trial["p_blend"].max(), 100)
x_grid_z = (x_grid - df_trial["p_blend"].mean()) / df_trial["p_blend"].std()

# ------------------------------------------------------------
# 2. Extract posterior
# ------------------------------------------------------------
posterior = idata_align.posterior

beta_samples = posterior["beta_blend"].values.reshape(-1)
a_samples = posterior["a_s"].values.reshape(-1, n_subj)

# population-level intercept
a_mean_samples = a_samples.mean(axis=1)

# ------------------------------------------------------------
# 3. Posterior predictive
# ------------------------------------------------------------
y_pred = a_mean_samples[:, None] + beta_samples[:, None] * x_grid_z[None, :]

# ------------------------------------------------------------
# 4. Summary stats
# ------------------------------------------------------------
y_mean = y_pred.mean(axis=0)
y_low = np.percentile(y_pred, 2.5, axis=0)
y_high = np.percentile(y_pred, 97.5, axis=0)

# ------------------------------------------------------------
# 5. Plot line + CI (publication-ready)
# ------------------------------------------------------------
ax.plot(x_grid, y_mean, color="#e74c3c", linewidth=3.5, label="Posterior mean")

ax.fill_between(
    x_grid,
    y_low,
    y_high,
    color="#e74c3c",
    alpha=0.2,
    linewidth=0,
    label="95% credible interval"
)

# Force full OP_V range
op_min = df_trial["OP"].min()
op_max = df_trial["OP"].max()
padding = 0.05 * (op_max - op_min)
ax.set_ylim(op_min - padding, op_max + padding)

# Labels (publication specs)
ax.set_xlabel("Blend model prediction (p)", fontsize=18)
ax.set_ylabel("Optimal policy value (ΔQ)", fontsize=18)
ax.set_title("Trial-level alignment: policy blending vs optimal structure", fontsize=20)

ax.tick_params(axis="both", which="major", labelsize=14)
ax.grid(alpha=0.3, linestyle="--")

# Posterior annotation box
ci_low, ci_high = np.percentile(beta_samples, [2.5, 97.5])

ax.text(
    0.65, 0.15,
    f"$\\beta = {beta_samples.mean():.3f}$\n95% CI [{ci_low:.3f}, {ci_high:.3f}]",
    transform=ax.transAxes,
    fontsize=14,
    fontstyle="italic",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="black", alpha=0.85, linewidth=1.5)
)

ax.legend(loc="upper left", frameon=True, fontsize=12)

plt.tight_layout()
plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 6. INTERPRETATION
# ------------------------------------------------------------
print("\n=== INTERPRETATION ===")
print("beta_blend > 0 → blend policy aligns with optimal policy")
print("beta_blend ≈ 0 → blend policy independent of optimal structure")
print("beta_blend < 0 → systematic deviation from optimal policy")

# %%
# %% ORTHOGONALIZED BELIEF-DEPENDENT POLICY SWITCHING (LOGIT BELIEF)
""" Ortho switch depending on the belief state (logit-scale belief) """
# ============================================================

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from scipy.stats import zscore

def sample_standardized_nuts(model=None, idata_kwargs=None):
    """Publication-standardized NUTS sampling used across all model fits."""
    kwargs = {"log_likelihood": True} if idata_kwargs is None else idata_kwargs
    return pm.sample(
        draws=NUTS_DRAWS,
        tune=NUTS_TUNE,
        chains=NUTS_CHAINS,
        cores=1,
        target_accept=NUTS_TARGET_ACCEPT,
        init="jitter+adapt_diag",
        random_seed=RANDOM_SEED,
        return_inferencedata=True,
        idata_kwargs=kwargs,
        progressbar=True,
    )

# ------------------------------------------------------------
# 1. OUTCOME & INDICES
# ------------------------------------------------------------
df_cmp = df.copy().reset_index(drop=True)
df_ana = df_cmp.copy().reset_index(drop=True)
df_mix = df_cmp.copy().reset_index(drop=True)


df = df_ana
y = df["participant_forages"].astype("int8").values

if "sa_id" not in df.columns:
    if {"subj_id", "agent_id"}.issubset(df.columns):
        df["sa_id"] = pd.Categorical(
            list(zip(df["subj_id"], df["agent_id"]))
        ).codes.astype("int32")
    elif "subj_id" in df.columns:
        df["sa_id"] = pd.Categorical(df["subj_id"]).codes.astype("int32")
        print("[Policy Switching] agent_id missing; using subject-only index.")
    else:
        raise RuntimeError("Need subj_id (and ideally agent_id) to build sa_id.")

sa_idx = df["sa_id"].astype("int32").values
n_sa = int(df["sa_id"].nunique())

# ------------------------------------------------------------
# 2. RAW FEATURES
# ------------------------------------------------------------

# Weather (dummy coded 0/1)
x_weather = df["weather_type"].astype("float32").values
W = x_weather[:, None]

# Energy (z-scored)
x_energy = zscore(df["current_energy_participant"].values)

n_weather = W.shape[1]

# ------------------------------------------------------------
# 3. MODEL
# ------------------------------------------------------------

with pm.Model(name="Belief_Modulated_Policy_Orthogonalized") as model:

    # --------------------------------------------------------
    # SUBJECT–AGENT INTERCEPT
    # --------------------------------------------------------
    a_sa = pm.Normal("a_sa", 0.0, 1.0, shape=n_sa)

    # --------------------------------------------------------
    # LATENT BELIEF (LOGIT SCALE)
    # --------------------------------------------------------
    mu_b = pm.Normal("mu_b", 0.0, 1.0)
    sigma_b = pm.HalfNormal("sigma_b", 1.0)

    z_b = pm.Normal("z_b", 0.0, 1.0, shape=n_sa)

    belief_logit = pm.Deterministic(
        "belief_logit",
        mu_b + sigma_b * z_b
    )

    # ---- USE LOGIT BELIEF FOR ORTHOGONALIZATION ----
    belief_c = belief_logit - belief_logit.mean()

    # --------------------------------------------------------
    # ORTHOGONALIZE FEATURES W.R.T BELIEF (LOGIT SCALE)
    # --------------------------------------------------------

    denom = pm.math.dot(belief_c[sa_idx], belief_c[sa_idx]) + 1e-8

    # Energy residual
    beta_E_proj = pm.math.dot(belief_c[sa_idx], x_energy) / denom
    E_resid = x_energy - beta_E_proj * belief_c[sa_idx]

    # Weather residual
    W_resid_list = []
    for j in range(n_weather):
        wj = W[:, j]
        beta_w_proj = pm.math.dot(belief_c[sa_idx], wj) / denom
        W_resid_list.append(wj - beta_w_proj * belief_c[sa_idx])

    W_resid = pt.stack(W_resid_list, axis=1)

    # --------------------------------------------------------
    # MAIN EFFECTS
    # --------------------------------------------------------
    beta_belief = pm.Normal("beta_belief", 0.0, 1.0)
    beta_energy = pm.Normal("beta_energy", 0.0, 1.0)
    beta_weather = pm.Normal("beta_weather", 0.0, 1.0, shape=n_weather)

    # --------------------------------------------------------
    # BELIEF-DEPENDENT REWEIGHTING
    # --------------------------------------------------------
    gamma_energy = pm.Normal("gamma_energy", 0.0, 1.0)
    gamma_weather = pm.Normal("gamma_weather", 0.0, 1.0, shape=n_weather)

    # --------------------------------------------------------
    # LINEAR PREDICTOR
    # --------------------------------------------------------
    logits = (
        a_sa[sa_idx]
        + beta_belief * belief_c[sa_idx]
        + beta_energy * E_resid
        + pt.dot(W_resid, beta_weather)
        + gamma_energy * belief_c[sa_idx] * E_resid
        + pt.dot(W_resid, gamma_weather) * belief_c[sa_idx]
    )

    pm.Bernoulli("y", logit_p=logits, observed=y)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------
    idata_policy = sample_standardized_nuts(model=model)

idata_policy = pm.to_inference_data(idata_policy, model=model)
# idata_policy = pm.compute_log_likelihood(idata_policy, model=model)

print("✓ Orthogonalized belief–policy model (logit belief) fitted.")

az.summary(
    idata_policy,
    var_names=[
        "Belief_Modulated_Policy_Orthogonalized::gamma_energy",
        "Belief_Modulated_Policy_Orthogonalized::gamma_weather",
        "Belief_Modulated_Policy_Orthogonalized::beta_energy",
        "Belief_Modulated_Policy_Orthogonalized::beta_weather",
        "Belief_Modulated_Policy_Orthogonalized::beta_belief",
    ],
    hdi_prob=0.95
)

# Forest plot for orthogonalized model (replication)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.labelsize": 20,
    "axes.titlesize": 22,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})

# ------------------------------------------------------------
# 1. Load CSV
# ------------------------------------------------------------

# ------------------------------------------------------------
# 1. Create summary DataFrame directly from fitted model
# ------------------------------------------------------------

summary_vars = [
    "Belief_Modulated_Policy_Orthogonalized::beta_belief",
    "Belief_Modulated_Policy_Orthogonalized::beta_weather",
    "Belief_Modulated_Policy_Orthogonalized::beta_energy",
    "Belief_Modulated_Policy_Orthogonalized::gamma_weather",
    "Belief_Modulated_Policy_Orthogonalized::gamma_energy",
]

df = (
    az.summary(
        idata_policy,
        var_names=summary_vars,
        hdi_prob=0.95,
        round_to=None,
    )
    .reset_index()
    .rename(columns={"index": "term"})
)

print(df[["term", "mean", "hdi_2.5%", "hdi_97.5%"]])

# df = pd.read_csv("ortho_model_rep.csv")
# df = df.rename(columns={df.columns[0]: "term"})

# Clean names
df["term"] = df["term"].str.split("::").str[-1]
df["term"] = df["term"].str.replace(r"\[0\]", "", regex=True)

# Rename for display
rename_map = {
    "beta_belief": "Belief (Main Effect)",
    "beta_weather": "Weather (Main Effect)",
    "beta_energy": "Energy (Main Effect)",
    "gamma_weather": "Belief × Weather",
    "gamma_energy": "Belief × Energy",
}

df["label"] = df["term"].map(rename_map)

# ------------------------------------------------------------
# 2. Explicit desired order
# ------------------------------------------------------------

desired_order = [
    "Belief (Main Effect)",
    "Weather (Main Effect)",
    "Energy (Main Effect)",
    "Belief × Weather",
    "Belief × Energy",
]

df = df.set_index("label").loc[desired_order].reset_index()

labels = df["label"].values
means = df["mean"].values
hdi_lower = df["hdi_2.5%"].values
hdi_upper = df["hdi_97.5%"].values

# ------------------------------------------------------------
# 3. forest plot
# ------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt

# Global figure typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 20,
    "axes.labelsize": 24,
    "axes.titlesize": 26,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "axes.linewidth": 1.8,
})

fig, ax = plt.subplots(figsize=(13, 7.5))

y_pos = np.arange(len(labels))

# 95% HDIs
for i in range(len(labels)):
    ax.hlines(
        y=y_pos[i],
        xmin=hdi_lower[i],
        xmax=hdi_upper[i],
        color="#2ecc71",
        linewidth=4,
        alpha=0.80,
        zorder=2,
    )

# Posterior means
ax.scatter(
    means,
    y_pos,
    color="#2ecc71",
    edgecolor="black",
    s=220,
    linewidth=2.2,
    zorder=3,
)

# Zero-reference line
ax.axvline(
    0,
    linestyle="--",
    color="gray",
    linewidth=2.2,
    alpha=0.9,
    zorder=1,
)

# Axis labels and ticks
ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=21)
ax.invert_yaxis()

ax.set_xlabel(
    "Coefficient estimate (95% HDI)",
    fontsize=24,
    labelpad=16,
)

ax.set_title(
    "Orthogonalized Belief × Policy Model",
    fontsize=26,
    pad=22,
)

ax.tick_params(
    axis="x",
    which="major",
    labelsize=20,
    width=1.8,
    length=7,
    pad=8,
)

ax.tick_params(
    axis="y",
    which="major",
    labelsize=21,
    width=0,
    length=0,
    pad=12,
)

# Grid and frame
ax.grid(
    axis="x",
    alpha=0.25,
    linestyle="--",
    linewidth=1.5,
)

ax.grid(axis="y", visible=False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Add vertical space around first and last rows
ax.set_ylim(len(labels) - 0.4, -0.6)

plt.tight_layout()

# # Publication export
# plt.savefig(
#     "orthogonalized_belief_policy_forest.png",
#     dpi=600,
#     bbox_inches="tight",
# )

plt.show()

# Orthogonalized Belief-Dependent Policy Visualization (LOGIT)
""" Plot and summarize orthogonalized joint belief–policy model (logit belief) """
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import arviz as az
from scipy.special import expit, logit

post_policy = idata_policy.posterior
policy_vars = list(post_policy.data_vars)

# ------------------------------------------------------------
# Helper: resolve posterior variable names safely
# ------------------------------------------------------------

def _resolve_policy_var(base_name, available_vars):
    if base_name in available_vars:
        return base_name
    prefixed = [v for v in available_vars if v.endswith(f"::{base_name}")]
    if len(prefixed) == 1:
        return prefixed[0]
    suffix = [v for v in available_vars if v.endswith(base_name)]
    if len(suffix) == 1:
        return suffix[0]
    return None


def _flatten_param(name):
    arr = np.asarray(post_policy[name].values)
    return arr.reshape(-1, *arr.shape[2:]) if arr.ndim > 1 else arr.reshape(-1)


def _plot_mean_hdi(ax, x, samples_2d, color, label):
    mean_line = samples_2d.mean(axis=0)
    hdi = az.hdi(samples_2d, hdi_prob=0.95)
    ax.plot(x, mean_line, color=color, linewidth=3, label=label)
    ax.fill_between(x, hdi[:, 0], hdi[:, 1], alpha=0.2, color=color)


# ------------------------------------------------------------
# Extract posterior parameters
# ------------------------------------------------------------

name_beta_belief = _resolve_policy_var("beta_belief", policy_vars)
name_beta_energy = _resolve_policy_var("beta_energy", policy_vars)
name_beta_weather = _resolve_policy_var("beta_weather", policy_vars)
name_gamma_energy = _resolve_policy_var("gamma_energy", policy_vars)
name_gamma_weather = _resolve_policy_var("gamma_weather", policy_vars)
name_belief = _resolve_policy_var("belief_logit", policy_vars)

if name_belief is None:
    raise KeyError("Could not resolve belief_logit in posterior.")

beta_belief = _flatten_param(name_beta_belief)
beta_energy = _flatten_param(name_beta_energy)
beta_weather = _flatten_param(name_beta_weather)
gamma_energy = _flatten_param(name_gamma_energy)
gamma_weather = _flatten_param(name_gamma_weather)

belief_draws = _flatten_param(name_belief)
belief_mean = belief_draws.mean()

# ------------------------------------------------------------
# BELIEF GRID (LOGIT SCALE — CORRECTED)
# ------------------------------------------------------------

belief_grid_prob = np.linspace(0.05, 0.95, 100)
belief_grid_logit = logit(belief_grid_prob)
b_c_grid = belief_grid_logit - belief_mean

# ------------------------------------------------------------
# Feature levels (match preprocessing)
# ------------------------------------------------------------

fit_df = df_cmp

energy_levels_orig = np.array([1.0, 2.0])
energy_levels_z = (
    energy_levels_orig - fit_df["current_energy_participant"].mean()
) / fit_df["current_energy_participant"].std()

weather_levels_orig = np.array([0.0, 1.0])
weather_levels_z = (
    weather_levels_orig - fit_df["weather_type"].mean()
) / fit_df["weather_type"].std()

# ============================================================
# FIGURE 1 — MAIN BELIEF EFFECT
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

logits = beta_belief[:, None] * b_c_grid[None, :]
prob = expit(logits)

_plot_mean_hdi(ax, belief_grid_prob, prob, "#3498db", "Main belief effect")

ax.set_xlabel("Belief (Cooperation Probability)")
ax.set_ylabel("P(Forage)")
ax.set_title("Main Effect of Belief (Orthogonalized Model)")
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.show()

# ============================================================
# FIGURE 2 — BELIEF × ENERGY
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

for e_val, color, label in zip(
    energy_levels_z,
    ["#e74c3c", "#2ecc71"],
    ["Energy 1 (low)", "Energy 2 (high)"]
):
    slope = beta_energy[:, None] + gamma_energy[:, None] * b_c_grid[None, :]
    logits = beta_belief[:, None] * b_c_grid[None, :] + slope * e_val
    _plot_mean_hdi(ax, belief_grid_prob, expit(logits), color, label)

ax.set_xlabel("Belief")
ax.set_ylabel("P(Forage)")
ax.set_title("Belief × Energy Interaction")
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.show()

# ============================================================
# FIGURE 3 — BELIEF × WEATHER
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

for w_val, color, label in zip(
    weather_levels_z,
    ["#e74c3c", "#2ecc71"],
    ["Bad Weather", "Good Weather"]
):
    slope = beta_weather[:, None] + gamma_weather[:, None] * b_c_grid[None, :]
    logits = beta_belief[:, None] * b_c_grid[None, :] + slope * w_val
    _plot_mean_hdi(ax, belief_grid_prob, expit(logits), color, label)

ax.set_xlabel("Belief")
ax.set_ylabel("P(Forage)")
ax.set_title("Belief × Weather Interaction")
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.show()

# ============================================================
# FIGURE 4 — RAW POLICY WEIGHTS VS BELIEF
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

energy_weight = beta_energy[:, None] + gamma_energy[:, None] * b_c_grid[None, :]
weather_weight = beta_weather[:, None] + gamma_weather[:, None] * b_c_grid[None, :]

_plot_mean_hdi(ax, belief_grid_prob, energy_weight, "#e74c3c", "Energy Weight")
_plot_mean_hdi(ax, belief_grid_prob, weather_weight, "#2ecc71", "Weather Weight")

ax.axhline(0, linestyle="--", color="black", linewidth=2)
ax.set_xlabel("Belief")
ax.set_ylabel("Policy Weight (logit)")
ax.set_title("Energy vs Weather Weight by Belief")
ax.legend()
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.show()

# ============================================================
# FIGURE 5 — POLICY IMPORTANCE VS BELIEF
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

energy_importance = np.abs(energy_weight)
weather_importance = np.abs(weather_weight)

_plot_mean_hdi(ax, belief_grid_prob, energy_importance, "#e74c3c", "Energy Importance")
_plot_mean_hdi(ax, belief_grid_prob, weather_importance, "#2ecc71", "Weather Importance")

ax.set_xlabel("Belief")
ax.set_ylabel("|Policy Weight| (logit)")
ax.set_title("Policy Importance vs Belief")
ax.legend()
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.show()


