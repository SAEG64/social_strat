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
skip_optimize = True  # Set to True when debugging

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
        "cxx=,"                 # ← empty cxx disables C compilation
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

def compute_transition_probabilities(n_joint_states = 9, n_weather_types = 2, n_days = 3, n_outcomes = 4, autoencoder=None):
    """
    Compute full transition matrix using numpy operations (no PyTensor).
    Optionally applies autoencoder noise if provided.
    
    Args:
        n_joint_states: Number of joint energy states (default 9)
        n_weather_types: Number of weather types (default 2)
        n_days: Number of days (default 3)
        n_outcomes: Number of outcome types (default 4: R, S, T, P)
        autoencoder: TransitionAutoencoder instance for adding structured noise (optional)
    
    Returns:
        transition_matrix: numpy array of shape (n_joint_states, n_joint_states, n_weather_types, n_days, 4)
        If autoencoder provided, also returns noisy version with same shape
    """
    # Initialize transition matrix: (current_state, next_state, weather, day, outcome)
    transition_matrix = np.zeros((n_joint_states, n_joint_states, n_weather_types, n_days, n_outcomes))

    # Iterate over all combinations to fill the transition matrix
    for current_state in range(n_joint_states):
        # Decode current joint state
        current_p_energy = current_state // 3  # 0, 1, 2
        current_a_energy = current_state % 3   # 0, 1, 2
        
        for weather_idx in range(n_weather_types):  # 0 (bad), 1 (good)
            
            for day_idx in range(n_days):  # 0, 1, 2
                # Compute success probabilities for each outcome type
                success_probs = {
                    'R': get_success_probability(weather_idx, 'R', one_dead=(current_p_energy == 0 or current_a_energy == 0)),
                    'S': get_success_probability(weather_idx, 'S', one_dead=(current_p_energy == 0 or current_a_energy == 0)),
                    'T': get_success_probability(weather_idx, 'T', one_dead=(current_p_energy == 0 or current_a_energy == 0)),
                    'P': get_success_probability(weather_idx, 'P', one_dead=(current_p_energy == 0 or current_a_energy == 0))
                }
                
                # For each outcome, compute transition probabilities
                for outcome_idx, outcome_key in enumerate(['R', 'S', 'T', 'P']):
                    success_prob = success_probs[outcome_key]
                    
                    # Compute participant energy transitions based on current energy and outcome
                    if current_p_energy == 2:  # High energy participant
                        if outcome_key == 'R':
                            p_energy_0, p_energy_1, p_energy_2 = 0.0, 1.0-success_prob, success_prob
                        elif outcome_key == 'S':
                            if current_a_energy == 0:
                                p_energy_0, p_energy_1, p_energy_2 = 0.0, 1.0-success_prob, success_prob
                            else:
                                p_energy_0, p_energy_1, p_energy_2 = 1.0-success_prob, 0.0, success_prob
                        elif outcome_key == 'T':
                            # If agent is dead, T is equivalent to P
                            if current_a_energy == 0:
                                p_energy_0, p_energy_1, p_energy_2 = 0.0, 1.0, 0.0
                            else:
                                p_energy_0, p_energy_1, p_energy_2 = 0.0, 0.0, 1.0
                        else:  # 'P'
                            p_energy_0, p_energy_1, p_energy_2 = 0.0, 1.0, 0.0
                            
                    elif current_p_energy == 1:  # Medium energy participant
                        if outcome_key == 'R':
                            p_energy_0, p_energy_1, p_energy_2 = 1.0-success_prob, 0.0, success_prob
                        elif outcome_key == 'S':
                            # If agent is dead, S has same success probability but one energy level higher
                            if current_a_energy == 0:
                                p_energy_0, p_energy_1, p_energy_2 = 1.0-success_prob, 0.0, success_prob
                            else:
                                p_energy_0, p_energy_1, p_energy_2 = 1.0-success_prob, success_prob, 0.0
                        elif outcome_key == 'T':
                            # If agent is dead, T is equivalent to P
                            if current_a_energy == 0:
                                p_energy_0, p_energy_1, p_energy_2 = 1.0, 0.0, 0.0
                            else:
                                p_energy_0, p_energy_1, p_energy_2 = 0.0, 0.0, 1.0
                        else:  # 'P'
                            p_energy_0, p_energy_1, p_energy_2 = 1.0, 0.0, 0.0
                            
                    else:  # current_p_energy == 0 (death state)
                        p_energy_0, p_energy_1, p_energy_2 = 1.0, 0.0, 0.0
                    
                    # Compute agent energy transitions (mirror participant logic)
                    if current_a_energy == 2:
                        if outcome_key == 'R':
                            a_p0, a_p1, a_p2 = 0.0, 1.0-success_prob, success_prob
                        elif outcome_key == 'S':
                            if current_p_energy == 0:
                                a_p0, a_p1, a_p2 = 0.0, 1.0, 0.0
                            else:
                                a_p0, a_p1, a_p2 = 0.0, 0.0, 1.0
                        elif outcome_key == 'T':
                            # If participant is dead, T is equivalent to P
                            if current_p_energy == 0:
                                a_p0, a_p1, a_p2 = 0.0, 1.0-success_prob, success_prob
                            else:
                                a_p0, a_p1, a_p2 = 1.0-success_prob, 0.0, success_prob
                        else:  # 'P'
                            a_p0, a_p1, a_p2 = 0.0, 1.0, 0.0
                            
                    elif current_a_energy == 1:
                        if outcome_key == 'R':
                            a_p0, a_p1, a_p2 = 1.0-success_prob, 0.0, success_prob
                        elif outcome_key == 'S':
                            if current_p_energy == 0:
                                a_p0, a_p1, a_p2 = 1.0, 0.0, 0.0
                            else:
                                a_p0, a_p1, a_p2 = 0.0, 0.0, 1.0
                        elif outcome_key == 'T':
                            # If participant is dead, T is equivalent to P
                            if current_p_energy == 0:
                                a_p0, a_p1, a_p2 = 1.0-success_prob, 0.0, success_prob
                            else:
                                a_p0, a_p1, a_p2 = 1.0-success_prob, success_prob, 0.0
                        else:  # 'P'
                            a_p0, a_p1, a_p2 = 1.0, 0.0, 0.0
                            
                    else:  # current_a_energy == 0 (death state)
                        a_p0, a_p1, a_p2 = 1.0, 0.0, 0.0
                    
                    # Create joint transition vector (9 elements)
                    transition_vector = np.array([
                        p_energy_0 * a_p0, p_energy_0 * a_p1, p_energy_0 * a_p2,
                        p_energy_1 * a_p0, p_energy_1 * a_p1, p_energy_1 * a_p2,
                        p_energy_2 * a_p0, p_energy_2 * a_p1, p_energy_2 * a_p2
                    ])
                    
                    transition_matrix[current_state, :, weather_idx, day_idx, outcome_idx] = transition_vector
    
    return transition_matrix

def pure_MDP():
    """Get pure MDP Q-values without noise for specified agent type
    Args:
        agent_type: 'rand', 'allC', 'allD'
    Returns:
        q_table: numpy array of shape (9, 2, 4, 2) for (state, weather, day, action)
        trans_mat: numpy array of transition probabilities
        ib_ae: trained IBAutoencoder instance
    """
    trans_mat_pure = np.array(compute_transition_probabilities())
    q_table_pure = np.zeros((9, 2, 4, 4))  # (state, weather, day+1, action)
    q_table_pure[:3, :, :, :] = -1

    # Prep training data
    for update_day in range(2, -1, -1):
        next_day_idx = update_day + 1
        max_q_next_day = np.max(q_table_pure[:, :, next_day_idx, :], axis=-1)
        next_state_values = np.mean(max_q_next_day, axis=1)
        
        # Get transitions for each outcome from the provided matrix
        R_trans = trans_mat_pure[:, :, :, update_day, 0]
        S_trans = trans_mat_pure[:, :, :, update_day, 1]
        T_trans = trans_mat_pure[:, :, :, update_day, 2]
        P_trans = trans_mat_pure[:, :, :, update_day, 3]
        
        # Expected rewards using transitions
        exp_R = np.sum(R_trans * next_state_values[None, :, None], axis=1)
        exp_S = np.sum(S_trans * next_state_values[None, :, None], axis=1)
        exp_T = np.sum(T_trans * next_state_values[None, :, None], axis=1)
        exp_P = np.sum(P_trans * next_state_values[None, :, None], axis=1)
        
        # Bellman equation updates (Value Iteration)
        q_table_pure[:, :, update_day, 0] = exp_R
        q_table_pure[:, :, update_day, 1] = exp_S
        q_table_pure[:, :, update_day, 2] = exp_T
        q_table_pure[:, :, update_day, 3] = exp_P

    X = trans_mat_pure
    Y = q_table_pure
    # Y_bin = Y[:,:,:3,1] - Y[:,:,:3,0]

    return Y, X

# %% Prep Data
""" Prepare data for parametric belief update model """
# =============================================================================
import numpy as np
import pandas as pd

# === DEBUG: restrict number of subjects (set to None for full data) ===
N_SUBJECTS = 28   # e.g. 5 for debugging, or None for all

# === Get MDP Q-table ===
mdp_q_table, _ = pure_MDP()   # shape: (9, 2, 4, 4)

# Ensure ordering
dat_REV = dat_REV.sort_values(["subj_id", "agent_type", "forest_nr", "current_day"])

# =====================================================
# 1. Compute state_self
# =====================================================
dat_REV["state_self"] = (
    dat_REV["current_energy_participant"].astype(int) * 3 +
    dat_REV["current_energy_agent"].astype(int)
).astype(int)

print("state_self min/max:", dat_REV["state_self"].min(), dat_REV["state_self"].max())

# =====================================================
# 2. Day index and weather index normalization
# =====================================================
dat_REV["weather_type"] = dat_REV["weather_type"].astype(int)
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
    print(f"[DEBUG] Restricting to {len(keep_subjects)} subjects:", keep_subjects)
else:
    keep_subjects = all_subjects
    print("Using all subjects:", keep_subjects)

# =====================================================
# 5B. Compute minimal length across SUBJECT–AGENT sequences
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
print(f"Minimal length across subject–agent sequences: T_min = {T_min}")

# =====================================================
# 5C. Build CROPPED subject sequences (subject = concat of cropped subj–agent blocks)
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
        df_sa = df_sa.iloc[:T_min].copy()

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

print("\nPrepared CROPPED subj_data for", len(subj_data), "subjects.")
print("Each subject–agent block inside subj_data is cropped to length T_min =", T_min)

# %% PYMC BELIEF MODELS
"""=== PyMC model: simple belief RW + corner-constrained agent effect ==="""
# =============================================================================
import pymc as pm
import pytensor.tensor as pt
from pymc.math import sigmoid
import pytensor as ptt
from patsy import dmatrix

# -----------------------------------------------------------
# PREP subj_data AS NUMPY ARRAYS + BLOCK STRUCTURE
# -----------------------------------------------------------
tensor_data = []
n_agents = 3

for d in subj_data:

    acto = np.asarray(d["opp_action"], dtype="int8")
    acts = np.asarray(d["part_action"], dtype="int8")
    aids = np.asarray(d["agent_id"], dtype="int32")

    success = np.asarray(d["success"], dtype="int8")  # <-- FIXED

    R    = np.asarray(d["R"], dtype="float64")
    S    = np.asarray(d["S"], dtype="float64")
    Tpay = np.asarray(d["Tpay"], dtype="float64")
    P    = np.asarray(d["P"], dtype="float64")

    T_len = acts.shape[0]

    assert (
        acto.shape[0] == T_len
        and aids.shape[0] == T_len
        and success.shape[0] == T_len          # <-- ADD THIS
        and R.shape[0] == T_len
        and S.shape[0] == T_len
        and Tpay.shape[0] == T_len
        and P.shape[0] == T_len
    ), "All per-trial arrays must have the same length per subject."

    n_blocks = T_len // T_min
    assert n_blocks * T_min == T_len, "T_len must be divisible by T_min"

    block_id = np.repeat(np.arange(n_blocks, dtype="int32"), T_min)

    is_block_start = np.zeros(T_len, dtype="int8")
    is_block_start[0::T_min] = 1

    succ_prev = np.zeros(T_len, dtype="float32")
    n_prev    = np.zeros(T_len, dtype="float32")

    succ = 0
    n = 0
    for t in range(T_len):
        if is_block_start[t] == 1:
            succ = 0
            n = 0

        succ_prev[t] = succ
        n_prev[t]    = n

        succ += int(success[t])   # robust
        n += 1

    # -------------------------
    # Package for PyMC
    # -------------------------
    tensor_data.append(
        {
            "acto": acto,
            "acts": acts,
            "aids": aids,

            "success": success,
            "succ_prev": succ_prev,
            "n_prev": n_prev,

            "R": R,
            "S": S,
            "T": Tpay,
            "P": P,

            "block_id": block_id,
            "is_block_start": is_block_start,

            "T_len": T_len,
            "n_blocks": n_blocks,
        }
    )

print("Prepared tensor_data with block structure for", len(tensor_data), "subjects.")

# -----------------------------------------------------------
# STACK data across subjects (requires equal T_len and n_blocks)
# -----------------------------------------------------------
n_subj = len(tensor_data)
T_len = tensor_data[0]["T_len"]
n_blocks = tensor_data[0]["n_blocks"]
n_agents = 3

# sanity checks
for i, d in enumerate(tensor_data):
    assert d["T_len"] == T_len, f"Subject {i} has different T_len"
    assert d["n_blocks"] == n_blocks, f"Subject {i} has different n_blocks"

opp_all   = np.stack([d["acto"] for d in tensor_data]).astype("int8")        # (S, T)
act_all   = np.stack([d["acts"] for d in tensor_data]).astype("int8")        # (S, T)
agent_all = np.stack([d["aids"] for d in tensor_data]).astype("int32")       # (S, T)

R_all     = np.stack([d["R"] for d in tensor_data]).astype("float64")        # (S, T)
S_all     = np.stack([d["S"] for d in tensor_data]).astype("float64")        # (S, T)
Tpay_all  = np.stack([d["T"] for d in tensor_data]).astype("float64")        # (S, T)
P_all     = np.stack([d["P"] for d in tensor_data]).astype("float64")        # (S, T)

succ_prev_all = np.stack([d["succ_prev"] for d in tensor_data]).astype("float32")
n_prev_all    = np.stack([d["n_prev"] for d in tensor_data]).astype("float32")

block_id_all     = np.stack([d["block_id"] for d in tensor_data]).astype("int32")      # (S, T)
is_block_start_all = np.stack([d["is_block_start"] for d in tensor_data]).astype("int8")  # (S, T)

assert succ_prev_all.shape == opp_all.shape
assert n_prev_all.shape == opp_all.shape
assert np.all(n_prev_all[is_block_start_all == 1] == 0)
assert np.all(succ_prev_all[is_block_start_all == 1] == 0)

with pm.Model() as dynamic_belief_model:

    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    act_t   = pt.as_tensor_variable(act_all)       # (S, T)
    agent_t = pt.as_tensor_variable(agent_all)     # (S, T)

    R_t    = pt.as_tensor_variable(R_all)
    S_t    = pt.as_tensor_variable(S_all)
    Tpay_t = pt.as_tensor_variable(Tpay_all)
    P_t    = pt.as_tensor_variable(P_all)

    succ_prev_t = pt.as_tensor_variable(succ_prev_all)
    n_prev_t    = pt.as_tensor_variable(n_prev_all)

    n_subj, T_len = act_all.shape
    n_agents = 3

    # -------------------------------------------------
    # Choice model (NON-CENTERED)
    # -------------------------------------------------
    mu_alpha    = pm.Normal("mu_alpha", 0.0, 1.5)
    sigma_alpha = pm.HalfNormal("sigma_alpha", 1.0)
    z_alpha     = pm.Normal("z_alpha", 0.0, 1.0, shape=n_subj)
    alpha_s     = pm.Deterministic("alpha_s", mu_alpha + sigma_alpha * z_alpha)

    mu_logbeta    = pm.Normal("mu_logbeta", 0.0, 1.0)
    sigma_logbeta = pm.HalfNormal("sigma_logbeta", 1.0)
    z_logbeta     = pm.Normal("z_logbeta", 0.0, 1.0, shape=n_subj)
    log_beta_s    = pm.Deterministic("log_beta_s", mu_logbeta + sigma_logbeta * z_logbeta)
    beta_s        = pm.Deterministic("beta_s", pt.exp(log_beta_s))

    # Agent bias (corner constrained)
    mu_agent_bias    = pm.Normal("mu_agent_bias", 0.0, 1.0, shape=n_agents - 1)
    sigma_agent_bias = pm.HalfNormal("sigma_agent_bias", 0.5)
    z_agent_bias     = pm.Normal("z_agent_bias", 0.0, 1.0, shape=(n_subj, n_agents - 1))

    agent_bias_s = pm.Deterministic(
        "agent_bias_s",
        pt.concatenate(
            [pt.zeros((n_subj, 1)),
             mu_agent_bias + sigma_agent_bias * z_agent_bias],
            axis=1
        )
    )

    # -------------------------------------------------
    # Collapsed belief learning (KEY MECHANISM)
    # -------------------------------------------------
    # Boundary repulsion / conservatism parameter
    mu_logphi    = pm.Normal("mu_logphi", 1.0, 1.0)
    sigma_logphi = pm.HalfNormal("sigma_logphi", 1.0)
    z_logphi     = pm.Normal("z_logphi", 0.0, 1.0, shape=n_subj)

    log_phi_s = pm.Deterministic("log_phi_s", mu_logphi + sigma_logphi * z_logphi)
    phi_s     = pm.Deterministic("phi_s", pt.exp(log_phi_s))  # > 0

    # Symmetric Beta prior: a=b=phi/2
    a_s = phi_s[:, None] / 2.0

    # Posterior mean belief before each trial
    belief = pm.Deterministic(
        "belief",
        (a_s + succ_prev_t) / (phi_s[:, None] + n_prev_t)
    )

    # -------------------------------------------------
    # Expected value under collapsed belief
    # -------------------------------------------------
    C  = belief * R_t + (1.0 - belief) * S_t
    D  = belief * Tpay_t + (1.0 - belief) * P_t
    EV = C - D

    logits = (
        alpha_s[:, None]
        + beta_s[:, None] * EV
        + agent_bias_s[pt.arange(n_subj)[:, None], agent_t]
    )

    pm.Bernoulli("participant_actions", logit_p=logits, observed=act_t)

with pm.Model() as static_belief_model:

    # -----------------------------
    # Data
    # -----------------------------
    act_t   = pt.as_tensor_variable(act_all)     # (S, T)
    agent_t = pt.as_tensor_variable(agent_all)   # (S, T)

    R_t    = pt.as_tensor_variable(R_all)
    S_t    = pt.as_tensor_variable(S_all)
    Tpay_t = pt.as_tensor_variable(Tpay_all)
    P_t    = pt.as_tensor_variable(P_all)

    # -----------------------------
    # Choice model (non-centered)
    # -----------------------------
    mu_alpha    = pm.Normal("mu_alpha", 0.0, 1.5)
    sigma_alpha = pm.HalfNormal("sigma_alpha", 1.0)
    z_alpha     = pm.Normal("z_alpha", 0.0, 1.0, shape=n_subj)
    alpha_s     = pm.Deterministic(
        "alpha_s", mu_alpha + sigma_alpha * z_alpha
    )

    mu_logbeta    = pm.Normal("mu_logbeta", 0.0, 1.0)
    sigma_logbeta = pm.HalfNormal("sigma_logbeta", 1.0)
    z_logbeta     = pm.Normal("z_logbeta", 0.0, 1.0, shape=n_subj)
    log_beta_s    = pm.Deterministic(
        "log_beta_s", mu_logbeta + sigma_logbeta * z_logbeta
    )
    beta_s = pm.Deterministic("beta_s", pt.exp(log_beta_s))

    # -----------------------------
    # Agent bias (corner constrained)
    # -----------------------------
    mu_agent_bias    = pm.Normal("mu_agent_bias", 0.0, 1.0, shape=n_agents - 1)
    sigma_agent_bias = pm.HalfNormal("sigma_agent_bias", 0.5)
    z_agent_bias     = pm.Normal(
        "z_agent_bias", 0.0, 1.0, shape=(n_subj, n_agents - 1)
    )

    agent_bias_s = pm.Deterministic(
        "agent_bias_s",
        pt.concatenate(
            [
                pt.zeros((n_subj, 1)),
                mu_agent_bias + sigma_agent_bias * z_agent_bias
            ],
            axis=1
        )
    )

    # -----------------------------
    # STATIC subjective belief
    # -----------------------------
    # Subject-specific belief about opponent cooperation
    mu_logit_belief    = pm.Normal("mu_logit_belief", 0.0, 1.0)
    sigma_logit_belief = pm.HalfNormal("sigma_logit_belief", 1.0)
    z_belief           = pm.Normal("z_belief", 0.0, 1.0, shape=n_subj)

    logit_belief_s = pm.Deterministic(
        "logit_belief_s",
        mu_logit_belief + sigma_logit_belief * z_belief
    )

    belief_s = pm.Deterministic(
        "belief_s",
        pm.math.sigmoid(logit_belief_s)
    )  # in (0,1)

    # Broadcast belief across trials
    belief = belief_s[:, None]

    # -----------------------------
    # Belief-weighted EV
    # -----------------------------
    C  = belief * R_t + (1.0 - belief) * S_t
    D  = belief * Tpay_t + (1.0 - belief) * P_t
    EV = pm.Deterministic("EV", C - D)

    # -----------------------------
    # Likelihood
    # -----------------------------
    logits = (
        alpha_s[:, None]
        + beta_s[:, None] * EV
        + agent_bias_s[pt.arange(n_subj)[:, None], agent_t]
    )

    pm.Bernoulli(
        "participant_actions",
        logit_p=logits,
        observed=act_t
    )

with pm.Model() as belief_model_rw:

    # -------------------------------------------------
    # Data tensors
    # -------------------------------------------------
    act_t   = pt.as_tensor_variable(act_all)        # (S, T)
    agent_t = pt.as_tensor_variable(agent_all)      # (S, T)

    R_t    = pt.as_tensor_variable(R_all)
    S_t    = pt.as_tensor_variable(S_all)
    Tpay_t = pt.as_tensor_variable(Tpay_all)
    P_t    = pt.as_tensor_variable(P_all)

    # -------------------------------------------------
    # Choice model (NON-CENTERED)  [same as your model]
    # -------------------------------------------------
    mu_alpha    = pm.Normal("mu_alpha", 0.0, 1.5)
    sigma_alpha = pm.HalfNormal("sigma_alpha", 1.0)
    z_alpha     = pm.Normal("z_alpha", 0.0, 1.0, shape=n_subj)
    alpha_s     = pm.Deterministic("alpha_s", mu_alpha + sigma_alpha * z_alpha)

    mu_logbeta    = pm.Normal("mu_logbeta", 0.0, 1.0)
    sigma_logbeta = pm.HalfNormal("sigma_logbeta", 1.0)
    z_logbeta     = pm.Normal("z_logbeta", 0.0, 1.0, shape=n_subj)
    log_beta_s    = pm.Deterministic("log_beta_s", mu_logbeta + sigma_logbeta * z_logbeta)
    beta_s        = pm.Deterministic("beta_s", pt.exp(log_beta_s))

    # Agent bias (corner constrained)  [same as your model]
    mu_agent_bias    = pm.Normal("mu_agent_bias", 0.0, 1.0, shape=n_agents - 1)
    sigma_agent_bias = pm.HalfNormal("sigma_agent_bias", 0.5)
    z_agent_bias     = pm.Normal("z_agent_bias", 0.0, 1.0, shape=(n_subj, n_agents - 1))

    agent_bias_s = pm.Deterministic(
        "agent_bias_s",
        pt.concatenate(
            [pt.zeros((n_subj, 1)),
             mu_agent_bias + sigma_agent_bias * z_agent_bias],
            axis=1
        )
    )

    # -------------------------------------------------
    # FLEXIBLE BELIEF DYNAMICS (Model A): logistic random walk
    # -------------------------------------------------
    # latent state x_{s,t} on logit scale; belief b_{s,t} = sigmoid(x_{s,t})

    # Initial logit-belief distribution (hierarchical)
    mu_x0    = pm.Normal("mu_x0", 0.0, 1.0)
    sigma_x0 = pm.HalfNormal("sigma_x0", 1.0)
    x0       = pm.Normal("x0", mu_x0, sigma_x0, shape=n_subj)   # (S,)

    # Subject-specific volatility (hierarchical, strong regularization for stability)
    # Smaller prior scale -> smoother beliefs -> more stable inference
    mu_logsig    = pm.Normal("mu_logsig", -1.0, 1.0)           # exp(-1) ~ 0.37 typical step sd
    sigma_logsig = pm.HalfNormal("sigma_logsig", 0.5)
    z_sig        = pm.Normal("z_sig", 0.0, 1.0, shape=n_subj)
    sigma_x      = pm.Deterministic("sigma_x", pt.exp(mu_logsig + sigma_logsig * z_sig))  # (S,)

    # Non-centered innovations
    eps = pm.Normal("eps", 0.0, 1.0, shape=(n_subj, T_len - 1))

    # Random walk on logit scale
    x = pt.concatenate(
        [
            x0[:, None],
            x0[:, None] + pt.cumsum(eps * sigma_x[:, None], axis=1)
        ],
        axis=1
    )  # (S, T)

    belief = pm.Deterministic("belief", pm.math.sigmoid(x))     # (S, T) in (0,1)

    # -------------------------------------------------
    # Expected value under belief (same EV structure)
    # -------------------------------------------------
    C  = belief * R_t + (1.0 - belief) * S_t
    D  = belief * Tpay_t + (1.0 - belief) * P_t
    EV = pm.Deterministic("EV", C - D)

    # -------------------------------------------------
    # Likelihood (same as your model)
    # -------------------------------------------------
    logits = (
        alpha_s[:, None]
        + beta_s[:, None] * EV
        + agent_bias_s[pt.arange(n_subj)[:, None], agent_t]
    )

    pm.Bernoulli("participant_actions", logit_p=logits, observed=act_t)

# %% Sampling Belief
"""=== Fit the belief update model ==="""
# ======================================================
RUN_BELIEF_FITTING = True

if __name__ == "__main__" or RUN_BELIEF_FITTING:
    print("\n=== Starting Belief Update Model Fitting (no gamma) ===")
    
    print("\n=== NUTS sampling ===")
    with static_belief_model:
        print("Free RVs:", [v.name for v in static_belief_model.free_RVs])
        print("Observed RVs:", [v.name for v in static_belief_model.observed_RVs])
        print("Deterministics:", [v.name for v in static_belief_model.deterministics])

    with static_belief_model:
        trace = pm.sample(
            draws=500,
            tune=500,
            chains=4,
            cores=4,
            target_accept=0.9,
            compute_convergence_checks=True,
        )
    print("\n✓ Belief Update Model fit completed!")
        
    # Save results
    import pickle
    outfile = os.path.join(path, "belief_model.pkl")
    with open(outfile, "wb") as f:
        pickle.dump({
            'trace': trace,
            'subj_data': subj_data
        }, f)
    print(f"Results saved to: {outfile}")

# %% Load saved sampling results
"""=== Load sampling results exported via pickle ==="""
# ======================================================
# Set to True when you want to load previously saved fit instead of re-running
LOAD_SAVED_RESULTS = True

if LOAD_SAVED_RESULTS:
    import pickle
    infile = os.path.join(path, "belief_model.pkl")
    if os.path.exists(infile):
        try:
            with open(infile, "rb") as f:
                saved = pickle.load(f)
            # Prefer keys 'trace' and 'subj_data' used above
            if "trace" in saved:
                trace = saved["trace"]
            else:
                # try common alternatives
                trace = saved.get("idata") or saved.get("inference_data") or saved.get("posterior")
            if "subj_data" in saved:
                subj_data = saved["subj_data"]

            # Short sanity info
            try:
                n_chains = trace.posterior.sizes.get("chain", "unknown")
                n_draws = trace.posterior.sizes.get("draw", "unknown")
                print(f"Loaded trace from {infile}: chains={n_chains}, draws={n_draws}")
            except Exception:
                print(f"Loaded trace object from {infile} (shape info unavailable).")

            if subj_data is not None:
                print(f"Loaded subj_data with {len(subj_data)} subjects (if present).")
        except Exception as e:
            print(f"Failed to load pickle file '{infile}': {e}")
    else:
        print(f"No saved results found at: {infile} (set LOAD_SAVED_RESULTS=False to skip)")

# %% Model Diagnostics + Energy plots
"""=== Diagnostics + PPC + energy plots for the current hierarchical belief_model ==="""
# ======================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
import xarray as xr
import numpy as np

az.rcParams["plot.max_subplots"] = 60
plt.rcParams["figure.dpi"] = 100

# Ensure we have an InferenceData object
if hasattr(trace, "posterior"):
    idata = trace
else:
    try:
        idata = pm.to_inference_data(trace)
    except Exception:
        # fallback: try arviz conversion if trace looks like a dict
        idata = az.from_dict(trace) if isinstance(trace, dict) else trace

# Helper: stack xarray DataArray (chain, draw, ...) -> numpy (samples, ...)
def stack_to_numpy(da):
    if isinstance(da, xr.DataArray):
        if "chain" in da.dims and "draw" in da.dims:
            stacked = da.stack(sample=("chain", "draw"))
            non_samp = [d for d in stacked.dims if d != "sample"]
            arr = stacked.transpose("sample", *non_samp).values
            return arr
        if "sample" in da.dims:
            non_samp = [d for d in da.dims if d != "sample"]
            arr = da.transpose("sample", *non_samp).values
            return arr
        # unexpected dims
        return da.values
    # numpy: assume already samples-first or (chains, draws, ...); try to collapse first two if present
    if isinstance(da, np.ndarray):
        if da.ndim >= 4:
            # (chains, draws, S, T) -> combine first two
            s = da.shape
            return da.reshape(s[0] * s[1], *s[2:])
        return da
    return np.asarray(da)

# -----------------------------
# 0) Basic sampler diagnostics
# -----------------------------
print("\n=== BASIC SAMPLER DIAGNOSTICS ===")
# divergences
try:
    divs = idata.sample_stats["diverging"]
    n_div = int(np.sum(stack_to_numpy(divs)))
except Exception:
    n_div = "unavailable"
print("Divergences:", n_div)

# BFMI
try:
    bfmi = az.bfmi(idata)
    print("BFMI per chain:", np.round(np.atleast_1d(bfmi), 3))
except Exception as e:
    print("BFMI: unavailable (", e, ")")

# ESS / R-hat summary for selected globals
candidate_globals = [
    "mu_alpha", "sigma_alpha",
    "mu_logbeta", "sigma_logbeta",
    "mu_agent_bias", "sigma_agent_bias",
    "mu_logphi", "sigma_logphi",
]
present = [v for v in candidate_globals if v in idata.posterior.data_vars]
print("\n=== PARAMETER SUMMARY (selected globals) ===")
if present:
    print(az.summary(idata, var_names=present, round_to=3))
    az.plot_trace(idata, var_names=present)
    plt.tight_layout()
    plt.show()
else:
    print("No selected globals found in posterior to summarize.")

# -----------------------------
# 1) Posterior predictive sampling (participant_actions only)
# -----------------------------
print("\n=== POSTERIOR PREDICTIVE SAMPLING ===")
with belief_model:
    # Only request participant_actions because model does not define agent_actions
    ppc = pm.sample_posterior_predictive(
        idata,
        var_names=["participant_actions"],
        random_seed=123,
        progressbar=True,
    )

# Extract participant predictive array as (samples, S, T)
# pm.sample_posterior_predictive can return different types depending on PyMC/arviz versions:
#  - arviz.InferenceData (preferred): contains .posterior_predictive group
#  - xarray.Dataset / xarray.DataArray
#  - dict of numpy arrays
if hasattr(ppc, "posterior_predictive"):
    # InferenceData (arviz) or object exposing posterior_predictive
    try:
        y_part_da = ppc.posterior_predictive["participant_actions"]
    except Exception:
        # fallback: maybe direct access available
        if "participant_actions" in ppc:
            y_part_da = ppc["participant_actions"]
        else:
            raise RuntimeError("participant_actions not found in posterior_predictive of InferenceData")
    y_part = stack_to_numpy(y_part_da)
elif isinstance(ppc, xr.Dataset) or isinstance(ppc, xr.DataArray):
    # xarray Dataset/DataArray returned directly
    if "participant_actions" in ppc:
        y_part_da = ppc["participant_actions"]
    else:
        try:
            y_part_da = ppc.posterior_predictive["participant_actions"]
        except Exception:
            raise RuntimeError("participant_actions not found in posterior_predictive result")
    y_part = stack_to_numpy(y_part_da)
elif isinstance(ppc, dict):
    # Older behavior: dict of numpy arrays
    if "participant_actions" not in ppc:
        raise RuntimeError("participant_actions not found in posterior predictive dict result")
    y_part = stack_to_numpy(ppc["participant_actions"])
else:
    raise RuntimeError("Unsupported posterior_predictive return type from pm.sample_posterior_predictive")

print("Posterior predictive samples shape (samples, S, T):", y_part.shape)

# Observed actions & metadata (from precomputed arrays in workspace)
obs_part = np.asarray(act_all, dtype=int)      # (S, T)
agent_mat = np.asarray(agent_all, dtype=int)   # (S, T)
is_start_mat = np.asarray(is_block_start_all, dtype=int)  # (S, T)
R_mat = np.asarray(R_all, dtype=float)
S_mat = np.asarray(S_all, dtype=float)
T_mat = np.asarray(Tpay_all, dtype=float)
P_mat = np.asarray(P_all, dtype=float)
S_subj, T_len = obs_part.shape
samples = y_part.shape[0]

# -----------------------------
# 2) Compute posterior belief and EV samples
# Prefer to use deterministic 'belief' if present, otherwise reconstruct from phi_s
# -----------------------------
belief_samples = None  # shape (samples, S, T)
if "belief" in idata.posterior.data_vars:
    belief_da = idata.posterior["belief"]
    # belief_da dims probably (chain, draw, subj, time) -> stack to (samples, subj, time)
    belief_samples = stack_to_numpy(belief_da)
    # Ensure shape (samples, S, T)
    if belief_samples.ndim == 2:
        # maybe collapsed to (samples, subj*time) -> try reshape
        belief_samples = belief_samples.reshape(belief_samples.shape[0], S_subj, T_len)
else:
    # reconstruct using phi_s samples: phi_s shape (chain, draw, subj)
    if "phi_s" in idata.posterior.data_vars:
        phi_da = idata.posterior["phi_s"]
        phi_samps = stack_to_numpy(phi_da)  # (samples, S)
        # a = phi/2, succ_prev_all shape (S, T), n_prev_all shape (S, T)
        succ = succ_prev_all  # (S, T)
        nprev = n_prev_all    # (S, T)
        # broadcast phi to (samples, S, T)
        phi_b = phi_samps[:, :, None]  # (samples, S, 1)
        a_b = phi_b / 2.0
        denom = phi_b + nprev[None, :, :]
        belief_samples = (a_b + succ[None, :, :]) / denom
    else:
        print("Warning: cannot find 'belief' or 'phi_s' in posterior; belief plots will be skipped.")

# Compute EV samples if belief available
# EV_samples: (samples, S, T) or None if belief unavailable
EV_samples = None
if belief_samples is not None:
    # reward matrices already available as R_mat, S_mat, T_mat, P_mat with shape (S, T)
    # broadcast them to (samples, S, T) and compute EV = (C - D)
    R_b = R_mat[None, :, :]
    S_b = S_mat[None, :, :]
    T_b = T_mat[None, :, :]
    P_b = P_mat[None, :, :]
    # belief_samples expected shape: (samples, S, T)
    EV_samples = (belief_samples * R_b + (1.0 - belief_samples) * S_b) - (belief_samples * T_b + (1.0 - belief_samples) * P_b)
else:
    EV_samples = None

def plot_subject_ppc_and_energy(subj_idx, show_belief=True, show_ev=True):
    fig, axs = plt.subplots(2, 1, figsize=(12, 5 + (1 if show_belief or show_ev else 0)), gridspec_kw={"height_ratios":[2,1]})
    # top: PPC for participant actions
    # Better: compute per-sample probabilities if y_part are binary sims -> mean across samples gives expected prob per trial
    p_mean = np.mean(y_part, axis=0)[subj_idx]
    p_low = np.quantile(y_part, 0.05, axis=0)[subj_idx]
    p_high = np.quantile(y_part, 0.95, axis=0)[subj_idx]
# 3) PPC time series + energy plots for a few subjects
# -----------------------------
def mean_ci(arr, q_low=0.05, q_high=0.95):
    m = np.mean(arr, axis=0)
    low = np.quantile(arr, q_low, axis=0)
    high = np.quantile(arr, q_high, axis=0)
    return m, low, high

def plot_subject_ppc_and_energy(subj_idx, show_belief=True, show_ev=True):
    fig, axs = plt.subplots(2, 1, figsize=(12, 5 + (1 if show_belief or show_ev else 0)), gridspec_kw={"height_ratios":[2,1]})
    # top: PPC for participant actions
    samp_probs = y_part.mean(axis=0)[subj_idx] if y_part.ndim == 3 else y_part[:, subj_idx]
    # Better: compute per-sample probabilities if y_part are binary sims -> mean across samples gives expected prob per trial
    p_mean = np.mean(y_part, axis=0)[subj_idx]
    p_low = np.quantile(y_part, 0.05, axis=0)[subj_idx]
    p_high = np.quantile(y_part, 0.95, axis=0)[subj_idx]

    t = np.arange(T_len)
    ax = axs[0]
    ax.plot(t, p_mean, lw=2, label="PPC mean Pr(foraging=1)")
    ax.fill_between(t, p_low, p_high, alpha=0.25, label="90% CI")
    jitter = np.random.uniform(-0.02, 0.02, size=T_len)
    ax.scatter(t, obs_part[subj_idx] + jitter, s=18, color="k", alpha=0.6, label="Observed")
    # annotate agent types per block
    starts = np.where(is_start_mat[subj_idx] == 1)[0]
    if len(starts) == 0 or starts[0] != 0:
        starts = np.r_[0, starts]
    ends = np.r_[starts[1:], T_len]
    for b_start, b_end in zip(starts, ends):
        ax.axvspan(b_start - 0.5, b_end - 0.5, alpha=0.06, color="C0")
        mid = (b_start + b_end) / 2
        a = int(agent_mat[subj_idx, b_start])
        label = {0: "allC", 1: "rand", 2: "allD"}.get(a, str(a))
        ax.text(mid, 1.03, label, ha="center", va="bottom", fontsize=9)
        ax.axvline(b_start, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Pr(foraging=1)")
    ax.set_title(f"Subject {subj_idx} — PPC participant actions")
    ax.legend(loc="upper right")

    # bottom: belief / EV
    ax2 = axs[1]
    has_any = False
    if belief_samples is not None and show_belief:
        b_m, b_l, b_h = mean_ci(belief_samples[:, subj_idx, :])
        ax2.plot(t, b_m, lw=1.5, color="tab:orange", label="Belief mean")
        ax2.fill_between(t, b_l, b_h, color="tab:orange", alpha=0.2, label="Belief 90% CI")
        has_any = True
    if EV_samples is not None and show_ev:
        ev_m, ev_l, ev_h = mean_ci(EV_samples[:, subj_idx, :])
        ax2.plot(t, ev_m, lw=1.5, color="tab:green", label="EV mean (C-D)")
        ax2.fill_between(t, ev_l, ev_h, color="tab:green", alpha=0.15, label="EV 90% CI")
        has_any = True
    if not has_any:
        ax2.text(0.5, 0.5, "Belief / EV not available", ha="center")
    else:
        ax2.set_xlabel("Trial")
        ax2.set_ylabel("Belief / EV")
        ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

print("\n=== PPC + Energy time series for a few subjects ===")
n_plot = S_subj#min(4, S_subj)
for s in range(n_plot):
    plot_subject_ppc_and_energy(s)

# -----------------------------
# 4) Overall PPC summaries
# -----------------------------
print("\n=== OVERALL PPC: mean Pr(action=1) ===")
def overall_ppc_mean(ppc_array, obs):
    # ppc_array: (samples, S, T)
    if ppc_array.ndim == 3:
        samples_flat = ppc_array.reshape(ppc_array.shape[0], -1)
    else:
        raise ValueError("Unexpected PPC shape")
    sample_means = samples_flat.mean(axis=1)
    obs_mean = float(obs.mean())
    return obs_mean, sample_means

obs_mean_p, ppc_means_p = overall_ppc_mean(y_part, obs_part)
print(f"Participant: Observed mean Pr[action=1]: {obs_mean_p:.3f}")
print(f"Participant: PPC mean (avg over sims): {ppc_means_p.mean():.3f}")
print(f"Participant: PPC 90% interval: [{np.quantile(ppc_means_p, 0.05):.3f}, {np.quantile(ppc_means_p, 0.95):.3f}]")

plt.figure(figsize=(7, 4))
plt.hist(ppc_means_p, bins=30, density=True, alpha=0.5, label="PPC mean Pr(action=1)")
plt.axvline(obs_mean_p, color="k", linestyle="--", linewidth=2, label="Observed mean")
plt.xlabel("Mean Pr(action=1)")
plt.ylabel("Density")
plt.title("Participant actions: PPC mean vs observed")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# 5) Belief / EV marginal diagnostics (global)
# -----------------------------
if belief_samples is not None:
    print("\n=== GLOBAL Belief summaries (across all subj/time) ===")
    # flatten samples across subj/time
    flat_b = belief_samples.reshape(belief_samples.shape[0], -1)
    b_mean_per_sample = flat_b.mean(axis=1)
    print(f"Posterior mean belief (avg over subj/time): {b_mean_per_sample.mean():.3f}")
    plt.figure(figsize=(7, 4))
    plt.hist(b_mean_per_sample, bins=40, density=True, alpha=0.5)
    plt.xlabel("Mean belief (per posterior sample, averaged subj/time)")
    plt.title("Posterior distribution of mean belief")
    plt.tight_layout()
    plt.show()

if EV_samples is not None:
    print("\n=== GLOBAL EV summaries (across all subj/time) ===")
    flat_ev = EV_samples.reshape(EV_samples.shape[0], -1)
    ev_mean_per_sample = flat_ev.mean(axis=1)
    print(f"Posterior mean EV (avg over subj/time): {ev_mean_per_sample.mean():.3f}")
    plt.figure(figsize=(7, 4))
    plt.hist(ev_mean_per_sample, bins=40, density=True, alpha=0.5)
    plt.xlabel("Mean EV (per posterior sample, averaged subj/time)")
    plt.title("Posterior distribution of mean EV")
    plt.tight_layout()
    plt.show()

print("\n=== Diagnostics complete ===")

# === PPC: average across participants (time series) ===
import matplotlib.pyplot as plt

# Ensure y_part is (samples, S, T)
if y_part.ndim == 2:
    # try to reshape if second dim was flattened (samples, S*T)
    try:
        y_part = y_part.reshape(y_part.shape[0], S_subj, T_len)
    except Exception:
        raise RuntimeError("Unexpected shape for y_part; cannot reshape to (samples, S, T)")

# Average across subjects for each posterior predictive sample -> (samples, T)
ppc_avg_per_sample = y_part.mean(axis=1)

# Compute summary across samples for each time point
ppc_mean_time = ppc_avg_per_sample.mean(axis=0)
ppc_low_time = np.quantile(ppc_avg_per_sample, 0.05, axis=0)
ppc_high_time = np.quantile(ppc_avg_per_sample, 0.95, axis=0)

# Observed average across subjects per time
obs_mean_time = obs_part.mean(axis=0)

# Plot PPC average time series
t = np.arange(T_len)
plt.figure(figsize=(12, 4))
plt.plot(t, ppc_mean_time, color="C1", lw=2, label="PPC mean Pr(foraging=1) (avg across subjects)")
plt.fill_between(t, ppc_low_time, ppc_high_time, color="C1", alpha=0.25, label="PPC 90% CI (avg across subjects)")
plt.plot(t, obs_mean_time, color="k", lw=1.5, linestyle="--", label="Observed mean (avg across subjects)")
plt.xlabel("Trial")
plt.ylabel("Pr(foraging=1) (averaged across participants)")
plt.ylim(-0.05, 1.05)
plt.title("Posterior Predictive Check: Average across participants (time series)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.show()


# === Belief: average across participants (time series) ===
if belief_samples is None:
    print("Belief samples not available; skipping belief-average plot.")
else:
    # Ensure belief_samples is (samples, S, T)
    if belief_samples.ndim == 2:
        try:
            belief_samples = belief_samples.reshape(belief_samples.shape[0], S_subj, T_len)
        except Exception:
            raise RuntimeError("Unexpected shape for belief_samples; cannot reshape to (samples, S, T)")
    elif belief_samples.ndim == 4:
        # (chains, draws, S, T) -> collapse first two
        s = belief_samples.shape
        belief_samples = belief_samples.reshape(s[0] * s[1], *s[2:])

    # Average across subjects for each posterior sample -> (samples, T)
    belief_avg_per_sample = belief_samples.mean(axis=1)

    # Summary across posterior samples (per time)
    belief_mean_time = belief_avg_per_sample.mean(axis=0)
    belief_low_time = np.quantile(belief_avg_per_sample, 0.05, axis=0)
    belief_high_time = np.quantile(belief_avg_per_sample, 0.95, axis=0)

    # time axis
    t = np.arange(T_len)

    # Determine majority agent identity per timepoint across subjects
    # agent_mat: (S, T) available from workspace
    agent_majority = np.array([np.bincount(agent_mat[:, ti]).argmax() for ti in range(T_len)])

    # Map agent ids to labels and colors
    agent_labels = {0: "allC", 1: "rand", 2: "allD"}
    agent_colors = {0: "C0", 1: "C1", 2: "C2"}
    alpha_bg = 0.06

    # Plot belief average time series with background spans indicating agent identity
    plt.figure(figsize=(12, 4))
    ax = plt.gca()

    # draw contiguous spans of the same majority agent
    # find run starts
    run_starts = np.where(np.r_[True, agent_majority[1:] != agent_majority[:-1]])[0]
    # determine run ends
    run_ends = np.r_[run_starts[1:], T_len]
    for start, end in zip(run_starts, run_ends):
        agent_id = int(agent_majority[start])
        col = agent_colors.get(agent_id, "gray")
        ax.axvspan(start - 0.5, end - 0.5, color=col, alpha=alpha_bg)
        mid = (start + end) / 2.0
        ax.text(mid, 1.03, agent_labels.get(agent_id, str(agent_id)), ha="center", va="bottom", fontsize=9)

    # plot belief mean and CI
    ax.plot(t, belief_mean_time, color="tab:orange", lw=2, label="Posterior mean belief (avg across subjects)")
    ax.fill_between(t, belief_low_time, belief_high_time, color="tab:orange", alpha=0.25, label="Belief 90% CI (avg across subjects)")

    # build legend entries for agent idents (one per unique present agent)
    import matplotlib.patches as mpatches
    unique_agents = np.unique(agent_majority)
    patches = [mpatches.Patch(color=agent_colors[int(a)], alpha=alpha_bg, label=agent_labels.get(int(a), str(a))) for a in unique_agents]
    # add the belief line patch as well
    patches.insert(0, mpatches.Patch(color="tab:orange", alpha=0.6, label="Belief mean (avg)"))

    ax.set_xlabel("Trial")
    ax.set_ylabel("Belief (averaged across participants)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Posterior Belief: Average across participants (time series)")
    ax.legend(handles=patches, loc="upper right")
    plt.tight_layout()
    plt.show()

# Energy distribution plot for all chains

# Robust extraction of energy sampler stat from InferenceData
energy_exists = hasattr(idata, "sample_stats") and "energy" in idata.sample_stats
if not energy_exists:
    print("Energy samples not found in idata.sample_stats['energy'].")
else:
    energy_da = idata.sample_stats["energy"]
    energy_vals = energy_da.values  # expected (chain, draw) but robust to other shapes

    # Normalize to shape (n_chains, n_draws)
    if energy_vals.ndim == 1:
        energy_vals = energy_vals[None, :]
    elif energy_vals.ndim > 2:
        # collapse trailing dims by averaging (rare)
        s = energy_vals.shape
        energy_vals = energy_vals.reshape(s[0], s[1], -1).mean(axis=-1)

    n_chains = energy_vals.shape[0]
    pooled = energy_vals.reshape(-1)

    # Plot per-chain histograms (density) + pooled overlay
    plt.figure(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, n_chains)))[:n_chains]
    nbins = 60
    x_min, x_max = pooled.min(), pooled.max()
    for c in range(n_chains):
        arr = energy_vals[c].ravel()
        hist, edges = np.histogram(arr, bins=nbins, range=(x_min, x_max), density=True)
        centers = (edges[:-1] + edges[1:]) / 2.0
        plt.plot(centers, hist, color=colors[c], lw=1.5, label=f"chain {c}")
        plt.fill_between(centers, 0, hist, color=colors[c], alpha=0.12)
        plt.axvline(arr.mean(), color=colors[c], linestyle="--", lw=1)

    # pooled distribution
    hist_p, edges_p = np.histogram(pooled, bins=nbins, range=(x_min, x_max), density=True)
    centers_p = (edges_p[:-1] + edges_p[1:]) / 2.0
    plt.plot(centers_p, hist_p, color="k", lw=2, label="pooled")

    # BFMI annotation if available
    try:
        bfmi_vals = az.bfmi(idata)
        bfmi_vals = np.atleast_1d(bfmi_vals)
        bfmi_str = ", ".join([f"{v:.3f}" for v in bfmi_vals])
        plt.xlabel(f"Energy (BFMI per chain: {bfmi_str})")
    except Exception:
        plt.xlabel("Energy")

    plt.ylabel("Density")
    plt.title("NUTS energy distribution — per chain and pooled")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

# %% Test Boundary Repulsion
""" Test boundary repulsion """
# ======================================================
import numpy as np
import pandas as pd
import arviz as az

def posterior_mass_phi(
    idata,
    phi_var="phi_s",
    tau=2.0,
    hdi_prob=0.9,
):
    """
    Compute posterior mass P(phi > tau) globally and per subject.
    Robust to ArviZ HDI return shapes by flattening each subject's samples to 1D.
    """

    if phi_var not in idata.posterior:
        raise KeyError(
            f"Variable '{phi_var}' not found in idata.posterior. "
            f"Available: {list(idata.posterior.data_vars)}"
        )

    # Expected shape: (chain, draw, subject)
    phi_samples = idata.posterior[phi_var].values
    if phi_samples.ndim != 3:
        raise ValueError(
            f"Expected {phi_var} to have shape (chain, draw, subject). "
            f"Got shape {phi_samples.shape}."
        )

    n_subj = phi_samples.shape[2]

    # Global posterior mass
    global_mass = float(np.mean(phi_samples > tau))

    # Subject-level posterior mass
    subject_mass = np.mean(phi_samples > tau, axis=(0, 1))  # (subject,)

    # Per-subject summaries
    phi_mean   = phi_samples.mean(axis=(0, 1))
    phi_median = np.median(phi_samples, axis=(0, 1))

    # HDI per subject (flatten chain/draw => 1D)
    hdi_low = np.empty(n_subj, dtype=float)
    hdi_high = np.empty(n_subj, dtype=float)

    for s in range(n_subj):
        x = phi_samples[:, :, s].reshape(-1)  # 1D vector
        hdi = az.hdi(x, hdi_prob=hdi_prob)
        hdi = np.asarray(hdi).reshape(-1)
        if hdi.size != 2:
            raise ValueError(f"Unexpected HDI shape for subject {s}: {hdi.shape}")
        hdi_low[s], hdi_high[s] = float(hdi[0]), float(hdi[1])

    summary_df = pd.DataFrame({
        "subject_idx": np.arange(n_subj),
        "phi_mean": phi_mean,
        "phi_median": phi_median,
        f"phi_hdi{int(hdi_prob*100)}_low": hdi_low,
        f"phi_hdi{int(hdi_prob*100)}_high": hdi_high,
        f"P(phi>{tau})": subject_mass,
    })

    return {
        "phi_samples": phi_samples,
        "global_mass": global_mass,
        "subject_mass": subject_mass,
        "summary_df": summary_df,
    }


# -------------------------
# Usage
# -------------------------
res = posterior_mass_phi(idata, phi_var="phi_s", tau=2.0, hdi_prob=0.9)

print(f"Global posterior mass P(phi > 2.0) = {res['global_mass']:.3f}")
print(f"Proportion of subjects with P(phi>2.0) > 0.95 = {np.mean(res['subject_mass'] > 0.95):.3f}")

display(res["summary_df"].head(10))

import numpy as np
import arviz as az
import pandas as pd
import pymc as pm
from scipy.special import expit, logit
import math
from scipy.special import logsumexp
import pickle
import matplotlib.pyplot as plt

taus = [1.0, 2.0, 5.0, 10.0]
phi_samps = idata.posterior["phi_s"].values  # (chain, draw, subj)

for tau in taus:
    pmass = np.mean(phi_samps > tau, axis=(0,1))
    print(tau, "median P(phi>tau) =", np.median(pmass),
          "  fraction >0.95 =", np.mean(pmass > 0.95))

import arviz as az, numpy as np, matplotlib.pyplot as plt

phi_samps = idata.posterior["phi_s"].values
logphi = np.log(phi_samps)  # (chain, draw, subj)
n_subj = logphi.shape[2]

means = logphi.mean(axis=(0,1))
hdi = np.array([az.hdi(logphi[:,:,s].reshape(-1), hdi_prob=0.9) for s in range(n_subj)])

order = np.argsort(means)
plt.figure()
plt.errorbar(np.arange(n_subj), means[order],
             yerr=[means[order]-hdi[order,0], hdi[order,1]-means[order]],
             fmt="o")
plt.axhline(np.log(2.0))
plt.title("log(phi) by subject (mean ± 90% HDI)")
plt.xlabel("Subjects (sorted)")
plt.ylabel("log(phi)")
plt.show()

phi = idata.posterior["phi_s"].values.reshape(-1)
logphi = np.log(phi)

plt.figure()
plt.hist(logphi, bins=60, density=True)
plt.axvline(np.log(2.0))
plt.title("Posterior of log(phi) (pooled)")
plt.xlabel("log(phi)")
plt.ylabel("Density")
plt.show()

phi_clip = np.clip(phi, a_min=None, a_max=np.quantile(phi, 0.99))
plt.figure()
plt.hist(phi_clip, bins=60, density=True)
plt.axvline(2.0)
plt.title("Posterior of phi (pooled, clipped at 99th pct)")
plt.xlabel("phi")
plt.ylabel("Density")
plt.show()

import numpy as np, matplotlib.pyplot as plt

belief = idata.posterior["belief"].values  # (chain, draw, subj, trial)
eps = 0.1
extreme = (belief < eps) | (belief > 1-eps)

S, T = agent_all.shape
n_agents = int(np.max(agent_all)) + 1

# block index
block_idx = np.zeros((S, T), dtype=int)
for s in range(S):
    b = -1
    for t in range(T):
        if is_block_start_all[s, t] == 1:
            b += 1
        block_idx[s, t] = b

extreme_mass_by_agent = {a: [] for a in range(n_agents)}

for s in range(S):
    for b in np.unique(block_idx[s]):
        mask = (block_idx[s] == b)
        if not np.any(mask): 
            continue
        agent = int(agent_all[s, mask][0])  # should be constant within block
        m = extreme[:, :, s, mask].mean()   # mean over chains/draws/trials
        extreme_mass_by_agent[agent].append(m)

plt.figure()
data = [extreme_mass_by_agent[a] for a in range(n_agents)]
plt.boxplot(data, labels=[f"agent {a}" for a in range(n_agents)])
plt.title(f"Posterior extreme-belief mass per block (b<{eps} or b>{1-eps})")
plt.ylabel("Posterior extreme mass (lower = stronger repulsion)")
plt.ylim(-0.02, 1.02)
plt.show()

# %% MODEL COMPARISON (ADVI, CLEAN, VALID)
""" Model Comoparison between belief, OP and weather """
# ======================================
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az

# ------------------------------------------------------------
# 1. CLEAN DATA PREPARATION
# ------------------------------------------------------------
df = dat_REV.copy()

required_cols = [
    "subj_id",
    "agent_id",
    "participant_forages",
    "OP_V",
    "weather_type",
    "current_day",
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
# 2. EXCLUDE FIRST TRIAL PER SUBJECT–AGENT (ONLY)
# ------------------------------------------------------------
df = df.sort_values(["subj_id", "agent_id", "current_day"]).reset_index(drop=True)

df["is_block_start"] = (
    df.groupby(["subj_id", "agent_id"])
      .cumcount()
      .eq(0)
      .astype("int8")
)

n_excl = int(df["is_block_start"].sum())
df_cmp = df[df["is_block_start"] == 0].copy().reset_index(drop=True)

print(f"✓ Subjects: {n_subj}, Agents: {n_agents}")
print(f"✓ Excluded {n_excl} subject–agent initialization trials")
print(f"✓ Remaining observations: {len(df_cmp)}")

# ------------------------------------------------------------
# 3. EXTRACT ARRAYS
# ------------------------------------------------------------
y = df_cmp["participant_forages"].astype("int8").values
subj_idx = df_cmp["subj_idx"].values
agent_idx = df_cmp["agent_idx"].values

# Optimal policy predictor
x_op = df_cmp["OP_V"].astype("float32").values
x_op = (x_op - x_op.mean()) / x_op.std()

# Weather dummies
W = pd.get_dummies(
    df_cmp["weather_type"].astype("category"),
    drop_first=True
).values.astype("float32")

# ------------------------------------------------------------
# 4. MODEL DEFINITIONS (ADVI)
# ------------------------------------------------------------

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

        approx = pm.fit(
            n=20000,
            method="advi",
            progressbar=True
        )

        trace = approx.sample(1000)

        # try to produce posterior predictive, attach it and compute log_likelihood
        try:
            ppc = pm.sample_posterior_predictive(trace, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(trace, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert OP_model trace to InferenceData")

        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata

# ---- Model 2: Weather heuristic ----
def fit_weather_model():
    with pm.Model(name="Weather_model") as model:

        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)
        beta = pm.Normal("beta", 0.0, 1.0, shape=W.shape[1])

        logits = a_s[subj_idx] + pt.dot(W, beta)
        pm.Bernoulli("y", logit_p=logits, observed=y)

        approx = pm.fit(
            n=20000,
            method="advi",
            progressbar=True
        )

        trace = approx.sample(1000)

        try:
            ppc = pm.sample_posterior_predictive(trace, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(trace, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert Weather_model trace to InferenceData")

        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata

# ---- Model 3: BELIEF as latent random effect (KEY MODEL) ----
def fit_belief_re_model():
    with pm.Model(name="Belief_RE_model") as model:

        # Subject baseline
        a_s = pm.Normal("a_s", 0.0, 1.0, shape=n_subj)

        # Latent belief per subject–agent
        mu_b = pm.Normal("mu_b", 0.0, 1.0)
        sigma_b = pm.HalfNormal("sigma_b", 1.0)
        z_b = pm.Normal("z_b", 0.0, 1.0, shape=(n_subj, n_agents))

        belief_sa = mu_b + sigma_b * z_b

        logits = a_s[subj_idx] + belief_sa[subj_idx, agent_idx]
        pm.Bernoulli("y", logit_p=logits, observed=y)

        approx = pm.fit(
            n=30000,
            method="advi",
            progressbar=True
        )

        trace = approx.sample(1000)

        try:
            ppc = pm.sample_posterior_predictive(trace, model=model, var_names=["y"], random_seed=123, progressbar=False)
        except Exception:
            ppc = None

        idata = _to_inference_data(trace, model=model, posterior_predictive=ppc)
        if idata is None:
            raise RuntimeError("Failed to convert Belief_RE_model trace to InferenceData")

        # ensure log_likelihood present
        idata = _ensure_log_likelihood(idata, model=model, var_name="y")

        return idata


# ------------------------------------------------------------
# 5. FIT MODELS
# ------------------------------------------------------------
print("\nFitting Optimal Policy model...")
idata_op = fit_op_model()

print("\nFitting Weather model...")
idata_weather = fit_weather_model()

print("\nFitting Belief random-effect model...")
idata_belief = fit_belief_re_model()

# ------------------------------------------------------------
# 6. MODEL COMPARISON (PSIS-LOO)
# ------------------------------------------------------------
cmp = az.compare(
    {
        "OptimalPolicy": idata_op,
        "Weather": idata_weather,
        "Belief_RE": idata_belief,
    },
    ic="loo",
    method="BB-pseudo-BMA",
)

print("\n=== MODEL COMPARISON (ADVI + PSIS-LOO) ===")
print(cmp)

# %% BELIEF_RE + X MODEL COMPARISON (ADVI + PSIS-LOO)
# ==================================================

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import arviz as az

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

df = dat_REV.copy().reset_index(drop=True)

df["subj_idx"] = df["subj_id"].astype("category").cat.codes
df["agent_idx"] = df["agent_id"].astype("category").cat.codes

y = df["participant_forages"].astype(int).values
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

X_EV = zscore(EV_fixed)[:, None]
X_OP = zscore(df["OP_V"].values)[:, None]
W = pd.get_dummies(df["weather_type"], drop_first=True).values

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

def fit_belief_re_model(X=None, model_name="model", n_advi=25000):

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

        approx = pm.fit(
            n=n_advi,
            method="advi",
            progressbar=True
        )

        trace = approx.sample(1000)

    idata = to_idata(trace, model)
    idata = ensure_loglik(idata, model)
    return idata

# --------------------------------------------------
# 5. FIT MODELS
# --------------------------------------------------

print("\nFitting belief_RE baseline...")
idata_belief = fit_belief_re_model(
    X=None,
    model_name="belief_RE"
)

print("\nFitting belief_RE + EV_fixed...")
idata_ev = fit_belief_re_model(
    X=X_EV,
    model_name="belief_RE_plus_EV"
)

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
        "Belief_RE": idata_belief,
        "Belief_RE + EV": idata_ev,
        "Belief_RE + Weather": idata_weather,
        "Belief_RE + OP": idata_op,
    },
    ic="loo",
    method="BB-pseudo-BMA",
)

print("\n=== MODEL COMPARISON (BELIEF_RE + X, ADVI + PSIS-LOO) ===")
print(cmp)

# %% Check Belief Conervativism
""" Check if belief states are kept uncertain """
# ==============================================================
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt

# ------------------------------
# 0) Data checks / prep
# ------------------------------
required_cols = ["subj_id", "agent_id", "participant_forages"]
missing = [c for c in required_cols if c not in dat_REV.columns]
if missing:
    raise RuntimeError(f"Missing required columns: {missing}")

df = dat_REV.copy().reset_index(drop=True)
df["subj_idx"] = df["subj_id"].astype("category").cat.codes
df["agent_idx"] = df["agent_id"].astype("category").cat.codes

y = df["participant_forages"].astype(int).values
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
if "idata_belief_re" not in globals() or idata_belief_re is None:
    print("Fitting Belief_RE model (ADVI)...")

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

        approx = pm.fit(n=30_000, method="advi", progressbar=True)
        trace = approx.sample(2_000)

    idata_belief_re = _to_idata(trace, model)
    print("✓ Stored fitted InferenceData in `idata_belief_re`")
else:
    print("Using existing `idata_belief_re` from workspace.")

# ------------------------------
# 2) Extract posterior samples of belief_sa and transform
# ------------------------------
post = idata_belief_re.posterior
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

# ------------------------------
# 3) Plots
# ------------------------------

# 3.1 Histogram: logit-scale beliefs
plt.figure()
plt.hist(belief_all, bins=60)
plt.axvline(0.0, linestyle="--")
plt.title("Belief_RE: posterior samples of belief_sa (logit scale)")
plt.xlabel("belief_sa (logit)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 3.2 Histogram: probability-scale beliefs
plt.figure()
plt.hist(p_all, bins=60)
plt.axvline(0.5, linestyle="--")
plt.title("Belief_RE: posterior samples of sigmoid(belief_sa) (probability scale)")
plt.xlabel("sigmoid(belief_sa)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 3.3 Per-agent boxplots of posterior means (logit)
plt.figure()
plt.boxplot([belief_mean_sa[:, a] for a in range(n_agents2)],
            labels=[f"agent {a}" for a in range(n_agents2)],
            showfliers=False)
plt.axhline(0.0, linestyle="--")
plt.title("Belief_RE: posterior mean belief_sa by agent (logit scale)")
plt.ylabel("Posterior mean belief_sa")
plt.tight_layout()
plt.show()

# 3.4 Per-agent boxplots of posterior means (probability)
plt.figure()
plt.boxplot([p_mean_sa[:, a] for a in range(n_agents2)],
            labels=[f"agent {a}" for a in range(n_agents2)],
            showfliers=False)
plt.axhline(0.5, linestyle="--")
plt.title("Belief_RE: posterior mean sigmoid(belief_sa) by agent (probability scale)")
plt.ylabel("Posterior mean sigmoid(belief_sa)")
plt.ylim(0, 1)
plt.tight_layout()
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

# %% BELIEF-WEIGHTED MDP AXIS DOMINANCE (CANONICAL DATA)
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

print("Fitting Belief_RE (ADVI)...")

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

    approx = pm.fit(
        n=30_000,
        method="advi",
        progressbar=True
    )

    trace = approx.sample(2_000)

idata_belief_re = pm.to_inference_data(trace, model=model)
print("✓ Stored idata_belief_re")

# ------------------------------------------------------------
# 3) EXTRACT MEAN BELIEFS b(s,a)
# ------------------------------------------------------------

post = idata_belief_re.posterior

belief_sa = post["Belief_RE::belief_sa"].values

belief_sa_mean = belief_sa.mean(axis=(0, 1))  # (subj, agent)

# Convert from logit to probability
b_sa_mean = 1.0 / (1.0 + np.exp(-belief_sa_mean))

# ------------------------------------------------------------
# 4) LOAD PURE MDP AND COMPUTE BELIEF-WEIGHTED ΔQ
# ------------------------------------------------------------

Y, X = pure_MDP()

# Expect: (state=9, weather=2, day=4, outcome=4)
if Y.shape != (9, 2, 4, 4):
    raise RuntimeError(f"Unexpected pure_MDP Y shape: {Y.shape}")

# Decision days only
days = [0, 1, 2]

# Keep states {4,5,7,8}
Q = Y[[4, 5, 7, 8], :, :][:, :, days, :]   # (4, 2, 3, 4)

iR, iS, iT, iP = 0, 1, 2, 3

# Broadcast beliefs
b = b_sa_mean[:, :, None, None, None]   # (subj, agent, 1,1,1)

Q_R = Q[None, None, :, :, :, iR]
Q_S = Q[None, None, :, :, :, iS]
Q_T = Q[None, None, :, :, :, iT]
Q_P = Q[None, None, :, :, :, iP]

Q_coop = b * Q_R + (1.0 - b) * Q_S
Q_def  = b * Q_T + (1.0 - b) * Q_P

DeltaQ = Q_coop - Q_def
# shape: (subj, agent, state=4, weather=2, day=3)

# ------------------------------------------------------------
# 5) AXIS DOMINANCE METRIC
# ------------------------------------------------------------

def axis_importance(delta):
    arr = np.asarray(delta)
    total_var = float(np.var(arr))
    if total_var <= 0 or not np.isfinite(total_var):
        return dict(weather=np.nan, day=np.nan, state=np.nan, total_var=total_var)

    w_means = arr.mean(axis=(0, 2))   # weather
    d_means = arr.mean(axis=(0, 1))   # day
    s_means = arr.mean(axis=(1, 2))   # state

    return dict(
        weather=float(np.var(w_means)) / total_var,
        day=float(np.var(d_means)) / total_var,
        state=float(np.var(s_means)) / total_var,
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

axis_medians = imp_df[["weather", "day", "state"]].median()
dominant_axis = axis_medians.idxmax()

print("\n=== Axis dominance in belief-weighted MDP policy table ===")
print("Median variance fractions:", axis_medians.to_dict())
print("Dominant axis:", dominant_axis)

print("\nDistribution summary:")
print(
    imp_df[["weather", "day", "state"]]
    .describe()
    .to_string(float_format=lambda x: f"{x:.3f}")
)

summary_table = (
    imp_df
    .groupby("agent_idx")[["weather", "day", "state"]]
    .agg(["median", "quantile"])
)

print(summary_table)

# ------------------------------------------------------------
# 7) PLOTS
# ------------------------------------------------------------

plt.figure()
plt.boxplot(
    [imp_df["weather"].dropna(),
     imp_df["day"].dropna(),
     imp_df["state"].dropna()],
    labels=["weather", "day", "state"],
    showfliers=False
)
plt.ylabel("Between-level variance / total variance")
plt.title("Axis dominance in belief-weighted MDP policy table")
plt.tight_layout()
plt.show()

colors = np.where(x > 0, "tab:blue", "tab:orange")

plt.scatter(x, y, c=colors, s=15, alpha=0.7)
plt.axvline(0.0, color="black", linestyle="--", linewidth=1)

plt.xlabel("Belief − 0.5  (signed)")
plt.ylabel("Weather variance fraction")
plt.title("Weather dominance vs belief direction")

plt.tight_layout()
plt.show()

plt.figure()

x = imp_df["belief_mean"] - 0.5     # signed belief deviation
y = imp_df["state"]                 # ENERGY STATE dominance

plt.scatter(x, y, s=15, alpha=0.7)
plt.axvline(0.0, color="black", linestyle="--", linewidth=1)

plt.xlabel("Belief − 0.5  (signed)")
plt.ylabel("Energy-state variance fraction")
plt.title("Energy-state dominance vs belief bias")

plt.tight_layout()
plt.show()

# %% BELIEF-WEIGHTED POLICY-SURFACE AXIS DOMINANCE (DROP-IN)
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
#   - DeltaQ        : (subj, agent, state=4, weather=2, day=3)
#   - b_sa_mean     : (subj, agent) belief means in [0,1]
#   - n_subj, n_agents

# ------------------------------------------------------------
# 1) COMPUTE POLICY SURFACE
# ------------------------------------------------------------
# π* = optimal deterministic policy induced by ΔQ

pi = np.where(
    DeltaQ > 0,
    1.0,
    np.where(DeltaQ < 0, 0.0, 0.5)
)
# π = P(cooperate | belief, state, weather, day)
# shape: (subj, agent, state, weather, day)

# ------------------------------------------------------------
# 2) AXIS DOMINANCE METRIC (POLICY SURFACE)
# ------------------------------------------------------------

def axis_importance_policy(arr):
    """
    Compute between-axis variance fractions on the policy surface π.
    """
    total_var = float(np.var(arr))
    if total_var <= 0 or not np.isfinite(total_var):
        return dict(weather=np.nan, day=np.nan, state=np.nan, total_var=total_var)

    # Collapse across remaining dimensions
    w_means = arr.mean(axis=(0, 2))   # weather
    d_means = arr.mean(axis=(0, 1))   # day
    s_means = arr.mean(axis=(1, 2))   # energy / state

    return dict(
        weather=float(np.var(w_means)) / total_var,
        day=float(np.var(d_means)) / total_var,
        state=float(np.var(s_means)) / total_var,
        total_var=total_var
    )

# ------------------------------------------------------------
# 3) COLLECT POLICY-SURFACE DOMINANCE STATISTICS
# ------------------------------------------------------------

rows = []
for si in range(n_subj):
    for ai in range(n_agents):
        imp = axis_importance_policy(pi[si, ai])
        rows.append(
            dict(
                subj_idx=si,
                agent_idx=ai,
                belief_mean=float(b_sa_mean[si, ai]),
                **imp
            )
        )

policy_imp_df = pd.DataFrame(rows)

# ------------------------------------------------------------
# 4) SUMMARY REPORT
# ------------------------------------------------------------

axis_medians = policy_imp_df[["weather", "day", "state"]].median()
dominant_axis = axis_medians.idxmax()

print("\n=== POLICY-SURFACE AXIS DOMINANCE ===")
print("Median variance fractions:", axis_medians.to_dict())
print("Dominant axis:", dominant_axis)

print("\nDistribution summary:")
print(
    policy_imp_df[["weather", "day", "state"]]
    .describe()
    .to_string(float_format=lambda x: f"{x:.3f}")
)

# ------------------------------------------------------------
# 5) BELIEF-DEPENDENT DOMINANCE PLOTS
# ------------------------------------------------------------

# Signed belief deviation
x = policy_imp_df["belief_mean"] - 0.5

# Weather dominance
plt.figure()
plt.scatter(x, policy_imp_df["weather"], s=15, alpha=0.7)
plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Belief − 0.5 (signed)")
plt.ylabel("Weather dominance (policy surface)")
plt.title("Weather dominance on policy surface vs belief")
plt.tight_layout()
plt.show()

# Energy / state dominance
plt.figure()
plt.scatter(x, policy_imp_df["state"], s=15, alpha=0.7)
plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Belief − 0.5 (signed)")
plt.ylabel("Energy-state dominance (policy surface)")
plt.title("Energy-state dominance on policy surface vs belief")
plt.tight_layout()
plt.show()

# %% BELIEF-DEPENDENT POLICY SWITCHING (FULL DROP-IN)
""" Compare policy switch depending on the belief state """
# ============================================================
import numpy as np
import pymc as pm
import pytensor.tensor as pt
import arviz as az

# ------------------------------------------------------------
# ASSUMED AVAILABLE FROM PREPROCESSING
# ------------------------------------------------------------
# df:
#   sa_id
#   participant_forages
#   weather_type
#   current_energy_participant
#
# n_sa
# ------------------------------------------------------------

# ------------------------------------------------------------
# 1. OUTCOME & INDICES
# ------------------------------------------------------------
y = df["participant_forages"].astype("int8").values
sa_idx = df["sa_id"].values

# ------------------------------------------------------------
# 2. RAW FEATURE MATRICES
# ------------------------------------------------------------

# Weather (dummy coded)
W = pd.get_dummies(
    df["weather_type"].astype("category"),
    drop_first=True
).values.astype("float32")

# Energy (standardized)
E = df["current_energy_participant"].astype("float32").values
E = (E - E.mean()) / E.std()

n_obs = len(y)
n_weather = W.shape[1]

# ------------------------------------------------------------
# 3. BUILD ORTHOGONALIZED FEATURES (NUMPY SIDE)
# ------------------------------------------------------------

# --- energy ⟂ belief (placeholder until belief estimated)
# this will be recomputed inside the model symbolically

# ------------------------------------------------------------
# 4. MODEL
# ------------------------------------------------------------

with pm.Model(name="Belief_Modulated_Policy_Orthogonalized") as model:

    # --------------------------------------------------------
    # SUBJECT–AGENT BASELINE
    # --------------------------------------------------------
    a_sa = pm.Normal(
        "a_sa",
        mu=0.0,
        sigma=1.0,
        shape=n_sa
    )

    # --------------------------------------------------------
    # LATENT BELIEF (ONE PER SUBJECT–AGENT)
    # --------------------------------------------------------
    mu_b = pm.Normal("mu_b", 0.0, 1.0)
    sigma_b = pm.HalfNormal("sigma_b", 1.0)

    z_b = pm.Normal("z_b", 0.0, 1.0, shape=n_sa)

    belief_logit = pm.Deterministic(
        "belief_logit",
        mu_b + sigma_b * z_b
    )

    belief = pm.Deterministic(
        "belief",
        pm.math.sigmoid(belief_logit)
    )

    belief_c = belief - belief.mean()

    # --------------------------------------------------------
    # ORTHOGONALIZE FEATURES W.R.T. BELIEF
    # --------------------------------------------------------

    # Energy residual
    beta_E_proj = pm.math.dot(belief_c[sa_idx], E) / pm.math.dot(belief_c[sa_idx], belief_c[sa_idx])
    E_resid = E - beta_E_proj * belief_c[sa_idx]

    # Weather residuals
    W_resid = []
    for j in range(n_weather):
        wj = W[:, j]
        beta_w_proj = pm.math.dot(belief_c[sa_idx], wj) / pm.math.dot(belief_c[sa_idx], belief_c[sa_idx])
        W_resid.append(wj - beta_w_proj * belief_c[sa_idx])

    W_resid = pt.stack(W_resid, axis=1)

    # --------------------------------------------------------
    # MAIN EFFECTS
    # --------------------------------------------------------
    beta_belief = pm.Normal("beta_belief", 0.0, 1.0)
    beta_energy = pm.Normal("beta_energy", 0.0, 1.0)
    beta_weather = pm.Normal("beta_weather", 0.0, 1.0, shape=n_weather)

    # --------------------------------------------------------
    # INTERACTIONS (CLEAN TEST)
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

    # --------------------------------------------------------
    # LIKELIHOOD
    # --------------------------------------------------------
    pm.Bernoulli("y", logit_p=logits, observed=y)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------
    approx = pm.fit(
        n=30_000,
        method="advi",
        progressbar=True
    )

    trace = approx.sample(2_000)

idata_policy = pm.to_inference_data(trace, model=model)
idata_policy = pm.compute_log_likelihood(idata_policy, model=model)

print("✓ Orthogonalized joint belief–policy model fitted")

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

