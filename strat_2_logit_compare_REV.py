# %% 0. System Requirements
"""=== 0. General setting ===
    - System requirements check
    - GPU detection and configuration
    - Random seed
    - CPU optimization
    - Path configuration"""
# =============================================================================
# CRITICAL: Setup environment BEFORE any imports that might use PyTensor
import os
import sys

# Debug flag - set before any configuration
debug_mode = False  # Set to True when debugging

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
    optimizer = "fast_compile" if debug_mode else "fast_run"
    os.environ["PYTENSOR_FLAGS"] = f"floatX=float32,optimizer={optimizer},allow_gc=True,exception_verbosity=high"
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
    optimizer = "fast_compile" if debug_mode else "fast_run"
    os.environ["PYTENSOR_FLAGS"] = f"floatX=float32,optimizer={optimizer},allow_gc=True,exception_verbosity=high"
    os.environ["PYTENSOR_DEVICE"] = "cpu"  # Explicitly set CPU device

# NOW explicitly import and configure PyTensor
try:
    import pytensor
    # Double-check configuration directly
    if gpu_available:
        # Try to force configuration directly
        try:
            # Don't set device directly - it uses the environment variable now
            pytensor.config.floatX = "float32" 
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
thread_count = max(1, cpu_count - 1)
thread_config = {
    'MKL_THREADING_LAYER': 'GNU',
    'MKL_NUM_THREADS': str(thread_count),
    'OPENBLAS_NUM_THREADS': str(thread_count),
    'OMP_NUM_THREADS': str(max(1, cpu_count - 2)),  # Leave a bit more headroom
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


# %% 1. Data Preprocessing
"""=== 1. Get strategy predictions ==="""
# =============================================================================
"""=== 1.1 Load and filter raw data ==="""
import pandas as pd
from strat_1_extract_data import dat_REV, allC_a, allD_a, rand_a
# Filtering
dat_REV = dat_REV[dat_REV['current_energy_agent'] != 0]
allC_a = allC_a[allC_a['current_energy_agent'] != 0]
allD_a = allD_a[allD_a['current_energy_agent'] != 0]
rand_a = rand_a[rand_a['current_energy_agent'] != 0]
# dat_REV = dat_REV[dat_REV['days.thisN'] != 2]
# allC_a = allC_a[allC_a['days.thisN'] != 2]
# allD_a = allD_a[allD_a['days.thisN'] != 2]
# rand_a = rand_a[rand_a['days.thisN'] != 2]

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
"""=== 1.2 Preprocess data ===
    - Compute strategy predictions
    - Prepare data format for modeling
    - Filter valid subject data
"""
strategies = [
    'weather',  # Weather-based
    'optimal',  # Optimal policy
    # 'environment',  # Environment strategy (merged optimal + weather)
    # 'ws_ls',    # WSLS (Win Stay Lose Shift with RL reward structure)
    # 'tft',      # TFT
    # 'inverse', # inverse strategy
    # 'undef',     # catch-all/undefined
    'energy_s',   # energy_s-based
    'energy_o',   # energy_o-based
    # 'day',      # Day-based
    # 'flip_flop',# Flip-flop strategy 
    # 'all_c',    # Always cooperate
    # 'all_d',    # Always defect
    # 'autoreg',  # Gradual drift
    # 'rhythmic', # Rythmic strategy
    # 'gtft',     # GTFT
    # 'ntft',     # NTFT
    # 'grim',     # Grim trigger
    # 'soft_grim',# Soft Grim trigger
    # 'gradual',  # Gradual retaliation
]

# Get environment strategies
"""===  optimal policy (max sophistication), 
    weather based (forage in good weather), 
    energy_s based (forage in low energy_s) ==="""
dat_REV['optimal_move'] = dat_REV['OP_C']
allC_a['optimal_move'] = allC_a['OP_C']
allD_a['optimal_move'] = allD_a['OP_C']
rand_a['optimal_move'] = rand_a['OP_C']
dat_REV['weather_move'] = dat_REV['weather_type']
allC_a['weather_move'] = allC_a['weather_type']
allD_a['weather_move'] = allD_a['weather_type']
rand_a['weather_move'] = rand_a['weather_type']
# energy_s preference should be flipped for allC
dat_REV['energy_s_move'] = 1 - np.array(dat_REV['current_energy_participant'] - 1).astype(int)
# Invert energy_s policy for agent_type == 'allC' (0 <-> 1)
dat_REV.loc[dat_REV['agent_type'] == 'allC', 'energy_s_move'] = 1 - dat_REV.loc[dat_REV['agent_type'] == 'allC', 'energy_s_move']
# Add day-based strategy
dat_REV['day_move'] = np.clip(1 - np.array(dat_REV['current_day'] - 1, dtype=int), 0, 1)
# Invert day policy for agent_type == 'allC' (0 <-> 1)
dat_REV.loc[dat_REV['agent_type'] == 'allD', 'day_move'] = 1 - dat_REV.loc[dat_REV['agent_type'] == 'allD', 'day_move']

# energy_o preference should be flipped for allC
dat_REV['energy_o_move'] = np.array(dat_REV['current_energy_agent'] - 1).astype(int)
# Invert energy_o policy for agent_type == 'rand' (0 <-> 1)
dat_REV.loc[dat_REV['agent_type'] == 'rand', 'energy_o_move'] = 1 - dat_REV.loc[dat_REV['agent_type'] == 'rand', 'energy_o_move']

# Create environment strategy by averaging optimal and weather
dat_REV['environment_move'] = (dat_REV['optimal_move'] + dat_REV['weather_move']) / 2
allC_a['environment_move'] = (allC_a['optimal_move'] + allC_a['weather_move']) / 2
allD_a['environment_move'] = (allD_a['optimal_move'] + allD_a['weather_move']) / 2
rand_a['environment_move'] = (rand_a['optimal_move'] + rand_a['weather_move']) / 2

dat_REV = dat_REV.sort_index()
allC_a = allC_a.sort_index()
allD_a = allD_a.sort_index()
rand_a = rand_a.sort_index()

# ------------------------------------
# Final Filter for First Day Only
# ------------------------------------
# dat_REV = dat_REV[dat_REV['current_day'] == 1]

# Extract data per subject per opponent
strat_proportions = []
strat_movesinclus = []  # To store learning curve parameters per subject/opponent

for subject in dat_REV['subj_nr'].unique():
    for agent in dat_REV['agent_type'].unique():
        # Get this subject's data with this opponent
        subject_data = dat_REV[(dat_REV['subj_nr'] == subject) & 
                (dat_REV['agent_type'] == agent)].sort_index()
        

        # Initialize requirements for modeling
        # ==================================
        responses = subject_data['participant_forages'].values
        opponent_moves = subject_data['agent_forages'].values

        # Extract energy and survival data for reward-based strategies
        participant_energy = subject_data['current_energy_participant'].values
        participant_return = subject_data['new_state_participant'].values if 'new_state_participant' in subject_data.columns else participant_energy
        opportunities = 0

        all_c_move = [1]  # Always cooperate
        all_d_move = [0]  # Always defect
        undef_move = [0.5]  # catch-all/undefined
        tft_move = [1]    # Initialize TFT
        gtft_move = [1]   # Initialize GTFT
        ntft_move = [1]   # Initialize NTFT
        grim_move = [1]   # Initialize Grim trigger
        soft_grim_move = [1]  # Initialize Soft Grim trigger
        ws_ls_move = [0.5]  # Initialize WSLS
        grad_move = [1]   # Initialize Gradual retaliation
        flip_move = [0.5]  # Flip-flop strategy
        autoreg_move = [0.5]  # Gradual drift strategy
        rhythmic_move = [
            float(np.random.choice(
                [0, 1], 
                size=1)[0])]  # Rythmic strategy random initialization

        # Compute strategy match and model responses
        # ==========================================
        defection_count = 0  # Counter for opponent's defections
        retaliation_level = 0  # Current level of retaliation
        change_level = 0
        for i in range(1, len(responses)):

            # Strategies
            all_c_move.append(1)  # Always cooperate
            all_d_move.append(0)  # Always defect
            undef_move.append(0.5)  # undefom/mixed strategy
            tft_move.append(opponent_moves[i-1])    # TFT
            ntft_move.append(0.1)   # NTFT
            gtft_move.append(opponent_moves[i-1])   # GTFT
            grim_move.append(1) # Grim trigger
            soft_grim_move.append(1) # Soft Grim trigger
            
            # WSLS based on RL reward structure: Win Stay, Lose Shift
            # Calculate reward from previous trial using RL reward structure
            if i > 0:  # Ensure we have previous trial data
                # Previous trial data
                prev_participant_energy = participant_energy[i-1] if i-1 < len(participant_energy) else 1
                prev_participant_return = participant_return[i-1] if i-1 < len(participant_return) else 1

                # Survival check: participant had energy > 0
                participant_survived = prev_participant_energy > 0

                # Food gain check: participant gained energy
                food_gained = prev_participant_return > prev_participant_energy

                # RL reward structure:
                # If survived without food gain: reward = 0
                # If survived with food gain: reward = 1  
                # If not survived: reward = -1
                if not participant_survived:
                    reward = -1  # Did not survive
                elif food_gained:
                    reward = 1   # Survived with food gain  
                else:
                    reward = 0   # Survived without food gain
                
                # WSLS: Stay if reward >= 0 (win), shift if reward < 0 (lose)
                if reward >= 0:  # Win or neutral outcome
                    ws_ls_move.append(responses[i-1])  # Stay with previous choice
                else:  # Lose outcome  
                    ws_ls_move.append(1 - responses[i-1])  # Shift from previous choice
            else:
                ws_ls_move.append(0.5)  # Default for first trial
                
            flip_move.append(1-responses[i-1])  # Flip-flop strategy
            rhythmic_move.append(1-rhythmic_move[i-1])  # Rythmic strategy

            if opponent_moves[i-1] == 1:    # NTFT with 90% copying
                ntft_move[-1] = 0.9
            
            if opponent_moves[i-1] == 0:    # SGTFT with forgiveness
                gtft_move[-1] = 0.1
            
            if 0 in opponent_moves[:i-1]:   # Grim trigger
                grim_move[-1] = 0

            soft_grim_move[-1] = grim_move[-1]  # Soft Grim trigger
            if np.all(opponent_moves[max(i-2,0):i-1] == 1):    # forgiveness
                soft_grim_move[-1] = 1
            
            if opponent_moves[i-1] == 0:    # Gradual strategy
                defection_count += 1
                retaliation_level = 1 - np.exp(-(defection_count / 3))  # Asymptotically approaches 1
            elif opponent_moves[i-1] == 1:
                defection_count -= 1
                defection_count = max(0, defection_count)
                retaliation_level = retaliation_level * 0.7  # Exponential decay towards 0
            grad_move.append(1-retaliation_level)  # Gradual retaliation
            
            # Count consecutive same responses safely
            streak_length = 1
            # Start from previous move and count backwards as long as they match
            for j in range(i-2, -1, -1):  # Go backwards from i-2 to 0
                if j >= 0 and responses[j] == responses[i-1]:  # Check if index is valid
                    streak_length += 1
                else:
                    break  # Stop when we hit a different response or go out of bounds
            
            # Calculate probability based on streak length
            tau = 3.0  # Controls how quickly probability shifts
            if responses[i-1] == 1:  # If current streak is cooperation
                # Increasing probability of defection as cooperative streak grows
                defect_prob = 1 - np.exp(-(streak_length / tau))
                auto_move = 1 - defect_prob  # Lower value = higher defection probability
            else:  # If current streak is defection
                # Increasing probability of cooperation as defective streak grows
                coop_prob = 1 - np.exp(-(streak_length / tau))
                auto_move = coop_prob  # Higher value = higher cooperation probability

            # Add the autoregressive move
            autoreg_move.append(auto_move)
        
        # Define inverse strategy
        inverse_move = [1-tft_move[j] for j in range(len(responses))]
        if agent == 'rand':
            inverse_move = [0.5 for j in range(len(responses))]

        # Add model moves to data
        subject_data['all_c_move'] = all_c_move
        subject_data['all_d_move'] = all_d_move
        subject_data['undef_move'] = undef_move
        subject_data['tft_move'] = tft_move
        subject_data['gtft_move'] = gtft_move
        subject_data['ntft_move'] = ntft_move
        subject_data['grim_move'] = grim_move
        subject_data['soft_grim_move'] = soft_grim_move
        subject_data['ws_ls_move'] = ws_ls_move
        subject_data['gradual_move'] = grad_move
        subject_data['flip_flop_move'] = flip_move
        subject_data['autoreg_move'] = autoreg_move
        subject_data['rhythmic_move'] = rhythmic_move
        subject_data['inverse_move'] = inverse_move
        strat_movesinclus.append(subject_data)

# Combine individual rows into a single row per subject
strat_models_df = pd.concat(strat_movesinclus)

# =============================================================================
"""=== 1.3 Prepare data ===
    dict of dicts
    sort per subject an agents
    filter to exclude first trial
    - raw data (DataFrame)
    - responses (list)
    - strategy space (2D array)"""
# Extract unique subjects
subject_ids = sorted(strat_models_df['subj_nr'].unique())
# Agent types
agent_types = ['allC', 'allD', 'rand']

# Prep subject specific data
# --------------------------
all_subject_data = {}

# Check if we need to modify the strategies list
if 'day' in strategies:
    # Find the index of 'day'
    day_idx = strategies.index('day')
    
    # Create a new strategies list replacing 'day' with day dummies (excluding day as reference)
    new_strategies = strategies.copy()
    new_strategies[day_idx:day_idx+1] = ['day']
    
    # Update global strategies list
    strategies = new_strategies

for subject_id in subject_ids:
    subject_data = strat_models_df[strat_models_df['subj_nr'] == subject_id].copy()
    
    # Get data for each subject-agent pair
    subject_dREV = {}
    observed_dict = {}
    strat_preds_dict = {}
    strat_preds_dict_norm = {}

    for agent in agent_types:
        if agent in subject_data['agent_type'].values:
            # Filter data for this agent type
            agent_data = subject_data[subject_data['agent_type'] == agent].copy()
            
            # Sort by index
            agent_data = agent_data.sort_values(['forest_nr', 'days.thisN']).reset_index(drop=True)
            
            # Get responses
            responses = agent_data['participant_forages'].values

            # Strategy predictions
            print("=== Subject", str(subject_id)+":", "Strategies and their Predictions ===")
            print('===================================================')
            print(responses)
            strategy_predictions = np.zeros((len(responses), len(strategies)))
            
            # Fill in strategy predictions
            for i, strat in enumerate(strategies):
                if strat.startswith('day'):
                    # Create dummy variables for days using pandas get_dummies
                    day_dummies = pd.get_dummies(agent_data['day_move'], prefix='day')
                    
                    # Drop both day_2 and day from the dummy variables
                    columns_to_drop = []
                    if 'day_2' in day_dummies.columns:
                        columns_to_drop.append('day_2')
                    if 'day' in day_dummies.columns:
                        columns_to_drop.append('day')
                    
                    if columns_to_drop:
                        day_dummies = day_dummies.drop(columns_to_drop, axis=1)
                    
                    # Assign dummy values to strategy predictions
                    # Use only day_0 dummy for both strategies
                    if strat == 'day' and 'day_0' in day_dummies.columns:
                        strategy_predictions[:, i] = day_dummies['day_0'].values
                        print(strat)
                        print(day_dummies['day_0'].iloc[:].values)
                        print('----------------------------------------')

                else:
                    # Regular strategy
                    col = f"{strat}_move"
                    if col in agent_data.columns:
                        strategy_predictions[:, i] = agent_data[col].values
                        print(col)
                        print(agent_data[col].iloc[:].values)
                        print('----------------------------------------')
                    if col in agent_data.columns:
                        strategy_predictions[:, i] = agent_data[col].values
                        print(col)
                        print(agent_data[col].iloc[:].values)
                        print('----------------------------------------')

            # Filter sessions and filter out index 0 and 15 from all arrays (because no previous trial)
            valid_indices = [i for i in range(30)]# if i not in [0, 15]]

            subject_dREV[agent] = agent_data.reset_index(drop=True)
            observed_dict[agent] = responses[:]
            strat_preds_dict[agent] = strategy_predictions[:]

            # Apply different normalizations based on strategy type
            normalized_preds = np.zeros_like(strategy_predictions)
            
            for i, strat in enumerate(strategies):
                # Extract original values
                original_values = strategy_predictions[:, i]
                
                # Calculate stats for normalization
                min_val = np.min(original_values)
                max_val = np.max(original_values)
                mean_val = np.mean(original_values)
                
                # Dummy-coded day variables are already binary, just copy
                if strat.startswith('day_'):
                    normalized_preds[:, i] = original_values
                    print(f"No normalization needed for {strat} - already binary coded")
                # Different normalization depending on strategy type
                elif min_val == 0 and max_val == 1 or strat == 'tft' or strat == 'gradual' or strat == 'autoreg' or strat == 'undef' or strat == 'inverse':
                    # Values already in valid range, use as-is
                    normalized_preds[:, i] = original_values
                    print(f"No normalization applied to {strat} strategy - values already in range [0, 1]")
                elif strat == 'optimal':
                    # Zero-centered normalization for optimal policy
                    zero_scale_factor = max(abs(min_val), abs(max_val))
                    normalized_preds[:, i] = 0.5 + (original_values / (2 * zero_scale_factor))
                    print(f"Applied zero-centered normalization to {strat} strategy")
                else:
                    # Mean-centered normalization for other strategies
                    mean_centered_vals = original_values - mean_val
                    mean_scale_factor = max(abs(min_val - mean_val), abs(max_val - mean_val))
                    normalized_preds[:, i] = 0.5 + (mean_centered_vals / (2 * mean_scale_factor))
                    print(f"Applied mean-centered normalization to {strat} strategy")

            # Use the normalized predictions instead of the original
            strat_preds_dict_norm[agent] = normalized_preds[:]
            
    all_subject_data['sbj_'+str(subject_id)] = {
        'data_dict': subject_dREV,
        'observed_dict': observed_dict,
        'strat_preds_dict': strat_preds_dict,
        'strat_preds_dict_norm': strat_preds_dict_norm
    }

# Concatenate each subject_dREV and strat_preds_dict per sbj_nr in all_subject_data along axis 1
concatenated_subjects = []

for subject_id, subject_data in all_subject_data.items():
    # Concatenate all agent data
    subject_dfs = []
    for agent, df in subject_data['data_dict'].items():
        # Ensure correct sorting before concatenation
        if 'forest_nr' in df.columns and 'days.thisN' in df.columns:
            df = df.sort_values(['forest_nr', 'days.thisN']).reset_index(drop=True)
        subject_dfs.append(df)
    
    subject_dREV = pd.concat(subject_dfs, axis=0)
    
    # For strategy predictions, we need to maintain the same order
    strat_preds = []
    strat_preds_norm = []
    for agent in agent_types:
        if agent in subject_data['strat_preds_dict']:
            strat_preds.append(pd.DataFrame(
                subject_data['strat_preds_dict'][agent], 
                columns=strategies
            ))
            strat_preds_norm.append(pd.DataFrame(
                subject_data['strat_preds_dict_norm'][agent], 
                columns=[f"norm_{strat}" for strat in strategies]
            ))
    
    # Concatenate strategy predictions
    strat_preds_dict = pd.concat(strat_preds, axis=0)
    strat_preds_dict_norm = pd.concat(strat_preds_norm, axis=0)
    
    # Combine all data: subject data, unnormalized and normalized predictions
    concatenated_subject = pd.concat([subject_dREV, strat_preds_dict, strat_preds_dict_norm], axis=1, ignore_index=False)
    
    concatenated_subjects.append(concatenated_subject)

print("original model values")
print(strat_preds_dict)
print("normalized model values")
print(strat_preds_dict_norm)

# Concatenate all resulting dataframes along axis 0
final_concatenated_df = pd.concat(concatenated_subjects, axis=0)

# Save final_concatenated_df to a CSV file
output_csv_path = os.path.join(path, "final_concatenated_df.csv")
final_concatenated_df.to_csv(output_csv_path, index=False)
print(f"Saved final_concatenated_df to {output_csv_path}")

# Create a header file with column names and explanations
header_file_path = os.path.join(path, "column_headers.txt")
with open(header_file_path, "w") as header_file:
    header_file.write("Headers of Interest for Hierarchical HMM Strategy Model\n")
    header_file.write("Column Name\tDescription\n")
    header_file.write("===========\t===========\n")

    # Add all variables mentioned in the script
    variables = [
        ("subj_nr", "grouping variable"),
        ("agent_types", "subgrouping variable"),
        ("participant_forages", "observations"),
        ("weather_move", "strategy prediction"),
        ("energy_s_move", "strategy prediction"),
        ("optimal_move", "strategy prediction"),
        ("all_c_move", "strategy prediction"),
        ("all_d_move", "strategy prediction"),
        ("tft_move", "strategy prediction"),
        ("ws_ls_move", "strategy prediction"),
        ("flip_flop_move", "strategy prediction"),
        ("undef_move", "strategy prediction"),
        ("gtft_move", "strategy prediction"),
        ("ntft_move", "strategy prediction"),
        ("grim_move", "strategy prediction"),
        ("soft_grim_move", "strategy prediction"),
        ("gradual_move", "strategy prediction")
    ]

    for variable, description in variables:
        header_file.write(f"{variable}\t{description}\n")

# print(f"Saved column headers and variables to {header_file_path}")

"""=== 1.4 Export data for future analysis ===
    - Save all computed variables for reuse
    - Export the raw data to be processed later
"""
# ========================================================================
import pickle
# Define output path
export_file = os.path.join(path, f"dat_PREP.pkl")

# Export all variables that are needed for later analysis
export_data = {
    'strategies': strategies,
    'subject_ids': subject_ids,
    'all_subject_data': all_subject_data,
    'strat_models_df': strat_models_df,
    'final_concatenated_df': final_concatenated_df,
    'strat_preds_dict_norm': strat_preds_dict_norm,
    'strat_preds_dict': strat_preds_dict,
    'dat_REV': dat_REV,
    'allC_a': allC_a,
    'allD_a': allD_a,
    'rand_a': rand_a,
}

# Save to pickle file
with open(export_file, 'wb') as f:
    pickle.dump(export_data, f)

print(f"Exported all preprocessed data to: {export_file}")

"""=== 1.4 Filter valid data ==="""
# ========================================================================
# First check that each subject has all required data
valid_subjects = []
for subject_id in subject_ids:
    subject_key = f'sbj_{subject_id}'
    if subject_key in all_subject_data:
        if len(all_subject_data[subject_key]['observed_dict']) > 0:
            valid_subjects.append(subject_id)

print(f"Found {len(valid_subjects)} valid subjects with complete data")
print(f"Valid subjects' ID: {valid_subjects}")

# %% 2.1 Compare belief (intercept with agent) vs selected policies (no agent effects)
"""=== 2.1 Compare agent-type belief model vs policies without agent interactions ==="""
# =============================================================================
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# Models to compare:
compare_policies = ['weather', 'energy_s', 'energy_o', 'day', 'optimal']
# "belief_agent" is the intercept model but with agent_type effects (tests agent importance)
model_keys = ['belief_agent'] + compare_policies

def fit_belief_agent_model(data=final_concatenated_df):
    """Fit a model where agent_type (belief about agent) is the predictor (no policy X)."""
    data = data.copy()
    data['y'] = data['participant_forages'].values

    # Subject dummies
    subject_dummies = pd.get_dummies(data['subj_nr'], prefix='subject', drop_first=True)
    # Agent dummies (agent effect only)
    agent_dummies = pd.get_dummies(data['agent_type'], prefix='agent', drop_first=True)

    # Combine into dataframe
    data = pd.concat([data, subject_dummies, agent_dummies], axis=1)

    # Build formula: y ~ agent_dummies + subject_dummies
    formula = "y ~ " + " + ".join(agent_dummies.columns) + " + " + " + ".join(subject_dummies.columns)

    try:
        model = smf.logit(formula, data=data)
        result = model.fit(disp=0)
        print("\nBelief-agent model formula:", formula)
        print(result.summary())
        return {"result": result, "formula": formula, "aic": result.aic, "bic": result.bic}
    except Exception as e:
        print("Error fitting belief_agent model:", e)
        return None

def fit_policy_no_agent_model(policy_name, data=final_concatenated_df):
    """Fit a model for policy_name with NO agent_type effects (only policy X + subject dummies)."""
    data = data.copy()
    data['y'] = data['participant_forages'].values

    # Try to find the appropriate column for the policy:
    if policy_name in data.columns:
        data['X'] = pd.to_numeric(data[policy_name], errors='coerce').fillna(0.0)
    elif f"norm_{policy_name}" in data.columns:
        data['X'] = pd.to_numeric(data[f"norm_{policy_name}"], errors='coerce').fillna(0.0)
    else:
        # fallback to zero if not present
        print(f"Warning: policy column for '{policy_name}' not found. Using zeros.")
        data['X'] = 0.0

    # Convert categorical X to numeric if needed
    if pd.api.types.is_categorical_dtype(data['X']):
        data['X'] = data['X'].cat.codes

    # Subject dummies
    subject_dummies = pd.get_dummies(data['subj_nr'], prefix='subject', drop_first=True)
    data = pd.concat([data, subject_dummies], axis=1)

    formula = "y ~ X + " + " + ".join(subject_dummies.columns)

    try:
        model = smf.logit(formula, data=data)
        result = model.fit(disp=0)
        print(f"\nPolicy (no-agent) model for '{policy_name}' formula:", formula)
        print(result.summary())
        return {"result": result, "formula": formula, "aic": result.aic, "bic": result.bic}
    except Exception as e:
        print(f"Error fitting policy model for {policy_name}: {e}")
        # try simpler model with only X if subject dummies cause issues
        try:
            simpler_formula = "y ~ X"
            model = smf.logit(simpler_formula, data=data)
            result = model.fit(disp=0)
            print(f"Fitted simpler model for '{policy_name}':", simpler_formula)
            print(result.summary())
            return {"result": result, "formula": simpler_formula, "aic": result.aic, "bic": result.bic}
        except Exception as e2:
            print(f"Also failed simpler model for {policy_name}: {e2}")
            return None

# Fit the models
print("\n=== Fitting belief_agent and selected policy models (no agent interactions) ===")
comparison_models = {}

# belief agent
comparison_models['belief_agent'] = fit_belief_agent_model()

# policies without agent effects
for pol in compare_policies:
    comparison_models[pol] = fit_policy_no_agent_model(pol)

# Build comparison dataframe (BIC-focused)
comparison_data = {'model': [], 'BIC': [], 'formula': []}
for k, v in comparison_models.items():
    if v and 'result' in v:
        comparison_data['model'].append(k)
        comparison_data['BIC'].append(v['bic'])
        comparison_data['formula'].append(v['formula'])

comparison_df = pd.DataFrame(comparison_data).sort_values('BIC').reset_index(drop=True)
if not comparison_df.empty:
    comparison_df['delta_BIC'] = comparison_df['BIC'] - comparison_df['BIC'].min()
    comparison_df['BIC_weight'] = np.exp(-0.5 * comparison_df['delta_BIC'])
    comparison_df['BIC_weight'] = comparison_df['BIC_weight'] / comparison_df['BIC_weight'].sum()

    print("\n=== Comparison: belief_agent vs policies (no agent effects) ===")
    print(comparison_df[['model', 'BIC', 'delta_BIC', 'BIC_weight']])

    # Plot delta BIC
    titel_size = 28
    label_size = 22
    tick_size = 18

    plt.figure(figsize=(10, 6))
    plt.barh(comparison_df['model'], comparison_df['delta_BIC'], color='skyblue')
    plt.xlabel('Δ BIC (0 = best model)', fontsize=label_size)
    plt.ylabel('Model', fontsize=label_size)
    plt.title('Belief (agent) vs Policies (no agent effects): ΔBIC', fontsize=titel_size)
    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)
    plt.axvline(x=2, color='red', linestyle='--', alpha=0.7, label='Δ BIC = 2')
    plt.axvline(x=10, color='orange', linestyle='--', alpha=0.7, label='Δ BIC = 10')
    plt.legend(fontsize=tick_size-6)
    plt.tight_layout()
    # plt.savefig(os.path.join(path, 'belief_vs_policy_delta_bic.png'), dpi=300)
    plt.show()

    # Plot BIC weights
    plt.figure(figsize=(8, 6))
    plt.barh(comparison_df['model'], comparison_df['BIC_weight'], color='lightgreen')
    plt.xlabel('Model Weight (BIC)', fontsize=label_size)
    plt.title('Model Weights: belief_agent vs policies (no agent effects)', fontsize=titel_size)
    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)
    plt.tight_layout()
    # plt.savefig(os.path.join(path, 'belief_vs_policy_bic_weights.png'), dpi=300)
    plt.show()

else:
    print("No models successfully fitted for comparison.")

# %% 2.2 Logistic regression MLE
"""=== 2.2 Run logistic regressions with MLE ==="""
# =============================================================================
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

strategies = strategies + ['intercept']

def run_strategy_model(strategy_name, data=final_concatenated_df):
    """Run a logistic regression with statsmodels instead of pymer4
    
    Special handling for 'inverse' strategy: runs without agent type effects
    to avoid multicollinearity issues where rand agent has constant values.
    """
    
    # Prep data
    data = data.copy()  # Create a copy to avoid modifying the original
    if strategy_name != 'intercept':
        # Get strategy
        column_name = f'{strategy_name}'
        if column_name in data.columns:
            data['X'] = data[column_name].values
        else:
            print(f"Warning: Column '{column_name}' not found. Available columns: {data.columns}")
            # Fallback: use zeros
            data['X'] = np.zeros(len(data))
        
        # Convert categorical data to numeric if necessary
        if pd.api.types.is_categorical_dtype(data['X']):
            print(f"Converting categorical variable to numeric codes")
            data['X'] = data['X'].cat.codes
        
        X = data['X'].values
    else:
        X = np.zeros(len(data))  # Dummy variable for interceptined strategy
    
    data['y'] = data['participant_forages'].values    # Response variable
    
    # Create dummy variables for subjects
    subject_dummies = pd.get_dummies(data['subj_nr'], prefix='subject', drop_first=True)
    data = pd.concat([data, subject_dummies], axis=1)

    # Handle agent type effects based on strategy
    if 'agent_type' in data.columns and strategy_name != 'intercept':
        
        # SPECIAL CASE: inverse strategy with NO agent effects at all
        if strategy_name == 'inverse':
            print(f"Fitting simple model for {strategy_name} strategy (no agent effects)")
            
            # Formula with NO agent effects - only strategy prediction and subject effects
            formula = "y ~ X"
            
        else:
            # STANDARD CASE: all other strategies with interactions
            print(f"Fitting interaction model for {strategy_name} strategy")
            
            # Create dummies and interactions
            agent_dummies = pd.get_dummies(data['agent_type'], prefix='agent', drop_first=True)
            data = pd.concat([data, agent_dummies], axis=1)
            
            # Create interaction terms
            for col in agent_dummies.columns:
                data[f'X_{col}'] = data['X'] * data[col]
            
            # Create formula with interactions
            formula = "y ~ X + " + " + ".join(agent_dummies.columns) + " + " + " + ".join([f'X_{col}' for col in agent_dummies.columns])
    else:
        # No agent type column or interceptined strategy
        formula = "y ~ 1"
    
    # Add subject dummy variables to formula
    formula += " + " + " + ".join(subject_dummies.columns)
    
    # Create and fit the model
    try:
        # Fit logistic regression
        model = smf.logit(formula, data=data)
        result = model.fit(disp=0)  # disp=0 suppresses convergence messages
        
        # Print summary
        print(f"\nModel formula for {strategy_name}: {formula}")
        print(result.summary())
        
        # Return results
        return {
            "result": result, 
            "formula": formula,
            "aic": result.aic,
            "bic": result.bic,
            "X": X,
            "model_type": "simple" if strategy_name == 'inverse' else "interaction"
        }
    except Exception as e:
        print(f"Error fitting model for {strategy_name}: {e}")
        
        # Try a simpler model if the complex one fails
        try:
            simpler_formula = "y ~ X + " + " + ".join(subject_dummies.columns)
            print(f"Attempting simpler model for {strategy_name}: {simpler_formula}")
            model = smf.logit(simpler_formula, data=data)
            result = model.fit(disp=0)
            print(result.summary())
            return {
                "result": result, 
                "formula": simpler_formula,
                "aic": result.aic,
                "bic": result.bic,
                "X": X,
                "model_type": "simple"
            }
        except Exception as e2:
            print(f"Error fitting simpler model for {strategy_name}: {e2}")
            return None

# Loop through strategies, run models, and collect results
print("\n=== Running logistic regression models for each strategy ===")
model_results = {}

for strategy in strategies:
    print(f"\nFitting model for strategy: {strategy}")
    model_result = run_strategy_model(strategy)
    if model_result:
        model_results[strategy] = model_result

titel_size = 35
label_size = 30
tick_size = 25

# Create comparison dataframe
if model_results:
    # Extract AIC and BIC for each model
    comparison_data = {
        'strategy': [],
        # 'AIC': [],
        'BIC': [],
        'formula': []
    }
    
    for strategy, result in model_results.items():
        if result and 'result' in result:
            model_result = result['result']
            comparison_data['strategy'].append(strategy)
            # comparison_data['AIC'].append(model_result.aic)
            comparison_data['BIC'].append(model_result.bic)
            comparison_data['formula'].append(result['formula'])
    
    # Create DataFrame
    comparison_df = pd.DataFrame(comparison_data)
    
    # Sort by BIC (lower is better)
    comparison_df = comparison_df.sort_values('BIC')
    
    # Calculate delta BIC (difference from best model)
    # comparison_df['delta_AIC'] = comparison_df['AIC'] - comparison_df['AIC'].min()
    comparison_df['delta_BIC'] = comparison_df['BIC'] - comparison_df['BIC'].min()
    
    # Calculate BIC weights only
    # comparison_df['AIC_weight'] = np.exp(-0.5 * comparison_df['delta_AIC'])
    # comparison_df['AIC_weight'] = comparison_df['AIC_weight'] / comparison_df['AIC_weight'].sum()
    
    # Calculate BIC weights
    comparison_df['BIC_weight'] = np.exp(-0.5 * comparison_df['delta_BIC'])
    comparison_df['BIC_weight'] = comparison_df['BIC_weight'] / comparison_df['BIC_weight'].sum()
    
    # Print results
    print("\n=== Model Comparison Results ===")
    print(comparison_df[['strategy', 'BIC', 'delta_BIC', 'BIC_weight']])
    
    # Visualize results
    # AIC comparison plot - commented out
    # plt.figure(figsize=(10, 6))
    # plt.barh(comparison_df['strategy'], comparison_df['delta_AIC'], color='skyblue')
    # plt.xlabel('Δ AIC (0 = best model)', fontsize=label_size)
    # plt.ylabel('Strategy', fontsize=label_size)
    # plt.title('Akaike Information Criterion', fontsize=titel_size)
    # plt.axvline(x=2, color='red', linestyle='--', alpha=0.7, label='Δ AIC = 2')
    # plt.axvline(x=10, color='orange', linestyle='--', alpha=0.7, label='Δ AIC = 10')
    # plt.xticks(fontsize=tick_size)
    # plt.yticks(fontsize=tick_size)
    # plt.legend(fontsize=tick_size-5)
    # plt.tight_layout()
    # # plt.savefig(os.path.join(path, 'aic_comparison.png'), dpi=300)
    # plt.show()
    
    # BIC comparison plot
    plt.figure(figsize=(10, 6))
    plt.barh(comparison_df['strategy'], comparison_df['delta_BIC'], color='lightgreen')
    plt.xlabel('Δ BIC (0 = best model)', fontsize=label_size)
    plt.ylabel('Strategy', fontsize=label_size)
    plt.title('Bayes Information Criterion', fontsize=titel_size)
    plt.axvline(x=2, color='red', linestyle='--', alpha=0.7, label='Δ BIC = 2')
    plt.axvline(x=10, color='orange', linestyle='--', alpha=0.7, label='Δ BIC = 10')
    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)
    plt.legend(fontsize=tick_size-5)
    plt.tight_layout()
    # plt.savefig(os.path.join(path, 'bic_comparison.png'), dpi=300)
    plt.show()
    
    # Model weights plot - BIC only
    plt.figure(figsize=(8, 6))
    
    plt.barh(comparison_df['strategy'], comparison_df['BIC_weight'], color='lightgreen', label='BIC Weights')
    
    plt.yticks(fontsize=tick_size)
    plt.xlabel('Model Weight', fontsize=label_size)
    plt.ylabel('Strategy', fontsize=label_size)
    plt.title('Model Weights (BIC)', fontsize=titel_size)
    plt.xticks(fontsize=tick_size)
    plt.legend(fontsize=tick_size-5)
    plt.tight_layout()
    # plt.savefig(os.path.join(path, 'model_weights.png'), dpi=300)
    plt.show()
else:
    print("No valid models were fitted. Cannot perform model comparison.")

# %% 3. Visualize interaction between strategies and agent type
"""=== 3. Visualize interaction between strategies and agent type ==="""
# =============================================================================
import seaborn as sns

# Only consider strategies that have agent interactions (exclude 'intercept' and 'inverse')
interaction_strategies = [s for s in strategies if s not in ['intercept', 'inverse']]

# For each strategy, extract the main effect and interaction coefficients for agent types
interaction_data = []

for strat in interaction_strategies:
    res = model_results.get(strat)
    if not res:
        continue
    params = res['result'].params
    # Find agent dummies (e.g., agent_allD, agent_rand)
    agent_cols = [col for col in params.index if col.startswith('agent_')]
    # Find interaction terms (e.g., X_agent_allD, X_agent_rand)
    interaction_cols = [col for col in params.index if col.startswith('X_agent_')]
    # Main effect (strategy effect for reference agent, usually allC)
    main_effect = params.get('X', np.nan)
    # For each agent type, get interaction effect
    for agent_col, inter_col in zip(agent_cols, interaction_cols):
        agent_type = agent_col.replace('agent_', '')
        # The effect for this agent is main_effect + interaction
        interaction_effect = main_effect + params.get(inter_col, 0)
        interaction_data.append({
            'strategy': strat,
            'agent_type': agent_type,
            'main_effect': main_effect,
            'interaction_effect': interaction_effect,
            'interaction_only': params.get(inter_col, 0)
        })
    # Also add the reference agent (allC) with just the main effect
    interaction_data.append({
        'strategy': strat,
        'agent_type': 'allC',
        'main_effect': main_effect,
        'interaction_effect': main_effect,
        'interaction_only': 0
    })

interaction_df = pd.DataFrame(interaction_data)

# Plot: Barplot of interaction_effect by strategy and agent_type
plt.figure(figsize=(14, 7))
sns.barplot(
    data=interaction_df,
    x='strategy', y='interaction_effect', hue='agent_type',
    palette='Set2'
)
plt.title('Strategy Effect on Foraging by Agent Type (Logit Coefficient)', fontsize=22)
plt.ylabel('Logit Coefficient (Strategy Effect)', fontsize=16)
plt.xlabel('Strategy', fontsize=16)
plt.xticks(rotation=45, ha='right', fontsize=13)
plt.yticks(fontsize=13)
plt.legend(title='Agent Type', fontsize=13, title_fontsize=14)
plt.tight_layout()
plt.show()

# Also: Lineplot for easier comparison
plt.figure(figsize=(14, 7))
sns.pointplot(
    data=interaction_df,
    x='strategy', y='interaction_effect', hue='agent_type',
    palette='Set2', dodge=0.3, markers='o', linestyles='-'
)
plt.title('Strategy Effect on Foraging by Agent Type (Logit Coefficient)', fontsize=22)
plt.ylabel('Logit Coefficient (Strategy Effect)', fontsize=16)
plt.xlabel('Strategy', fontsize=16)
plt.xticks(rotation=45, ha='right', fontsize=13)
plt.yticks(fontsize=13)
plt.legend(title='Agent Type', fontsize=13, title_fontsize=14)
plt.tight_layout()
plt.show()

# %% 4. Check Models' Similarities
"""=== Check model similarities ==="""
# ========================================================================
import seaborn as sns

# Sort strategies by LOO scores (higher ELPD_LOO is better)
sorted_strategies = sorted(model_results.keys(), 
                          key=lambda k: model_results[k]['bic'])
                          
# Get the top 4 strategies (first four items in sorted_strategies)
top_strategies = sorted_strategies[:-1]
print(f"Top strategies to analyze: {top_strategies}")

# Extract strategy predictions for these models
strategy_predictions = {}
for strategy in top_strategies:
    strategy_predictions[strategy] = model_results[strategy]['X']

# Create a DataFrame with predictions from each top strategy
predictions_df = pd.DataFrame({
    strategy: strategy_predictions[strategy] for strategy in top_strategies
})

# 1. Compute correlation matrix
correlation_matrix = predictions_df.corr()
print("\nCorrelation Matrix:")
print(correlation_matrix)

# 2. Compute shared variance (R²)
# This computes the proportion of variance shared between strategy predictions
r2_matrix = correlation_matrix ** 2
print("\nShared Variance Matrix (R²):")
print(r2_matrix)

# Visualize
# ----------------------------------------------------
# Create formatted versions with rounded numbers
corr_formatted = np.round(correlation_matrix.values, 4)
r2_formatted = np.round(r2_matrix.values, 4)

# 3. Visualize results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

# Correlation heatmap with improved annotations
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', 
            vmin=-1, vmax=1, ax=ax1, annot_kws={'size': tick_size-8})
ax1.set_title('Correlation Matrix', fontsize=titel_size)
ax1.set_yticklabels(ax1.get_yticklabels(), fontsize=tick_size-2, rotation=0)
ax1.set_xticklabels(ax1.get_xticklabels(), fontsize=tick_size-2, rotation=90)

# Shared variance heatmap with improved annotations
sns.heatmap(r2_matrix, annot=True, fmt=".2f", cmap='YlGnBu', 
            vmin=0, vmax=1, ax=ax2, annot_kws={'size': tick_size-8})
ax2.set_title('Shared Variance (R²)', fontsize=titel_size)
ax2.set_xticklabels(ax2.get_xticklabels(), fontsize=tick_size-2, rotation=90)
ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=tick_size-2, rotation=0)

plt.tight_layout(pad=3.0)
plt.show()

# Optional: Calculate mean absolute correlations to see overall distinctiveness
mean_abs_corr = np.abs(correlation_matrix.values[np.triu_indices_from(correlation_matrix, k=1)]).mean()
print(f"\nMean absolute correlation between strategies: {mean_abs_corr:.4f}")

# %%
