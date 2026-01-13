"""
Script to test Bayesian update of participants
for different strategy usage across trials.
"""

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
    optimizer = "fast_compile" if debug_mode else "fast_run"
    os.environ["PYTENSOR_FLAGS"] = f"floatX=float64,optimizer={optimizer},allow_gc=True,exception_verbosity=high"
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
    'optimal',  # Optimal policy
    'weather',  # Weather-based
    # 'energy',   # Energy-based
    # 'day',      # Day-based
    'tft',      # TFT
    'ws_ls',    # WSLS (Win Stay Lose Shift with RL reward structure)
    # 'inverse', # inverse strategy
    # 'flip_flop',# Flip-flop strategy 
    # 'all_c',    # Always cooperate
    # 'all_d',    # Always defect
    # 'autoreg',  # Gradual drift
    # 'rhythmic', # Rythmic strategy
    # 'undef',     # catch-all/undefined
    # 'gtft',     # GTFT
    # 'ntft',     # NTFT
    # 'grim',     # Grim trigger
    # 'soft_grim',# Soft Grim trigger
    # 'gradual',  # Gradual retaliation
]

# Get environment strategies
"""===  optimal policy (max sophistication), 
    weather based (forage in good weather), 
    energy based (forage in low energy) ==="""
dat_REV['optimal_move'] = dat_REV['OP_C']
allC_a['optimal_move'] = allC_a['OP_C']
allD_a['optimal_move'] = allD_a['OP_C']
rand_a['optimal_move'] = rand_a['OP_C']
dat_REV['weather_move'] = dat_REV['weather_type']
allC_a['weather_move'] = allC_a['weather_type']
allD_a['weather_move'] = allD_a['weather_type']
rand_a['weather_move'] = rand_a['OP_C']
dat_REV['energy_move'] = 1-np.array(dat_REV['current_energy_participant']-1).astype(int)
allC_a['energy_move'] = 1-np.array(allC_a['current_energy_participant']-1).astype(int)
allD_a['energy_move'] = 1-np.array(allD_a['current_energy_participant']-1).astype(int)
rand_a['energy_move'] = 1-np.array(rand_a['current_energy_participant']-1).astype(int)
# Add day-based strategy
dat_REV['day_move'] = np.array(dat_REV['current_day'], dtype=int) - 1#np.select([dat_REV['current_day'] == 1, dat_REV['current_day'] == 2], [1, 0.5], default=0)
allC_a['day_move'] = np.array(allC_a['current_day'], dtype=int) - 1#np.select([allC_a['current_day'] == 1, allC_a['current_day'] == 2], [1, 0.5], default=0)
allD_a['day_move'] = np.array(allD_a['current_day'], dtype=int) - 1#np.select([allD_a['current_day'] == 1, allD_a['current_day'] == 2], [1, 0.5], default=0)
rand_a['day_move'] = np.array(rand_a['current_day'], dtype=int) - 1#np.select([rand_a['current_day'] == 1, rand_a['current_day'] == 2], [1, 0.5], default=0)
dat_REV = dat_REV.sort_index()
allC_a = allC_a.sort_index()
allD_a = allD_a.sort_index()
rand_a = rand_a.sort_index()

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

                # WSLS: Stay if reward > 0 (win), shift if reward < 0 (lose)
                if reward > 0:  # Win or neutral outcome
                    ws_ls_move.append(responses[i-1])  # Stay with previous choice
                elif reward < 0:  # Lose outcome    
                    ws_ls_move.append(1 - responses[i-1])  # Shift from previous choice
                else:  # Neutral outcome
                    ws_ls_move.append(responses[i-1])  # Indifferent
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
all_subsect_data = {}

# Check if we need to modify the strategies list
if 'day' in strategies:
    # Find the index of 'day'
    day_idx = strategies.index('day')
    
    # Create a new strategies list replacing 'day' with day dummies (excluding day_1 as reference)
    new_strategies = strategies.copy()
    new_strategies[day_idx:day_idx+1] = ['day_1']
    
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
                    
                    # Drop both day_2 and day_1 from the dummy variables
                    columns_to_drop = []
                    if 'day_2' in day_dummies.columns:
                        columns_to_drop.append('day_2')
                    if 'day_1' in day_dummies.columns:
                        columns_to_drop.append('day_1')
                    
                    if columns_to_drop:
                        day_dummies = day_dummies.drop(columns_to_drop, axis=1)
                    
                    # Assign dummy values to strategy predictions
                    # Use only day_0 dummy for both strategies
                    if strat == 'day_1' and 'day_0' in day_dummies.columns:
                        strategy_predictions[:, i] = day_dummies['day_0'].values
                        print(strat)
                        print(day_dummies['day_0'].iloc[1:].values)
                        print('----------------------------------------')

                else:
                    # Regular strategy
                    col = f"{strat}_move"
                    if col in agent_data.columns:
                        strategy_predictions[:, i] = agent_data[col].values
                        print(col)
                        print(agent_data[col].iloc[1:].values)
                        print('----------------------------------------')
                    if col in agent_data.columns:
                        strategy_predictions[:, i] = agent_data[col].values
                        print(col)
                        print(agent_data[col].iloc[1:].values)
                        print('----------------------------------------')
            
            subject_dREV[agent] = agent_data.iloc[1:].reset_index(drop=True)
            observed_dict[agent] = responses[1:]
            strat_preds_dict[agent] = strategy_predictions[1:]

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
                elif min_val == 0 and max_val == 1 or strat == 'tft' or strat == 'gradual' or strat == 'autoreg' or strat == 'undef' or strat == 'intercept':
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
            strat_preds_dict_norm[agent] = normalized_preds[1:]
            
    all_subsect_data['sbj_'+str(subject_id)] = {
        'data_dict': subject_dREV,
        'observed_dict': observed_dict,
        'strat_preds_dict': strat_preds_dict,
        'strat_preds_dict_norm': strat_preds_dict_norm
    }

# Concatenate each subject_dREV and strat_preds_dict per sbj_nr in all_subsect_data along axis 1
concatenated_subjects = []

for subject_id, subject_data in all_subsect_data.items():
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
        ("energy_move", "strategy prediction"),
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
    'all_subsect_data': all_subsect_data,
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
    if subject_key in all_subsect_data:
        if len(all_subsect_data[subject_key]['observed_dict']) > 0:
            valid_subjects.append(subject_id)

print(f"Found {len(valid_subjects)} valid subjects with complete data")
print(f"Valid subjects' ID: {valid_subjects}")

# %% 1. Load Preprocessed Pickled Data
"""=== 1. Import pickled data ==="""
# ========================================================================
import pickle

# valid_subjects = [4,  6,  8,  9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 23, 25, 31, 33,
#                 34, 37, 39, 42, 43, 44, 49, 52, 54, 58, 60]

# Define the pickle file path
pickle_file_path = os.path.join(path, "dat_PREP.pkl")
print(f"Loading preprocessed data from {pickle_file_path}")

try:
    # Load the exported data
    with open(pickle_file_path, 'rb') as f:
        data = pickle.load(f)
    
    # Extract all variables
    strategies = data['strategies']
    subject_ids = data['subject_ids']
    all_subsect_data = data['all_subsect_data']
    strat_models_df = data['strat_models_df']
    strat_preds_dict = data['strat_preds_dict']
    strat_preds_dict_norm = data['strat_preds_dict_norm']
    dat_REV = data['dat_REV']
    allC_a = data['allC_a']
    allD_a = data['allD_a']
    rand_a = data['rand_a']
    
    # Verify data loading
    print(f"Data loaded successfully:")
    print(f"- Found {len(strategies)} strategies")
    print(f"- Found {len(subject_ids)} subjects")
    print(f"- Found {len(all_subsect_data)} subject data entries")
except FileNotFoundError:
    print(f"Error: Could not find data file at {pickle_file_path}")
    raise
except Exception as e:
    print(f"Error loading data: {e}")
    raise

"""=== 1.5 Crop data to minimum trial count across subjects ==="""
# ========================================================================
# Find minimum trial count for each agent type across all subjects
min_trials_per_agent = {}

for agent_type in ['allC', 'allD', 'rand']:
    trial_counts = []
    
    # Get trial count for each subject for this agent type
    for subject_id in valid_subjects:
        subject_key = f'sbj_{subject_id}'
        if subject_key in all_subsect_data and agent_type in all_subsect_data[subject_key]['observed_dict']:
            trial_counts.append(len(all_subsect_data[subject_key]['observed_dict'][agent_type]))
    
    # Only set a minimum if there's data for this agent type
    if trial_counts:
        min_trials_per_agent[agent_type] = min(trial_counts)
        print(f"Minimum trial count for {agent_type}: {min_trials_per_agent[agent_type]}")

# Find the global minimum trial count across all agent types
if min_trials_per_agent:
    global_min_trials = min(min_trials_per_agent.values())
    print(f"Global minimum trial count across all agent types: {global_min_trials}")
else:
    print("No minimum trial counts available")
    global_min_trials = None

# Crop data for all subjects to the global minimum trial count
for subject_id in valid_subjects:
    subject_key = f'sbj_{subject_id}'
    subject_data = all_subsect_data[subject_key]
    
    for agent_type in list(subject_data['observed_dict'].keys()):
        if global_min_trials is not None:
            # Crop data to global minimum trial count
            if len(subject_data['observed_dict'][agent_type]) > global_min_trials:
                print(f"Cropping subject {subject_id}, agent {agent_type} from {len(subject_data['observed_dict'][agent_type])} to {global_min_trials} trials")
                
                # Crop observed choices
                subject_data['observed_dict'][agent_type] = subject_data['observed_dict'][agent_type][:global_min_trials]
                
                # Crop strategy predictions
                subject_data['strat_preds_dict'][agent_type] = subject_data['strat_preds_dict'][agent_type][:global_min_trials]
                subject_data['strat_preds_dict_norm'][agent_type] = subject_data['strat_preds_dict_norm'][agent_type][:global_min_trials]
                
                # If raw data dictionary exists and has this agent type
                if agent_type in subject_data['data_dict']:
                    # Assume the data_dict contains DataFrame objects
                    subject_data['data_dict'][agent_type] = subject_data['data_dict'][agent_type].iloc[:global_min_trials]

print("All subject data cropped to global minimum trial count across all agent types")

# %% 2.1 Bayesian Strategy Model
"""=== 2.1 Simple Bayesian model ===
    - Define the model
    - Fit the model
    - Save the model"""
# =============================================================================
import numpy as np
from scipy.special import softmax
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy

beta =  1.0  # Inverse temperature parameter for choice model

def calculate_choice_probability(strategy_value, beta=beta):
    """
    Convert strategy prediction to choice probability using softmax.
    
    Args:
        strategy_value: Value between 0 and 1 representing strategy prediction
        beta: Inverse temperature parameter controlling decision noise
        
    Returns:
        probability of choosing 1 (forage/cooperate)
    """
    logits = np.array([beta * (1 - strategy_value), beta * strategy_value])
    probs = softmax(logits)
    return probs[1]  # Return probability of choosing 1

def calculate_choice_likelihood(strategy_value, choice, beta=beta):
    """
    Calculate likelihood of observed choice given strategy prediction.
    
    Args:
        strategy_value: Value between 0 and 1 representing strategy prediction
        choice: Observed choice (0 or 1)
        beta: Inverse temperature parameter controlling decision noise
        
    Returns:
        Likelihood of the observed choice given the strategy
    """
    p_choose_1 = calculate_choice_probability(strategy_value, beta)
    
    # Return likelihood of observed choice
    if choice == 1:
        return p_choose_1
    else:  # choice == 0
        return 1 - p_choose_1

def bayesian_strategy_update(subject_data, beta=beta, prior_type='uniform'):
    """
    Perform Bayesian updating of strategy beliefs trial by trial.
    
    Args:
        subject_data: Dictionary with subject data from all_subsect_data
        beta: Inverse temperature parameter for choice model
        prior_type: Type of prior to use ('uniform' or 'custom')
        
    Returns:
        DataFrame with posterior probabilities for each strategy over trials
    """
    results = {}
    
    for agent_type, agent_choices in subject_data['observed_dict'].items():
        # Get strategy predictions for this agent type
        strategy_preds = subject_data['strat_preds_dict'][agent_type]
        
        # Get strategy names
        strategy_names = strategies
        n_strategies = len(strategy_names)
        n_trials = len(agent_choices)
        
        # Initialize priors
        if prior_type == 'uniform':
            priors = np.ones(n_strategies) / n_strategies
        else:
            # Custom prior if needed
            priors = np.ones(n_strategies) / n_strategies  # Default to uniform
        
        # Arrays to store results
        posteriors = np.zeros((n_trials + 1, n_strategies))
        likelihoods = np.zeros((n_trials, n_strategies))
        
        # Set initial beliefs to prior
        posteriors[0] = priors
        
        # For each trial
        for t in range(n_trials):
            choice = agent_choices[t]
            
            # Calculate likelihood of the observed choice given each strategy
            for s, strategy in enumerate(strategy_names):
                strategy_value = strategy_preds[t, s]
                likelihoods[t, s] = calculate_choice_likelihood(strategy_value, choice, beta)
            
            # Bayesian updating: P(strategy|choice) ∝ P(choice|strategy) × P(strategy)
            unnormalized_posterior = likelihoods[t] * posteriors[t]
            # Normalize to get proper probability distribution
            posteriors[t+1] = unnormalized_posterior / np.sum(unnormalized_posterior)
            
        # Store results for this agent type
        results[agent_type] = {
            'posteriors': posteriors,
            'likelihoods': likelihoods,
            'choices': agent_choices
        }
    
    return results

# Dictionary to store results for all subjects
bayesian_results = {}

# Process each valid subject
for subject_id in valid_subjects:
    subject_key = f'sbj_{subject_id}'
    subject_data = all_subsect_data[subject_key]
    
    # Run Bayesian updating for this subject
    bayesian_results[subject_key] = bayesian_strategy_update(subject_data)
    
    print(f"Completed Bayesian updating for subject {subject_id}")

# Create summary dataframe for visualization
summary_data = []
for subject_id in valid_subjects:
    subject_key = f'sbj_{subject_id}'
    subject_results = bayesian_results[subject_key]
    
    for agent_type, agent_results in subject_results.items():
        posteriors = agent_results['posteriors']
        
        for t in range(posteriors.shape[0]):
            for s, strategy in enumerate(strategies):
                summary_data.append({
                    'subject': subject_id,
                    'agent_type': agent_type,
                    'trial': t,
                    'strategy': strategy,
                    'probability': posteriors[t, s]
                })

summary_df = pd.DataFrame(summary_data)

# Save results
# summary_df.to_csv(os.path.join(path, "bayesian_strategy_beliefs.csv"), index=False)
# print(f"Saved Bayesian strategy beliefs to {os.path.join(path, 'bayesian_strategy_beliefs.csv')}")

# Plot example results for visualization
def plot_strategy_beliefs(subject_id, agent_type='rand'):
    """Plot the evolution of strategy beliefs over trials for a specific subject and agent type"""
    subject_key = f'sbj_{subject_id}'
    if subject_key not in bayesian_results:
        print(f"No results for subject {subject_id}")
        return
    
    if agent_type not in bayesian_results[subject_key]:
        print(f"No results for agent {agent_type} in subject {subject_id}")
        return
    
    posteriors = bayesian_results[subject_key][agent_type]['posteriors']
    choices = bayesian_results[subject_key][agent_type]['choices']
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [3, 1]})
    
    # Plot strategy beliefs
    for s, strategy in enumerate(strategies):
        ax1.plot(range(posteriors.shape[0]), posteriors[:, s], label=strategy)
    
    ax1.set_xlabel('Trial')
    ax1.set_ylabel('P(Strategy)')
    ax1.set_title(f'Subject {subject_id} - Agent {agent_type}: Strategy Belief Evolution')
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Plot choices underneath
    ax2.scatter(range(len(choices)), choices, color='black', alpha=0.7)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Not Forage', 'Forage'])
    ax2.set_xlabel('Trial')
    ax2.set_ylabel('Choice')
    
    plt.tight_layout()
    # plt.savefig(os.path.join(path, f"subject_{subject_id}_agent_{agent_type}_strategy_beliefs.png"))
    plt.show()
    plt.close()

# Plot for each subject, one agent type for now
for subject_id in valid_subjects:  # First 5 subjects as examples
    plot_strategy_beliefs(subject_id, 'allC')
    plot_strategy_beliefs(subject_id, 'allD')
    plot_strategy_beliefs(subject_id, 'rand')

print("Generated example plots for strategy beliefs over time")

# Additional analysis: Calculate entropy of beliefs over time
# Lower entropy means more certainty about which strategy is being used
entropy_data = []
for subject_id in valid_subjects:
    subject_key = f'sbj_{subject_id}'
    subject_results = bayesian_results[subject_key]
    
    for agent_type, agent_results in subject_results.items():
        posteriors = agent_results['posteriors']
        
        # Calculate entropy of belief distribution at each trial
        beliefs_entropy = np.array([entropy(posteriors[t]) for t in range(posteriors.shape[0])])
        
        # Store in data frame
        for t in range(beliefs_entropy.shape[0]):
            entropy_data.append({
                'subject': subject_id,
                'agent_type': agent_type,
                'trial': t,
                'entropy': beliefs_entropy[t]
            })

entropy_df = pd.DataFrame(entropy_data)
# entropy_df.to_csv(os.path.join(path, "bayesian_beliefs_entropy.csv"), index=False)
# print(f"Saved entropy of Bayesian beliefs to {os.path.join(path, 'bayesian_beliefs_entropy.csv')}")

# %% 2.2 Memory-Weighted Bayesian Strategy Model
"""=== 2.2 Use memory weight to separate similar strategy predictions ==="""
# =============================================================================
import numpy as np
from scipy.special import softmax
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy
import os
import sys

# Define the memory parameters for different strategies
strategy_memory_params = {
    'tft': {'decay': 0.7, 'window': 1},      # TFT heavily weights recent opponent move
    'ws_ls': {'decay': 0.7, 'window': 1},    # WSLS focuses on very recent outcomes
    'optimal': {'decay': 0.7, 'window': 1},  # Optimal policy has longer memory
    'energy': {'decay': 0.7, 'window': 1},   # Environmental strategies have medium memory
    'weather': {'decay': 0.7, 'window': 1},  # Weather-based strategy
    'day_1': {'decay': 0.7, 'window': 1},    # Day 1 strategy
    'day_2': {'decay': 0.7, 'window': 1},    # Day 2 strategy  
    'flip_flop': {'decay': 0.7, 'window': 1} # Flip-flop has shortest memory
}

# Default parameters
default_memory_params = {'decay': 0.7, 'window': 1}
beta = 5.0  # Inverse temperature parameter for choice model

def calculate_choice_probability(strategy_value, beta=beta):
    """
    Convert strategy prediction to choice probability using softmax.
    
    Args:
        strategy_value: Value between 0 and 1 representing strategy prediction
        beta: Inverse temperature parameter controlling decision noise
        
    Returns:
        probability of choosing 1 (forage/cooperate)
    """
    logits = np.array([beta * (1 - strategy_value), beta * strategy_value])
    probs = softmax(logits)
    return probs[1]  # Return probability of choosing 1

def calculate_choice_likelihood(strategy_value, choice, beta=beta):
    """
    Calculate likelihood of observed choice given strategy prediction.
    
    Args:
        strategy_value: Value between 0 and 1 representing strategy prediction
        choice: Observed choice (0 or 1)
        beta: Inverse temperature parameter controlling decision noise
        
    Returns:
        Likelihood of the observed choice given the strategy
    """
    p_choose_1 = calculate_choice_probability(strategy_value, beta)
    
    # Return likelihood of observed choice
    if choice == 1:
        return p_choose_1
    else:  # choice == 0
        return 1 - p_choose_1

def calculate_memory_weighted_likelihood(strategy_values, choices, trial_idx, strategy, 
                                         memory_params=None, beta=beta):
    """
    Calculate likelihood that incorporates memory of recent trials.
    
    Args:
        strategy_values: Array of strategy predictions for all trials
        choices: Array of observed choices for all trials
        trial_idx: Current trial index
        strategy: Strategy name for strategy-specific memory parameters
        memory_params: Dictionary with decay factor and window size (optional)
        beta: Inverse temperature parameter
        
    Returns:
        Memory-weighted likelihood of the observed choice given the strategy
    """
    # Get memory parameters for this strategy
    if memory_params is None:
        params = strategy_memory_params.get(strategy, default_memory_params)
    else:
        params = memory_params
    
    decay = params['decay']
    window = params['window']
    
    # Get current likelihood (standard way)
    current_likelihood = calculate_choice_likelihood(
        strategy_values[trial_idx], choices[trial_idx], beta)
    
    # If we're at the first trial, just return standard likelihood
    if trial_idx == 0:
        return current_likelihood
    
    # Look back at previous trials within window
    lookback = min(window, trial_idx)
    
    # Initialize with current likelihood
    weighted_likelihood = current_likelihood
    
    # Add weighted contribution from previous trials
    total_weight = 1.0  # Start with weight of current trial
    
    for i in range(1, lookback + 1):
        prev_idx = trial_idx - i
        prev_likelihood = calculate_choice_likelihood(
            strategy_values[prev_idx], choices[prev_idx], beta)
        
        # Apply decay factor based on distance
        weight = decay ** i
        weighted_likelihood += weight * prev_likelihood
        total_weight += weight
    
    # Normalize by total weight
    return weighted_likelihood / total_weight

def bayesian_strategy_update_with_memory(subject_data, strategies, beta=beta, prior_type='uniform'):
    """
    Perform Bayesian updating with memory-weighted likelihoods.
    
    Args:
        subject_data: Dictionary with subject data from all_subsect_data
        strategies: List of strategy names
        beta: Inverse temperature parameter for choice model
        prior_type: Type of prior to use ('uniform' or 'custom')
        
    Returns:
        Dictionary with posterior probabilities for each strategy over trials
    """
    results = {}
    
    for agent_type, agent_choices in subject_data['observed_dict'].items():
        # Get strategy predictions for this agent type
        strategy_preds = subject_data['strat_preds_dict'][agent_type]
        
        n_strategies = len(strategies)
        n_trials = len(agent_choices)
        
        # Initialize priors
        if prior_type == 'uniform':
            priors = np.ones(n_strategies) / n_strategies
        else:
            # Custom prior if needed
            priors = np.ones(n_strategies) / n_strategies  # Default to uniform
        
        # Arrays to store results
        posteriors = np.zeros((n_trials + 1, n_strategies))
        likelihoods = np.zeros((n_trials, n_strategies))
        
        # Set initial beliefs to prior
        posteriors[0] = priors
        
        # For each trial
        for t in range(n_trials):
            # Calculate memory-weighted likelihood for each strategy
            for s, strategy in enumerate(strategies):
                strategy_values = strategy_preds[:, s]
                likelihoods[t, s] = calculate_memory_weighted_likelihood(
                    strategy_values, agent_choices, t, strategy, beta=beta
                )
            
            # Bayesian updating: P(strategy|choice) ∝ P(choice|strategy) × P(strategy)
            unnormalized_posterior = likelihoods[t] * posteriors[t]
            # Normalize to get proper probability distribution
            posteriors[t+1] = unnormalized_posterior / np.sum(unnormalized_posterior)
            
        # Store results for this agent type
        results[agent_type] = {
            'posteriors': posteriors,
            'likelihoods': likelihoods,
            'choices': agent_choices
        }
    
    return results

def run_memory_weighted_bayesian_analysis(all_subsect_data, valid_subjects, strategies, beta=5.0):
    """
    Run the memory-weighted Bayesian strategy analysis for all subjects.
    
    Args:
        all_subsect_data: Dictionary with subject data
        valid_subjects: List of valid subject IDs
        strategies: List of strategy names
        beta: Inverse temperature parameter for choice model
        
    Returns:
        Dictionary with Bayesian results for all subjects
    """
    # Dictionary to store results for all subjects
    bayesian_results = {}
    
    # Process each valid subject
    for subject_id in valid_subjects:
        subject_key = f'sbj_{subject_id}'
        subject_data = all_subsect_data[subject_key]
        
        # Run Bayesian updating with memory weighting for this subject
        bayesian_results[subject_key] = bayesian_strategy_update_with_memory(
            subject_data, strategies, beta=beta)
        
        print(f"Completed memory-weighted Bayesian updating for subject {subject_id}")
    
    return bayesian_results

def compare_standard_vs_memory_weighted(subject_id, agent_type, standard_results, memory_weighted_results, strategies):
    """
    Compare standard Bayesian updating with memory-weighted updating.
    
    Args:
        subject_id: Subject ID to analyze
        agent_type: Agent type to analyze
        standard_results: Dictionary with standard Bayesian results
        memory_weighted_results: Dictionary with memory-weighted Bayesian results
        strategies: List of strategy names
    """
    subject_key = f'sbj_{subject_id}'
    
    if subject_key not in standard_results or subject_key not in memory_weighted_results:
        print(f"No results for subject {subject_id}")
        return
    
    if agent_type not in standard_results[subject_key] or agent_type not in memory_weighted_results[subject_key]:
        print(f"No results for agent {agent_type} in subject {subject_id}")
        return
    
    std_posteriors = standard_results[subject_key][agent_type]['posteriors']
    mem_posteriors = memory_weighted_results[subject_key][agent_type]['posteriors']
    choices = standard_results[subject_key][agent_type]['choices']
    
    # Find indices of TFT and WSLS in strategies list
    tft_idx = strategies.index('tft') if 'tft' in strategies else None
    wsls_idx = strategies.index('ws_ls') if 'ws_ls' in strategies else None
    
    if tft_idx is not None and wsls_idx is not None:
        # Create figure with multiple subplots
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={'height_ratios': [3, 3, 1]})
        
        # 1. Plot standard Bayesian updating
        for s, strategy in enumerate(strategies):
            axes[0].plot(range(std_posteriors.shape[0]), std_posteriors[:, s], label=strategy)
        
        axes[0].set_xlabel('Trial')
        axes[0].set_ylabel('P(Strategy)')
        axes[0].set_title(f'Subject {subject_id} - Agent {agent_type}: Standard Bayesian Updating')
        axes[0].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        axes[0].grid(True, linestyle='--', alpha=0.7)
        
        # 2. Plot memory-weighted Bayesian updating
        for s, strategy in enumerate(strategies):
            axes[1].plot(range(mem_posteriors.shape[0]), mem_posteriors[:, s], label=strategy)
        
        axes[1].set_xlabel('Trial')
        axes[1].set_ylabel('P(Strategy)')
        axes[1].set_title(f'Subject {subject_id} - Agent {agent_type}: Memory-Weighted Bayesian Updating')
        axes[1].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        axes[1].grid(True, linestyle='--', alpha=0.7)
        
        # 3. Plot TFT vs WSLS difference
        tft_vs_wsls_std = std_posteriors[:, tft_idx] - std_posteriors[:, wsls_idx]
        tft_vs_wsls_mem = mem_posteriors[:, tft_idx] - mem_posteriors[:, wsls_idx]
        
        axes[2].plot(range(len(tft_vs_wsls_std)), tft_vs_wsls_std, 'b-', label='Standard (TFT - WSLS)')
        axes[2].plot(range(len(tft_vs_wsls_mem)), tft_vs_wsls_mem, 'r-', label='Memory-Weighted (TFT - WSLS)')
        axes[2].axhline(y=0, color='gray', linestyle='--')
        
        axes[2].set_xlabel('Trial')
        axes[2].set_ylabel('TFT - WSLS Difference')
        axes[2].legend(loc='upper right')
        axes[2].grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print(f"\nSubject {subject_id} - Agent {agent_type} - Strategy Differentiation:")
        print(f"{'Trial':<8} {'Std TFT':<10} {'Std WSLS':<10} {'Std Diff':<10} {'Mem TFT':<10} {'Mem WSLS':<10} {'Mem Diff':<10}")
        print("-" * 70)
        
        for t in range(0, len(tft_vs_wsls_std), max(1, len(tft_vs_wsls_std) // 10)):
            std_tft = std_posteriors[t, tft_idx]
            std_wsls = std_posteriors[t, wsls_idx]
            std_diff = tft_vs_wsls_std[t]
            
            mem_tft = mem_posteriors[t, tft_idx]
            mem_wsls = mem_posteriors[t, wsls_idx]
            mem_diff = tft_vs_wsls_mem[t]
            
            print(f"{t:<8} {std_tft:.4f}   {std_wsls:.4f}   {std_diff:.4f}    {mem_tft:.4f}   {mem_wsls:.4f}   {mem_diff:.4f}")
        
        # Print final values
        t = len(tft_vs_wsls_std) - 1
        std_tft = std_posteriors[t, tft_idx]
        std_wsls = std_posteriors[t, wsls_idx]
        std_diff = tft_vs_wsls_std[t]
        
        mem_tft = mem_posteriors[t, tft_idx]
        mem_wsls = mem_posteriors[t, wsls_idx]
        mem_diff = tft_vs_wsls_mem[t]
        
        print(f"{t:<8} {std_tft:.4f}   {std_wsls:.4f}   {std_diff:.4f}    {mem_tft:.4f}   {mem_wsls:.4f}   {mem_diff:.4f}")

def plot_diagnostic_trials(subject_id, agent_type, bayesian_results, all_subsect_data, strategies):
    """
    Plot diagnostic trials where TFT and WSLS make different predictions.
    
    Args:
        subject_id: Subject ID to analyze
        agent_type: Agent type to analyze
        bayesian_results: Dictionary with Bayesian results
        all_subsect_data: Dictionary with subject data
        strategies: List of strategy names
    """
    subject_key = f'sbj_{subject_id}'
    
    if subject_key not in bayesian_results or agent_type not in bayesian_results[subject_key]:
        print(f"No results for subject {subject_id} and agent {agent_type}")
        return
    
    if subject_key not in all_subsect_data or agent_type not in all_subsect_data[subject_key]['strat_preds_dict']:
        print(f"No strategy predictions for subject {subject_id} and agent {agent_type}")
        return
    
    # Get strategy predictions and observed choices
    strat_preds = all_subsect_data[subject_key]['strat_preds_dict'][agent_type]
    responses = all_subsect_data[subject_key]['observed_dict'][agent_type]
    
    # Find indices of TFT and WSLS in strategies
    tft_idx = strategies.index('tft') if 'tft' in strategies else None
    wsls_idx = strategies.index('ws_ls') if 'ws_ls' in strategies else None
    
    if tft_idx is None or wsls_idx is None:
        print("TFT or WSLS strategy not found")
        return
    
    # Get TFT and WSLS predictions
    tft_preds = strat_preds[:, tft_idx]
    wsls_preds = strat_preds[:, wsls_idx]
    
    # Find diagnostic trials where predictions differ
    diagnostic_trials = []
    for i in range(len(tft_preds)):
        if abs(tft_preds[i] - wsls_preds[i]) > 0.2:  # Threshold for meaningful difference
            diagnostic_trials.append(i)
    
    if not diagnostic_trials:
        print("No diagnostic trials found with significant TFT vs WSLS differences")
        return
    
    # Plot diagnostic trials
    plt.figure(figsize=(14, 8))
    
    plt.plot([t for t in diagnostic_trials], [tft_preds[t] for t in diagnostic_trials], 
             'bo-', label='TFT prediction', markersize=8)
    plt.plot([t for t in diagnostic_trials], [wsls_preds[t] for t in diagnostic_trials], 
             'rs-', label='WSLS prediction', markersize=8)
    plt.plot([t for t in diagnostic_trials], [responses[t] for t in diagnostic_trials], 
             'gx-', label='Actual choice', markersize=10)
    
    plt.xlabel('Trial Number', fontsize=12)
    plt.ylabel('Action/Prediction Value (1=Cooperate/Forage, 0=Defect/Not Forage)', fontsize=12)
    plt.title(f'Subject {subject_id}, Agent {agent_type}: Diagnostic Trials Where TFT and WSLS Differ', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    
    # Add posterior probabilities as annotations
    posteriors = bayesian_results[subject_key][agent_type]['posteriors']
    
    for i, t in enumerate(diagnostic_trials):
        tft_prob = posteriors[t+1, tft_idx]  # t+1 because posteriors includes prior at index 0
        wsls_prob = posteriors[t+1, wsls_idx]
        
        plt.text(t, 1.05, f"TFT: {tft_prob:.2f}\nWSLS: {wsls_prob:.2f}", 
                 fontsize=8, ha='center', va='bottom',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    # Print summary of diagnostic trials
    print(f"\nDiagnostic Trials Summary for Subject {subject_id}, Agent {agent_type}:")
    print(f"{'Trial':<8} {'TFT':<10} {'WSLS':<10} {'Diff':<10} {'Choice':<10} {'TFT Prob':<10} {'WSLS Prob':<10}")
    print("-" * 70)
    
    for t in diagnostic_trials:
        tft_pred = tft_preds[t]
        wsls_pred = wsls_preds[t]
        diff = tft_pred - wsls_pred
        choice = responses[t]
        tft_prob = posteriors[t+1, tft_idx]
        wsls_prob = posteriors[t+1, wsls_idx]
        
        print(f"{t:<8} {tft_pred:.4f}   {wsls_pred:.4f}   {diff:.4f}    {choice:<10} {tft_prob:.4f}    {wsls_prob:.4f}")

if __name__ == "__main__":
    # This code assumes all_subsect_data, valid_subjects, and strategies are already loaded
    # You'll need to run your data loading code before this
    
    print("\n=== Running Memory-Weighted Bayesian Model ===")
    
    # Standard Bayesian updating (as in original code)
    standard_results = {}
    for subject_id in valid_subjects:
        subject_key = f'sbj_{subject_id}'
        subject_data = all_subsect_data[subject_key]
        standard_results[subject_key] = bayesian_strategy_update(subject_data, beta=beta)
        print(f"Completed standard Bayesian updating for subject {subject_id}")
    
    # Memory-weighted Bayesian updating
    memory_weighted_results = run_memory_weighted_bayesian_analysis(
        all_subsect_data, valid_subjects, strategies, beta=beta
    )
    
    # Compare results for a specific subject
    for subject_id in valid_subjects:
        for agent_type in ['allC', 'allD', 'rand']:
            if (f'sbj_{subject_id}' in standard_results and 
                agent_type in standard_results[f'sbj_{subject_id}']):
                
                compare_standard_vs_memory_weighted(
                    subject_id, agent_type, standard_results, 
                    memory_weighted_results, strategies
                )
                
                plot_diagnostic_trials(
                    subject_id, agent_type, memory_weighted_results, 
                    all_subsect_data, strategies
                )
    
    # Create summary dataframe for visualization
    summary_data = []
    for subject_id in valid_subjects:
        subject_key = f'sbj_{subject_id}'
        subject_results = memory_weighted_results[subject_key]
        
        for agent_type, agent_results in subject_results.items():
            posteriors = agent_results['posteriors']
            
            for t in range(posteriors.shape[0]):
                for s, strategy in enumerate(strategies):
                    summary_data.append({
                        'subject': subject_id,
                        'agent_type': agent_type,
                        'trial': t,
                        'strategy': strategy,
                        'probability': posteriors[t, s]
                    })
    
    memory_weighted_df = pd.DataFrame(summary_data)
    
    # Save results
    # memory_weighted_df.to_csv("memory_weighted_strategy_beliefs.csv", index=False)
    print("Completed memory-weighted Bayesian analysis")

# %% 2.3 Model Comparison
"""=== 2.3 Compare standard vs memory-weighted Bayesian models ===
    - Use BIC or AIC for model comparison
    - Plot results for visual comparison"""
# =============================================================================
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon
from tabulate import tabulate

def calculate_total_log_likelihood(subject_data, model_predictions, beta=5.0):
    """
    Calculate the total log likelihood of the data given model predictions.
    
    Args:
        subject_data: Dictionary with subject data
        model_predictions: Dictionary with model posteriors and likelihoods
        beta: Inverse temperature parameter
        
    Returns:
        Total log likelihood
    """
    total_log_lik = 0
    n_observations = 0
    
    for agent_type, agent_results in model_predictions.items():
        # Get likelihoods for each trial
        likelihoods = agent_results['likelihoods']
        
        # Sum log likelihoods across all trials and strategies
        # For each trial, we take the maximum likelihood across strategies
        # This represents the likelihood of the best-fitting strategy at each point
        for t in range(likelihoods.shape[0]):
            max_lik = np.max(likelihoods[t])
            total_log_lik += np.log(max_lik) if max_lik > 0 else -100  # Prevent log(0)
            n_observations += 1
    
    return total_log_lik, n_observations

def count_parameters(model_name, strategies):
    """
    Count the number of parameters in each model.
    
    Args:
        model_name: 'standard' or 'memory_weighted'
        strategies: List of strategy names
        
    Returns:
        Number of parameters
    """
    # Base parameters (beta inverse temperature)
    base_params = 1
    
    if model_name == 'standard':
        # Standard model only has the base parameters
        return base_params
        
    elif model_name == 'memory_weighted':
        # Memory-weighted model has additional parameters for each strategy:
        # - decay factor
        # - window size
        memory_params_per_strategy = 2
        return base_params + (len(strategies) * memory_params_per_strategy)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")

def calculate_information_criteria(log_likelihood, n_params, n_observations):
    """
    Calculate AIC and BIC from log likelihood.
    
    Args:
        log_likelihood: Total log likelihood of the model
        n_params: Number of parameters in the model
        n_observations: Number of observations used
        
    Returns:
        Dictionary with AIC and BIC values
    """
    # AIC = -2 * log-likelihood + 2 * number of parameters
    aic = -2 * log_likelihood + 2 * n_params
    
    # BIC = -2 * log-likelihood + log(n) * number of parameters
    bic = -2 * log_likelihood + np.log(n_observations) * n_params
    
    return {
        'AIC': aic,
        'BIC': bic,
        'log_likelihood': log_likelihood,
        'n_params': n_params,
        'n_observations': n_observations
    }

def compare_models(all_subsect_data, valid_subjects, strategies):
    """
    Compare standard and memory-weighted Bayesian models using information criteria.
    
    Args:
        all_subsect_data: Dictionary with subject data
        valid_subjects: List of valid subject IDs
        strategies: List of strategy names
        
    Returns:
        DataFrame with model comparison results
    """
    results = []
    
    # Configure models to use the same beta parameter
    beta = 5.0
    
    # Process each subject
    for subject_id in valid_subjects:
        subject_key = f'sbj_{subject_id}'
        subject_data = all_subsect_data[subject_key]
        
        print(f"Comparing models for subject {subject_id}...")
        
        # Run standard Bayesian updating
        standard_results = bayesian_strategy_update(subject_data, beta=beta)
        
        # Run memory-weighted Bayesian updating
        memory_results = bayesian_strategy_update_with_memory(subject_data, strategies, beta=beta)
        
        # Calculate log likelihood for standard model
        std_log_lik, n_obs_std = calculate_total_log_likelihood(subject_data, standard_results, beta)
        
        # Calculate log likelihood for memory-weighted model
        mem_log_lik, n_obs_mem = calculate_total_log_likelihood(subject_data, memory_results, beta)
        
        # Ensure same number of observations used
        assert n_obs_std == n_obs_mem, f"Different number of observations: {n_obs_std} vs {n_obs_mem}"
        n_observations = n_obs_std
        
        # Count parameters for each model
        std_params = count_parameters('standard', strategies)
        mem_params = count_parameters('memory_weighted', strategies)
        
        # Calculate information criteria
        std_ic = calculate_information_criteria(std_log_lik, std_params, n_observations)
        mem_ic = calculate_information_criteria(mem_log_lik, mem_params, n_observations)
        
        # Determine which model is preferred
        aic_preferred = 'standard' if std_ic['AIC'] < mem_ic['AIC'] else 'memory_weighted'
        bic_preferred = 'standard' if std_ic['BIC'] < mem_ic['BIC'] else 'memory_weighted'
        
        # Calculate differences
        aic_diff = std_ic['AIC'] - mem_ic['AIC']
        bic_diff = std_ic['BIC'] - mem_ic['BIC']
        
        # Interpret evidence strength based on differences
        # Rough guidelines: |diff| 0-2: weak, 2-6: moderate, 6-10: strong, >10: very strong
        aic_evidence = 'weak' if abs(aic_diff) < 2 else 'moderate' if abs(aic_diff) < 6 else 'strong' if abs(aic_diff) < 10 else 'very strong'
        bic_evidence = 'weak' if abs(bic_diff) < 2 else 'moderate' if abs(bic_diff) < 6 else 'strong' if abs(bic_diff) < 10 else 'very strong'
        
        # Store results
        results.append({
            'subject': subject_id,
            'std_log_lik': std_log_lik,
            'mem_log_lik': mem_log_lik,
            'std_params': std_params,
            'mem_params': mem_params,
            'n_observations': n_observations,
            'std_AIC': std_ic['AIC'],
            'mem_AIC': mem_ic['AIC'],
            'std_BIC': std_ic['BIC'],
            'mem_BIC': mem_ic['BIC'],
            'AIC_preferred': aic_preferred,
            'BIC_preferred': bic_preferred,
            'AIC_diff': aic_diff,  # Positive means memory-weighted is better
            'BIC_diff': bic_diff,  # Positive means memory-weighted is better
            'AIC_evidence': aic_evidence,
            'BIC_evidence': bic_evidence
        })
    
    # Convert to DataFrame
    return pd.DataFrame(results)

def visualize_model_comparison(comparison_df, output_dir=None):
    """
    Visualize model comparison results.
    
    Args:
        comparison_df: DataFrame with model comparison results
        output_dir: Directory to save figures (optional)
    """
    # 1. Create summary statistics
    aic_counts = comparison_df['AIC_preferred'].value_counts()
    bic_counts = comparison_df['BIC_preferred'].value_counts()
    
    # 2. Plotting
    plt.figure(figsize=(12, 10))
    
    # Set up a 2x2 grid of subplots
    plt.subplot(2, 2, 1)
    plt.bar(['Standard', 'Memory-Weighted'], 
            [aic_counts.get('standard', 0), aic_counts.get('memory_weighted', 0)],
            color=['#1f77b4', '#ff7f0e'])
    plt.title('Model Preference by AIC')
    plt.ylabel('Number of Subjects')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.subplot(2, 2, 2)
    plt.bar(['Standard', 'Memory-Weighted'], 
            [bic_counts.get('standard', 0), bic_counts.get('memory_weighted', 0)],
            color=['#1f77b4', '#ff7f0e'])
    plt.title('Model Preference by BIC')
    plt.ylabel('Number of Subjects')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Plot AIC and BIC differences using matplotlib instead of seaborn histogram
    plt.subplot(2, 2, 3)
    plt.hist(comparison_df['AIC_diff'], bins=10, alpha=0.7, color='blue')
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title('AIC Difference (standard - memory_weighted)')
    plt.xlabel('Difference')
    plt.ylabel('Count')
    plt.text(0.05, 0.9, f"Median: {comparison_df['AIC_diff'].median():.2f}", 
             transform=plt.gca().transAxes)
    
    plt.subplot(2, 2, 4)
    plt.hist(comparison_df['BIC_diff'], bins=10, alpha=0.7, color='blue')
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title('BIC Difference (standard - memory_weighted)')
    plt.xlabel('Difference')
    plt.ylabel('Count')
    plt.text(0.05, 0.9, f"Median: {comparison_df['BIC_diff'].median():.2f}", 
             transform=plt.gca().transAxes)
    
    plt.tight_layout()
    
    # if output_dir:
        # plt.savefig(os.path.join(output_dir, 'model_comparison_summary.png'), dpi=300)
    
    plt.show()
    
    # 3. Evidence strength summary
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    evidence_counts = comparison_df.groupby(['AIC_preferred', 'AIC_evidence']).size().unstack(fill_value=0)
    evidence_counts.plot(kind='bar', stacked=True, colormap='viridis')
    plt.title('Evidence Strength by AIC')
    plt.ylabel('Number of Subjects')
    plt.legend(title='Evidence')
    
    plt.subplot(1, 2, 2)
    evidence_counts = comparison_df.groupby(['BIC_preferred', 'BIC_evidence']).size().unstack(fill_value=0)
    evidence_counts.plot(kind='bar', stacked=True, colormap='viridis')
    plt.title('Evidence Strength by BIC')
    plt.ylabel('Number of Subjects')
    plt.legend(title='Evidence')
    
    plt.tight_layout()
    
    # if output_dir:
    #     plt.savefig(os.path.join(output_dir, 'model_evidence_strength.png'), dpi=300)
    
    plt.show()
    
    # 4. Statistical test: Are the differences significant?
    wtest_aic = wilcoxon(comparison_df['AIC_diff'])
    wtest_bic = wilcoxon(comparison_df['BIC_diff'])
    
    print("\n=== Statistical Tests on Model Differences ===")
    print(f"Wilcoxon signed-rank test on AIC differences: p = {wtest_aic.pvalue:.4f}")
    print(f"Wilcoxon signed-rank test on BIC differences: p = {wtest_bic.pvalue:.4f}")
    
    # 5. Detailed subject-level table
    print("\n=== Subject-level Model Comparison Summary ===")
    summary_table = [
        ["Subject", "AIC Preferred", "BIC Preferred", "AIC Diff", "BIC Diff", "Evidence (AIC)", "Evidence (BIC)"]
    ]
    
    for _, row in comparison_df.iterrows():
        summary_table.append([
            row['subject'],
            row['AIC_preferred'],
            row['BIC_preferred'],
            f"{row['AIC_diff']:.2f}",
            f"{row['BIC_diff']:.2f}",
            row['AIC_evidence'],
            row['BIC_evidence']
        ])
    
    print(tabulate(summary_table, headers="firstrow", tablefmt="grid"))
    
    return {
        'aic_wilcoxon': wtest_aic,
        'bic_wilcoxon': wtest_bic,
        'aic_counts': aic_counts,
        'bic_counts': bic_counts
    }

# Main execution code to run the comparison
if __name__ == "__main__":
    # This assumes all_subsect_data, valid_subjects, and strategies are already available
    # Make sure bayesian_strategy_update and bayesian_strategy_update_with_memory functions are defined
    
    print("\n=== Model Comparison: Standard vs. Memory-Weighted Bayesian Models ===")
    
    # Run the model comparison
    comparison_results = compare_models(all_subsect_data, valid_subjects, strategies)
    
    # Create output directory for figures
    output_dir = os.path.join(path, "model_comparison_results")
    os.makedirs(output_dir, exist_ok=True)
    
    # Visualize the results
    stats = visualize_model_comparison(comparison_results, output_dir)
    
    # # Save the comparison results
    # comparison_results.to_csv(os.path.join(output_dir, "model_comparison_data.csv"), index=False)
    # print(f"Saved model comparison results to {os.path.join(output_dir, 'model_comparison_data.csv')}")
    
    # Print overall conclusion
    print("\n=== Overall Model Comparison Conclusion ===")
    
    # Determine which model is generally preferred
    aic_winner = stats['aic_counts'].idxmax()
    bic_winner = stats['bic_counts'].idxmax()
    
    print(f"AIC selects the {aic_winner.upper()} model for {stats['aic_counts'][aic_winner]} out of {comparison_results.shape[0]} subjects")
    print(f"BIC selects the {bic_winner.upper()} model for {stats['bic_counts'][bic_winner]} out of {comparison_results.shape[0]} subjects")
    
    if stats['aic_wilcoxon'].pvalue < 0.05:
        print(f"The AIC difference is statistically significant (p = {stats['aic_wilcoxon'].pvalue:.4f})")
    else:
        print(f"The AIC difference is NOT statistically significant (p = {stats['aic_wilcoxon'].pvalue:.4f})")
        
    if stats['bic_wilcoxon'].pvalue < 0.05:
        print(f"The BIC difference is statistically significant (p = {stats['bic_wilcoxon'].pvalue:.4f})")
    else:
        print(f"The BIC difference is NOT statistically significant (p = {stats['bic_wilcoxon'].pvalue:.4f})")

# %% 2.4 Winning Model Group Effect
"""=== 2.4 Aggregated Strategy Plots by Agent Type ===
    - Aggregate posterior probabilities across all subjects for each agent type
    - Visualize average strategy belief evolution over trials for each agent type
"""
# ==============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

# Initialize a dictionary to store aggregated posteriors by agent type
aggregated_posteriors_by_agent = {agent_type: {strategy: [] for strategy in strategies} for agent_type in agent_types}

# Loop through all subjects and agent types to collect posteriors
for subject_id in valid_subjects:
    subject_key = f'sbj_{subject_id}'
    subject_results = bayesian_results[subject_key]
    
    for agent_type, agent_results in subject_results.items():
        posteriors = agent_results['posteriors']
        
        # Aggregate posteriors for each strategy
        for s, strategy in enumerate(strategies):
            aggregated_posteriors_by_agent[agent_type][strategy].append(posteriors[:, s])

# Find minimum trial count for each agent type across all subjects
min_trials_per_agent = {}

for agent_type in ['allC', 'allD', 'rand']:
    trial_counts = []
    
    # Get trial count for each subject for this agent type
    for subject_id in valid_subjects:
        subject_key = f'sbj_{subject_id}'
        if subject_key in all_subsect_data and agent_type in all_subsect_data[subject_key]['observed_dict']:
            trial_counts.append(len(all_subsect_data[subject_key]['observed_dict'][agent_type]))
    
    # Only set a minimum if there's data for this agent type
    if trial_counts:
        min_trials_per_agent[agent_type] = min(trial_counts)
        print(f"Minimum trial count for {agent_type}: {min_trials_per_agent[agent_type]}")

# First find minimum trial count for each agent type
for agent_type in agent_types:
    min_length = float('inf')
    for strategy in strategies:
        for subject_data in aggregated_posteriors_by_agent[agent_type][strategy]:
            min_length = min(min_length, len(subject_data))
    
    if min_length < float('inf'):
        min_trials_per_agent[agent_type] = min_length
        print(f"Minimum trial count for {agent_type}: {min_length}")

# Now crop all data to minimum length per agent type
for agent_type in agent_types:
    if agent_type in min_trials_per_agent:
        min_length = min_trials_per_agent[agent_type]
        for strategy in strategies:
            for i, subject_data in enumerate(aggregated_posteriors_by_agent[agent_type][strategy]):
                # Crop data to minimum length
                aggregated_posteriors_by_agent[agent_type][strategy][i] = subject_data[:min_length]

# Compute the mean posteriors for each strategy and agent type
mean_posteriors_by_agent = {agent_type: {} for agent_type in agent_types}

for agent_type in agent_types:
    for strategy, values in aggregated_posteriors_by_agent[agent_type].items():
        # Stack all posteriors for this strategy and compute mean
        stacked_values = np.vstack(values)
        mean_posteriors_by_agent[agent_type][strategy] = np.mean(stacked_values, axis=0)

# Generate distinct colors for each strategy
colors = sns.color_palette("colorblind", len(strategies))

# Plot the aggregated strategy belief evolution for each agent type
for agent_type in agent_types:
    plt.figure(figsize=(12, 8))
    
    # Define line styles for better differentiation
    line_styles = ['-', '--', '-.', ':', '-', '--', '-.']
    line_widths = [2, 2.5, 2, 2.5, 2, 2.5, 2]
    
    # Plot mean values for each strategy
    for i, strategy in enumerate(strategies):
        mean_values = mean_posteriors_by_agent[agent_type][strategy]
        trials = range(len(mean_values))
        
        # Plot mean with distinct color and line style
        plt.plot(trials, mean_values, 
                 label=strategy, 
                 color=colors[i], 
                #  linestyle=line_styles[i % len(line_styles)],
                 linewidth=line_widths[i % len(line_widths)])
    
    # Set plot styling
    plt.xlabel('Trial', fontsize=14)
    plt.ylabel('P(Strategy)', fontsize=14)
    plt.title(f'Strategy Belief Evolution for Agent Type: {agent_type}', fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1)  # Set y-axis limits to probability range
    
    # Add legend with clear formatting
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=12, frameon=True)
    
    # Add a horizontal line at 1/n_strategies to show uniform prior
    plt.axhline(y=1/len(strategies), color='gray', linestyle=':', alpha=0.7, 
                label='Uniform Prior')
    
    plt.tight_layout()
    plt.show()

# Create a single composite plot with all agent types
plt.figure(figsize=(15, 8))

# Define markers for different agent types
markers = {'allC': 'o', 'allD': 's', 'rand': '^'}
agent_colors = {'allC': 'blue', 'allD': 'red', 'rand': 'green'}

# For each strategy, plot its evolution for all agent types
for i, strategy in enumerate(strategies):
    for agent_type in agent_types:
        mean_values = mean_posteriors_by_agent[agent_type][strategy]
        trials = range(len(mean_values))
        
        # Sample fewer points for markers to avoid overcrowding
        marker_trials = trials[::5]  # Every 5th trial
        marker_values = mean_values[::5]
        
        plt.plot(trials, mean_values, 
                 label=f"{strategy} ({agent_type})", 
                 color=colors[i],
                 linestyle='-' if agent_type=='allC' else ('--' if agent_type=='allD' else ':'))
        
        plt.scatter(marker_trials, marker_values, 
                    marker=markers[agent_type], 
                    color=colors[i], 
                    s=30, alpha=0.7)

plt.xlabel('Trial', fontsize=14)
plt.ylabel('P(Strategy)', fontsize=14)
plt.title('Strategy Belief Evolution Across Agent Types', fontsize=16)
plt.grid(True, linestyle='--', alpha=0.7)
plt.ylim(0, 1)

# Improve legend organization
handles, labels = plt.gca().get_legend_handles_labels()
by_strategy = {}
for handle, label in zip(handles, labels):
    strategy = label.split(' (')[0]
    if strategy not in by_strategy:
        by_strategy[strategy] = []
    by_strategy[strategy].append((handle, label))

# Create new legend handles organized by strategy
new_handles, new_labels = [], []
for strategy in strategies:
    for handle, label in by_strategy.get(strategy, []):
        new_handles.append(handle)
        new_labels.append(label)

plt.legend(new_handles, new_labels, loc='center left', 
           bbox_to_anchor=(1, 0.5), fontsize=11, frameon=True)

plt.tight_layout()
plt.show()

# %% 4. Strategy Category Mapping (CLUSTERING)
"""=== 4. Strategy Category Mapping (CLUSTERING) ===
    - Use dominant strategy (highest probability) for each subject as discrete classifier
    - Group strategies into meaningful categories for clustering
    - Create strategy category mappings"""
# =============================================================================
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances
from scipy.cluster.hierarchy import fcluster
from sklearn.metrics import silhouette_score, silhouette_samples
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import pandas as pd
import os

def define_strategy_categories():
    """Define strategy categories based on available strategies"""
    # Check which strategies actually exist in the data
    available_strategies = set(strategies)
    print(f"Available strategies: {available_strategies}")
    
    strategy_categories = {
        'heuristics': [s for s in ['weather', 'energy', 'day_1', 'day_2'] if s in available_strategies],
        'reactive': [s for s in ['tft', 'ws_ls'] if s in available_strategies],
        'proactive': [s for s in ['optimal'] if s in available_strategies],
        'autoregressive': [s for s in ['flip_flop'] if s in available_strategies]
    }
    
    # Only include categories with at least one available strategy
    return {k: v for k, v in strategy_categories.items() if v}

def get_dominant_category_per_subject_agent(bayesian_results, strategies, strategy_categories):
    """
    Extract the dominant strategy category for each subject-agent pair.
    """
    dominant_category_data = []
    
    for subject_key, subject_results in bayesian_results.items():
        subject_id = subject_key.split('_')[1]  # Extract ID from 'sbj_X'
        
        for agent_type, agent_results in subject_results.items():
            # Get final posterior (last row in posterior matrix)
            final_posterior = agent_results['posteriors'][-1]
            
            # Calculate category scores by summing probabilities of strategies within each category
            category_scores = {}
            for category_name, category_strategies in strategy_categories.items():
                # Sum probabilities for all strategies in this category
                category_score = 0
                for strategy in category_strategies:
                    if strategy in strategies:
                        strategy_idx = strategies.index(strategy)
                        category_score += final_posterior[strategy_idx]
                category_scores[category_name] = category_score
            
            # Find the dominant category (highest score)
            dominant_category = max(category_scores.items(), key=lambda x: x[1])
            
            # Store the results
            dominant_category_data.append({
                'subject': subject_id,
                'agent_type': agent_type,
                'dominant_category': dominant_category[0],
                'category_score': dominant_category[1]
            })
    
    return pd.DataFrame(dominant_category_data)

def create_category_features(dominant_category_df):
    """
    Create a feature matrix with one row per subject and columns for each agent-category combination.
    """
    # Pivot the data to get one row per subject with columns for agent-category combinations
    pivot_df = dominant_category_df.pivot(
        index='subject',
        columns='agent_type',
        values='dominant_category'
    )
    
    # One-hot encode the dominant categories
    agent_types = dominant_category_df['agent_type'].unique()
    categories = dominant_category_df['dominant_category'].unique()
    
    # Create a DataFrame for the features
    feature_df = pd.DataFrame(index=pivot_df.index)
    
    for agent in agent_types:
        for category in categories:
            # Create binary feature: 1 if this agent-category combination is dominant, 0 otherwise
            col_name = f"{agent}_{category}"
            feature_df[col_name] = (pivot_df[agent] == category).astype(int)
    
    return feature_df

def cluster_strategy_categories(feature_df, max_clusters=12, distance_metric='jaccard'):
    """
    Perform hierarchical clustering based on strategy category preferences using pairwise distances.
    
    Args:
        feature_df: DataFrame with binary features (one-hot encoded agent-category combinations)
        max_clusters: Maximum number of clusters to consider
        distance_metric: Distance metric to use ('jaccard', 'hamming', 'dice', etc.)
        
    Returns:
        Dictionary with clustering results
    """
    print(f"Computing pairwise distances using {distance_metric} metric...")
    
    # Compute distance matrix using pairwise_distances
    distance_matrix = pairwise_distances(feature_df.values, metric=distance_metric)
    
    # Perform hierarchical clustering using the precomputed distance matrix
    print("Performing hierarchical clustering with precomputed distances...")
    linkage_matrix = linkage(distance_matrix, method='average')
    
    # Find optimal number of clusters using silhouette analysis
    silhouette_scores = []
    min_clusters = 2
    max_range = min(max_clusters + 1, len(feature_df))
    
    print("Calculating silhouette scores for different cluster counts:")
    for n_clusters in range(min_clusters, max_range):
        # Cut the dendrogram to get cluster labels
        cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust') - 1
        
        # Ensure we have at least 2 different labels for silhouette score
        if len(np.unique(cluster_labels)) > 1:
            # Use precomputed distance matrix for silhouette score
            score = silhouette_score(distance_matrix, cluster_labels, metric='precomputed')
            silhouette_scores.append((n_clusters, score))
            print(f"  {n_clusters} clusters: silhouette score = {score:.4f}")
    
    # Find optimal cluster count
    if silhouette_scores:
        optimal_clusters = max(silhouette_scores, key=lambda x: x[1])[0]
        best_score = max(silhouette_scores, key=lambda x: x[1])[1]
        print(f"  Optimal number of clusters: {optimal_clusters} (silhouette score: {best_score:.4f})")
    else:
        optimal_clusters = min(3, len(feature_df))
        print(f"  Using default of {optimal_clusters} clusters (silhouette analysis failed)")
    
    # Get final cluster labels using optimal cluster count
    final_cluster_labels = fcluster(linkage_matrix, optimal_clusters, criterion='maxclust') - 1
    
    # Calculate silhouette values for each sample using precomputed distances
    sample_silhouette_values = silhouette_samples(distance_matrix, final_cluster_labels, metric='precomputed')
    
    # Create result DataFrame with cluster assignments
    cluster_df = pd.DataFrame({
        'subject': feature_df.index,
        'cluster': final_cluster_labels,
        'silhouette': sample_silhouette_values
    })
    
    # Join with original features
    result_df = pd.concat([cluster_df.set_index('subject'), feature_df], axis=1)
    result_df.reset_index(inplace=True)  # Put subject back as a column
    
    return {
        'cluster_df': result_df,
        'linkage_matrix': linkage_matrix,
        'optimal_clusters': optimal_clusters,
        'silhouette_scores': silhouette_scores,
        'feature_df': feature_df,
        'distance_matrix': distance_matrix
    }

def visualize_strategy_category_clusters(clustering_results, dominant_category_df, strategy_categories):
    """
    Visualize the clusters based on strategy categories.
    """
    cluster_df = clustering_results['cluster_df']
    linkage_matrix = clustering_results['linkage_matrix']
    optimal_clusters = clustering_results['optimal_clusters']
    feature_df = clustering_results['feature_df']
    
    # 1. Plot dendrogram
    plt.figure(figsize=(14, 8))
    plt.title('Hierarchical Clustering Dendrogram (Strategy Categories)', fontsize=16)
    plt.xlabel('Subject', fontsize=12)
    plt.ylabel('Distance', fontsize=12)
    
    dendrogram(
        linkage_matrix,
        truncate_mode='lastp',
        p=optimal_clusters,
        leaf_rotation=90.,
        leaf_font_size=10.,
        show_contracted=True,
        labels=feature_df.index.tolist()
    )
    
    # Add horizontal line at the cut point
    plt.axhline(y=linkage_matrix[-(optimal_clusters-1), 2], color='r', linestyle='--')
    plt.text(
        0, 
        linkage_matrix[-(optimal_clusters-1), 2] * 1.05, 
        f'Cut at {optimal_clusters} clusters',
        color='r'
    )
    
    plt.tight_layout()
    plt.show()
    
    # 2. Plot silhouette analysis
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    y_lower = 10
    
    # Plot silhouette scores for each cluster
    for i in range(optimal_clusters):
        # Get silhouette values for samples in this cluster
        cluster_silhouette_values = cluster_df[cluster_df['cluster'] == i]['silhouette'].values
        cluster_silhouette_values.sort()
        
        size_cluster_i = len(cluster_silhouette_values)
        y_upper = y_lower + size_cluster_i
        
        color = cm.nipy_spectral(float(i) / optimal_clusters)
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0, 
            cluster_silhouette_values,
            facecolor=color,
            edgecolor="none",
            alpha=0.7,
        )
        
        # Label each silhouette plot with cluster number
        ax.text(-0.05, y_lower + 0.5 * size_cluster_i, f"Cluster {i}")
        
        # Calculate and display statistics
        if len(cluster_silhouette_values) > 0:
            mean_sil = np.mean(cluster_silhouette_values)
            min_sil = np.min(cluster_silhouette_values)
            max_sil = np.max(cluster_silhouette_values)
            ax.text(
                mean_sil + 0.03,
                y_lower + 0.5 * size_cluster_i,
                f"μ={mean_sil:.2f}, min={min_sil:.2f}, max={max_sil:.2f}, n={size_cluster_i}"
            )
            
        # Compute the new y_lower for the next plot
        y_lower = y_upper + 10
    
    # The vertical line for average silhouette score of all samples
    silhouette_avg = np.mean(cluster_df['silhouette'])
    ax.axvline(x=silhouette_avg, color="red", linestyle="--", 
                label=f"Average silhouette: {silhouette_avg:.3f}")
    ax.legend(loc="lower right")
    
    ax.set_title("Silhouette Plot for Strategy Category Clusters", fontsize=16)
    ax.set_xlabel("Silhouette Coefficient Values", fontsize=12)
    ax.set_ylabel("Cluster Label", fontsize=12)
    ax.set_yticks([])  # Clear the yaxis labels / ticks
    ax.set_xlim([-0.1, 1.0])  # Set x-axis limits
    
    plt.tight_layout()
    plt.show()
    
    # 3. Create heatmap of cluster profiles
    # First, aggregate the dominant categories by cluster and agent type
    profile_data = []
    
    agent_types = dominant_category_df['agent_type'].unique()
    
    for cluster_id in range(optimal_clusters):
        cluster_subjects = cluster_df[cluster_df['cluster'] == cluster_id]['subject'].values
        
        for agent in agent_types:
            # Get dominant categories for this agent type within this cluster
            agent_data = dominant_category_df[
                (dominant_category_df['agent_type'] == agent) & 
                (dominant_category_df['subject'].isin(cluster_subjects))
            ]
            
            # Count occurrences of each category
            category_counts = agent_data['dominant_category'].value_counts()
            
            # Calculate percentages
            total = len(agent_data)
            for category, count in category_counts.items():
                profile_data.append({
                    'cluster': f'Cluster {cluster_id} (n={len(cluster_subjects)})',
                    'agent_type': agent,
                    'category': category,
                    'percentage': count / total * 100 if total > 0 else 0
                })
    
    profile_df = pd.DataFrame(profile_data)
    
    # Create heatmap
    plt.figure(figsize=(12, 8))
    
    # Pivot the data for the heatmap
    heatmap_data = profile_df.pivot_table(
        index='cluster',
        columns=['agent_type', 'category'],
        values='percentage',
        fill_value=0
    )
    
    # Flatten multi-level columns for better display
    if isinstance(heatmap_data.columns, pd.MultiIndex):
        heatmap_data.columns = [f"{agent}_{cat}" for agent, cat in heatmap_data.columns]
    
    # Plot heatmap
    sns.heatmap(
        heatmap_data, 
        annot=True, 
        cmap='viridis', 
        fmt='.1f',
        cbar_kws={'label': 'Percentage (%)'}
    )
    
    plt.title('Strategy Category Distribution within Clusters by Agent Type', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 4. Print detailed cluster descriptions
    print("\n=== Strategy Category Cluster Profiles ===")
    
    for cluster_id in range(optimal_clusters):
        cluster_subjects = cluster_df[cluster_df['cluster'] == cluster_id]['subject'].values
        
        print(f"\nCluster {cluster_id} ({len(cluster_subjects)} subjects):")
        print(f"Subjects: {', '.join(map(str, sorted(cluster_subjects)))}")
        
        # Show dominant categories by agent type
        for agent in agent_types:
            # Filter for this agent and subjects in this cluster
            agent_data = dominant_category_df[
                (dominant_category_df['agent_type'] == agent) & 
                (dominant_category_df['subject'].isin(cluster_subjects))
            ]
            
            # Count occurrences of each category
            category_counts = agent_data['dominant_category'].value_counts()
            total = len(agent_data)
            
            print(f"\n  Agent {agent} strategy categories:")
            for category, count in category_counts.items():
                print(f"    - {category}: {count} subjects ({count/total:.1%})")
    
    # 5. Create a summary table of clusters
    cluster_summary = []
    
    # Create a description of each cluster based on dominant strategy categories
    for cluster_id in range(optimal_clusters):
        cluster_size = len(cluster_df[cluster_df['cluster'] == cluster_id])
        
        # Get the modal category for each agent type in this cluster
        agent_categories = {}
        for agent in agent_types:
            agent_data = dominant_category_df[
                (dominant_category_df['agent_type'] == agent) & 
                (dominant_category_df['subject'].isin(cluster_df[cluster_df['cluster'] == cluster_id]['subject']))
            ]
            
            if not agent_data.empty:
                modal_category = agent_data['dominant_category'].mode()[0]
                agent_categories[agent] = modal_category
            else:
                agent_categories[agent] = "unknown"
        
        description = f"allC: {agent_categories.get('allC', 'unknown')}, " + \
                      f"allD: {agent_categories.get('allD', 'unknown')}, " + \
                      f"rand: {agent_categories.get('rand', 'unknown')}"
        
        cluster_summary.append({
            'cluster': cluster_id,
            'size': cluster_size,
            'description': description
        })
    
    summary_df = pd.DataFrame(cluster_summary)
    
    # Print the summary table
    print("\n=== Cluster Summary ===")
    print(summary_df)

# Main execution function
def run_strategy_category_clustering(bayesian_results, strategies):
    """
    Run the complete strategy category clustering analysis.
    """
    print("\n=== Running Strategy Category Clustering Analysis ===")
    
    # 1. Define strategy categories
    strategy_categories = define_strategy_categories()
    print(f"Strategy categories defined: {strategy_categories}")
    
    # 2. Extract dominant categories for each subject-agent pair
    dominant_category_df = get_dominant_category_per_subject_agent(
        bayesian_results, strategies, strategy_categories
    )
    print(f"Extracted dominant categories for {len(dominant_category_df)} subject-agent pairs")
    
    # Display summary of dominant categories by agent type
    print("\nDominant category distribution by agent type:")
    for agent in dominant_category_df['agent_type'].unique():
        agent_data = dominant_category_df[dominant_category_df['agent_type'] == agent]
        category_counts = agent_data['dominant_category'].value_counts()
        print(f"\nAgent type: {agent}")
        for category, count in category_counts.items():
            print(f"  {category}: {count} subjects ({count/len(agent_data):.1%})")
    
    # 3. Create feature matrix for clustering
    feature_df = create_category_features(dominant_category_df)
    print(f"\nCreated feature matrix with {feature_df.shape[1]} features for {len(feature_df)} subjects")
    
    # 4. Perform clustering
    print("\nPerforming hierarchical clustering...")
    clustering_results = cluster_strategy_categories(feature_df)
    
    # 5. Visualize results
    print("\nVisualizing clustering results...")
    visualize_strategy_category_clusters(clustering_results, dominant_category_df, strategy_categories)
    
    return clustering_results, dominant_category_df

# Run the analysis
clustering_results, dominant_category_df = run_strategy_category_clustering(bayesian_results, strategies)

def visualize_meta_clusters(clustering_results, dominant_category_df):
    """
    Visualize the two highest-level meta clusters from hierarchical clustering.
    """
    linkage_matrix = clustering_results['linkage_matrix']
    feature_df = clustering_results['feature_df']
    distance_matrix = clustering_results.get('distance_matrix')
    
    # Get meta cluster labels by cutting the dendrogram at 2 clusters
    meta_labels = fcluster(linkage_matrix, 2, criterion='maxclust') - 1
    
    # Create DataFrame with meta-cluster assignments
    meta_cluster_df = pd.DataFrame({
        'subject': feature_df.index,
        'meta_cluster': meta_labels
    })
    
    # Aggregate dominant categories by meta-cluster and agent type
    profile_data = []
    agent_types = dominant_category_df['agent_type'].unique()
    
    for meta_cluster_id in range(2):
        cluster_subjects = meta_cluster_df[meta_cluster_df['meta_cluster'] == meta_cluster_id]['subject'].values
        
        for agent in agent_types:
            # Get dominant categories for this agent type within this meta-cluster
            agent_data = dominant_category_df[
                (dominant_category_df['agent_type'] == agent) & 
                (dominant_category_df['subject'].isin(cluster_subjects))
            ]
            
            # Count occurrences of each category
            category_counts = agent_data['dominant_category'].value_counts()
            
            # Calculate percentages
            total = len(agent_data)
            for category, count in category_counts.items():
                profile_data.append({
                    'meta_cluster': f'Meta-Cluster {meta_cluster_id} (n={len(cluster_subjects)})',
                    'agent_type': agent,
                    'category': category,
                    'percentage': count / total * 100 if total > 0 else 0
                })
    
    profile_df = pd.DataFrame(profile_data)
    
    # 1. Heatmap showing strategy category distribution
    plt.figure(figsize=(14, 10))
    
    # Pivot the data for the heatmap
    heatmap_data = profile_df.pivot_table(
        index='meta_cluster',
        columns=['agent_type', 'category'],
        values='percentage',
        fill_value=0
    )
    
    # Flatten multi-level columns for better display
    if isinstance(heatmap_data.columns, pd.MultiIndex):
        heatmap_data.columns = [f"{agent}_{cat}" for agent, cat in heatmap_data.columns]
    
    # Plot heatmap
    sns.heatmap(
        heatmap_data, 
        annot=True, 
        cmap='viridis', 
        fmt='.1f',
        cbar_kws={'label': 'Percentage (%)'}
    )
    
    plt.title('Strategy Category Distribution within Meta-Clusters by Agent Type', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 2. Show dendrogram with 2-cluster cut
    plt.figure(figsize=(14, 8))
    plt.title('Hierarchical Clustering Dendrogram (2 Meta-Clusters)', fontsize=16)
    plt.xlabel('Subject', fontsize=12)
    plt.ylabel('Distance', fontsize=12)
    
    dendrogram(
        linkage_matrix,
        truncate_mode='lastp',
        p=2,  # Show only 2 meta-clusters
        leaf_rotation=90.,
        leaf_font_size=10.,
        show_contracted=True,
        labels=feature_df.index.tolist()
    )
    
    # Add horizontal line at the cut point for 2 clusters
    plt.axhline(y=linkage_matrix[-(2-1), 2], color='r', linestyle='--')
    plt.text(
        0, 
        linkage_matrix[-(2-1), 2] * 1.05, 
        'Cut at 2 meta-clusters',
        color='r'
    )
    
    plt.tight_layout()
    plt.show()
    
    # 3. Bar chart for comparing meta-clusters by agent and category
    plt.figure(figsize=(18, 12))
    
    # One subplot per agent type
    for i, agent in enumerate(agent_types):
        plt.subplot(len(agent_types), 1, i+1)
        
        # Filter data for this agent
        agent_data = profile_df[profile_df['agent_type'] == agent]
        
        # Get unique categories for this agent
        categories = sorted(agent_data['category'].unique())
        
        # Prepare data for grouped bars
        x = np.arange(len(categories))
        width = 0.4
        
        # Plot bars for each meta-cluster
        for j, meta_cluster in enumerate(sorted(agent_data['meta_cluster'].unique())):
            cluster_data = agent_data[agent_data['meta_cluster'] == meta_cluster]
            values = [cluster_data[cluster_data['category'] == cat]['percentage'].values[0] 
                     if cat in cluster_data['category'].values else 0 
                     for cat in categories]
            
            plt.bar(x + (j-0.5)*width, values, width, 
                   label=meta_cluster)
        
        plt.title(f'Agent Type: {agent}', fontsize=14)
        plt.xlabel('Strategy Category', fontsize=12)
        plt.ylabel('Percentage (%)', fontsize=12)
        plt.ylim(0, 100)
        plt.xticks(x, categories)
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # 4. Print summary statistics
    print("\n=== Meta-Cluster Strategy Category Profiles ===")
    
    for meta_cluster_id in range(2):
        cluster_subjects = meta_cluster_df[meta_cluster_df['meta_cluster'] == meta_cluster_id]['subject'].values
        
        print(f"\nMeta-Cluster {meta_cluster_id} ({len(cluster_subjects)} subjects):")
        
        # Show dominant categories by agent type
        for agent in agent_types:
            agent_data = dominant_category_df[
                (dominant_category_df['agent_type'] == agent) & 
                (dominant_category_df['subject'].isin(cluster_subjects))
            ]
            
            category_counts = agent_data['dominant_category'].value_counts()
            total = len(agent_data)
            
            print(f"\n  Agent {agent} strategy categories:")
            for category, count in category_counts.items():
                print(f"    - {category}: {count} subjects ({count/total:.1%})")
    
    return meta_cluster_df, profile_df

# Run the meta-cluster analysis
meta_cluster_df, meta_profile_df = visualize_meta_clusters(clustering_results, dominant_category_df)

def visualize_meta_clusters(clustering_results, dominant_category_df, bayesian_results, strategies, strategy_categories):
    """
    Visualize the two highest-level meta clusters from hierarchical clustering using posterior probabilities.
    """
    linkage_matrix = clustering_results['linkage_matrix']
    feature_df = clustering_results['feature_df']
    distance_matrix = clustering_results.get('distance_matrix')
    
    # Get meta cluster labels by cutting the dendrogram at 2 clusters
    meta_labels = fcluster(linkage_matrix, 2, criterion='maxclust') - 1
    
    # Create DataFrame with meta-cluster assignments
    meta_cluster_df = pd.DataFrame({
        'subject': feature_df.index,
        'meta_cluster': meta_labels
    })
    
    # Aggregate posterior probabilities by meta-cluster and agent type
    profile_data = []
    agent_types = dominant_category_df['agent_type'].unique()
    category_names = list(strategy_categories.keys())
    
    for meta_cluster_id in range(2):
        cluster_subjects = meta_cluster_df[meta_cluster_df['meta_cluster'] == meta_cluster_id]['subject'].values
        
        for agent in agent_types:
            # Calculate mean posterior probabilities for each category
            category_probs = {cat: 0.0 for cat in category_names}
            subject_count = 0
            
            # Loop through subjects in this meta-cluster
            for subject_id in cluster_subjects:
                subject_key = f'sbj_{subject_id}'
                if subject_key in bayesian_results and agent in bayesian_results[subject_key]:
                    subject_count += 1
                    # Get final posterior probabilities for this subject and agent
                    final_posterior = bayesian_results[subject_key][agent]['posteriors'][-1]
                    
                    # Sum probabilities for strategies within each category
                    for category_name, category_strategies in strategy_categories.items():
                        category_prob = 0
                        for strategy in category_strategies:
                            if strategy in strategies:
                                strat_idx = strategies.index(strategy)
                                category_prob += final_posterior[strat_idx]
                        category_probs[category_name] += category_prob
            
            # Calculate average probabilities across subjects
            if subject_count > 0:
                for category, total_prob in category_probs.items():
                    avg_prob = total_prob / subject_count * 100  # Convert to percentage
                    profile_data.append({
                        'meta_cluster': f'Meta-Cluster {meta_cluster_id} (n={len(cluster_subjects)})',
                        'agent_type': agent,
                        'category': category,
                        'probability': avg_prob
                    })
    
    profile_df = pd.DataFrame(profile_data)
    
    # 1. Heatmap showing strategy category distribution
    plt.figure(figsize=(14, 10))
    
    # Pivot the data for the heatmap
    heatmap_data = profile_df.pivot_table(
        index='meta_cluster',
        columns=['agent_type', 'category'],
        values='probability',
        fill_value=0
    )
    
    # Flatten multi-level columns for better display
    if isinstance(heatmap_data.columns, pd.MultiIndex):
        heatmap_data.columns = [f"{agent}_{cat}" for agent, cat in heatmap_data.columns]
    
    # Plot heatmap
    sns.heatmap(
        heatmap_data, 
        annot=True, 
        cmap='viridis', 
        fmt='.1f',
        cbar_kws={'label': 'Mean Posterior Probability (%)'}
    )
    
    plt.title('Strategy Category Posterior Probabilities within Meta-Clusters', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 3. Bar chart for comparing meta-clusters by agent and category
    plt.figure(figsize=(18, 12))
    
    # One subplot per agent type
    for i, agent in enumerate(agent_types):
        plt.subplot(len(agent_types), 1, i+1)
        
        # Filter data for this agent
        agent_data = profile_df[profile_df['agent_type'] == agent]
        
        # Get unique categories for this agent
        categories = sorted(agent_data['category'].unique())
        
        # Prepare data for grouped bars
        x = np.arange(len(categories))
        width = 0.4
        
        # Plot bars for each meta-cluster
        for j, meta_cluster in enumerate(sorted(agent_data['meta_cluster'].unique())):
            cluster_data = agent_data[agent_data['meta_cluster'] == meta_cluster]
            values = [cluster_data[cluster_data['category'] == cat]['probability'].values[0] 
                     if cat in cluster_data['category'].values else 0 
                     for cat in categories]
            
            plt.bar(x + (j-0.5)*width, values, width, 
                   label=meta_cluster)
        
        plt.title(f'Agent Type: {agent}', fontsize=14)
        plt.xlabel('Strategy Category', fontsize=12)
        plt.ylabel('Mean Posterior Probability (%)', fontsize=12)
        plt.ylim(0, 100)
        plt.xticks(x, categories)
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # 4. Print summary statistics
    print("\n=== Meta-Cluster Strategy Category Posterior Probabilities ===")
    
    for meta_cluster_id in range(2):
        cluster_subjects = meta_cluster_df[meta_cluster_df['meta_cluster'] == meta_cluster_id]['subject'].values
        
        print(f"\nMeta-Cluster {meta_cluster_id} ({len(cluster_subjects)} subjects):")
        
        # Show mean posterior probabilities by agent type
        for agent in agent_types:
            agent_data = profile_df[
                (profile_df['agent_type'] == agent) & 
                (profile_df['meta_cluster'] == f'Meta-Cluster {meta_cluster_id} (n={len(cluster_subjects)})')
            ]
            
            print(f"\n  Agent {agent} strategy categories:")
            for index, row in agent_data.iterrows():
                print(f"    - {row['category']}: {row['probability']:.1f}% (mean posterior probability)")
    
    return meta_cluster_df, profile_df

# Define strategy_categories before using it
strategy_categories = define_strategy_categories()
from itertools import islice
strategy_categories = dict(islice(strategy_categories.items(), 3))

# Run the meta-cluster analysis with posterior probabilities
meta_cluster_df, meta_profile_df = visualize_meta_clusters(
    clustering_results, 
    dominant_category_df,
    bayesian_results,
    strategies,
    strategy_categories
)
# %% 5. Test Aggregated Posteriors
"""=== 5. Test Aggregated Posteriors ===
    - Compare aggregated posterior probabilities for each strategy
    - Use statistical tests to compare strategies
    - Visualize results"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel, wilcoxon
import os

def calculate_aggregated_posteriors(bayesian_results, strategies):
    """
    Calculate aggregated posterior probabilities for each strategy.
    
    Args:
        bayesian_results: Dictionary with Bayesian model results
        strategies: List of strategy names
        
    Returns:
        DataFrame with aggregated posteriors for each strategy by subject and agent type
    """
    aggregated_data = []
    
    for subject_key, subject_results in bayesian_results.items():
        subject_id = subject_key.split('_')[1]  # Extract ID from 'sbj_X'
        
        for agent_type, agent_results in subject_results.items():
            # Get posteriors for all trials (exclude prior at index 0)
            posteriors = agent_results['posteriors'][1:]
            
            # Calculate mean posterior for each strategy
            for s, strategy in enumerate(strategies):
                mean_posterior = np.mean(posteriors[:, s])
                
                aggregated_data.append({
                    'subject': subject_id,
                    'agent_type': agent_type,
                    'strategy': strategy,
                    'mean_posterior': mean_posterior * 100  # Convert to percentage
                })
    
    return pd.DataFrame(aggregated_data)

def compare_strategies(aggregated_df, strategies):
    """
    Compare each strategy against all others using statistical tests.
    
    Args:
        aggregated_df: DataFrame with aggregated posterior probabilities
        strategies: List of strategy names
        
    Returns:
        DataFrame with statistical test results
    """
    results = []
    
    # Group by subject and agent type to prepare for paired comparisons
    for strategy in strategies:
        # For each agent type
        for agent in aggregated_df['agent_type'].unique():
            agent_data = aggregated_df[aggregated_df['agent_type'] == agent]
            
            # Get all subjects that have data for this agent type
            subjects = agent_data['subject'].unique()
            
            # Prepare arrays for paired comparison
            strategy_values = []
            others_values = []
            
            for subject in subjects:
                subject_data = agent_data[agent_data['subject'] == subject]
                
                # Get this strategy's posterior
                this_strat = subject_data[subject_data['strategy'] == strategy]['mean_posterior'].values
                
                # Get mean of all other strategies
                other_strats = subject_data[subject_data['strategy'] != strategy]['mean_posterior'].values
                other_strat_mean = np.mean(other_strats)
                
                if len(this_strat) > 0:
                    strategy_values.append(this_strat[0])
                    others_values.append(other_strat_mean)
            
            # Only run tests if we have enough paired samples
            if len(strategy_values) >= 5:
                # T-test
                t_stat, t_p = ttest_rel(strategy_values, others_values)
                
                # Wilcoxon test (more robust, non-parametric)
                try:
                    w_stat, w_p = wilcoxon(strategy_values, others_values)
                except:
                    w_stat, w_p = np.nan, np.nan
                
                # Effect size: mean difference
                mean_diff = np.mean(strategy_values) - np.mean(others_values)
                
                # Cohen's d effect size
                pooled_std = np.sqrt((np.std(strategy_values, ddof=1)**2 + 
                                     np.std(others_values, ddof=1)**2) / 2)
                if pooled_std > 0:
                    cohens_d = mean_diff / pooled_std
                else:
                    cohens_d = np.nan
                
                results.append({
                    'strategy': strategy,
                    'agent_type': agent,
                    'mean': np.mean(strategy_values),
                    'others_mean': np.mean(others_values),
                    'mean_difference': mean_diff,
                    'cohens_d': cohens_d,
                    't_statistic': t_stat,
                    't_pvalue': t_p,
                    'wilcoxon_statistic': w_stat,
                    'wilcoxon_pvalue': w_p,
                    'n_subjects': len(strategy_values)
                })
    
    return pd.DataFrame(results)

def visualize_strategy_comparisons(aggregated_df, comparison_results, strategies):
    """
    Visualize strategy comparisons with various plots.
    
    Args:
        aggregated_df: DataFrame with aggregated posterior probabilities
        comparison_results: DataFrame with strategy comparison results
        strategies: List of strategy names
    """
    # 1. Overall bar plot of strategy posteriors by agent type
    plt.figure(figsize=(15, 10))
    
    # Prepare data for plotting
    plot_data = aggregated_df.copy()
    
    # Create subplot for each agent type
    agent_types = sorted(plot_data['agent_type'].unique())
    for i, agent in enumerate(agent_types):
        plt.subplot(3, 1, i+1)
        
        # Filter data for this agent type
        agent_data = plot_data[plot_data['agent_type'] == agent]
        
        # Create aggregated bar plot
        sns.barplot(x='strategy', y='mean_posterior', data=agent_data, 
                    ci=95, capsize=0.2, palette='viridis')
        
        plt.title(f'Mean Strategy Posterior Probabilities - Agent: {agent}', fontsize=14)
        plt.ylabel('Posterior Probability (%)', fontsize=12)
        plt.xlabel('')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add p-value annotations
        agent_results = comparison_results[comparison_results['agent_type'] == agent]
        
        for j, strategy in enumerate(strategies):
            if strategy in agent_results['strategy'].values:
                result = agent_results[agent_results['strategy'] == strategy].iloc[0]
                p_value = result['wilcoxon_pvalue']
                
                # Add significance stars
                stars = ""
                if not np.isnan(p_value):
                    if p_value < 0.001:
                        stars = "***"
                    elif p_value < 0.01:
                        stars = "**"
                    elif p_value < 0.05:
                        stars = "*"
                
                if stars:
                    plt.text(j, result['mean'] + 2, stars, ha='center', fontsize=14)
    
    plt.tight_layout()
    plt.show()
    
    # 2. Violin plots showing distribution of posteriors
    plt.figure(figsize=(16, 12))
    
    for i, agent in enumerate(agent_types):
        plt.subplot(3, 1, i+1)
        
        agent_data = plot_data[plot_data['agent_type'] == agent]
        
        sns.violinplot(x='strategy', y='mean_posterior', data=agent_data, 
                      inner='quartile', palette='viridis')
        
        plt.title(f'Distribution of Strategy Posteriors - Agent: {agent}', fontsize=14)
        plt.ylabel('Posterior Probability (%)', fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # 3. Forest plot of strategy differences
    plt.figure(figsize=(16, 12))
    
    for i, agent in enumerate(agent_types):
        plt.subplot(3, 1, i+1)
        
        agent_results = comparison_results[comparison_results['agent_type'] == agent]
        
        # Sort by effect size
        agent_results = agent_results.sort_values('mean_difference')
        
        # Create horizontal bar plot of mean differences
        sns.barplot(x='mean_difference', y='strategy', data=agent_results, 
                   palette='RdBu_r', orient='h')
        
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.7)
        plt.title(f'Strategy Difference vs. Others - Agent: {agent}', fontsize=14)
        plt.xlabel('Mean Difference (%)', fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        
        # Add p-value annotations
        for j, row in agent_results.iterrows():
            plt.text(row['mean_difference'] + np.sign(row['mean_difference']) * 2, 
                    j, f"p = {row['wilcoxon_pvalue']:.3f}", va='center')
    
    plt.tight_layout()
    plt.show()

def run_strategy_comparison(bayesian_results, strategies, path):
    """
    Run complete strategy comparison analysis and output results.
    
    Args:
        bayesian_results: Dictionary with Bayesian model results
        strategies: List of strategy names
        path: Output path
        
    Returns:
        Tuple of (aggregated_posteriors_df, strategy_comparisons_df)
    """
    # Calculate aggregated posteriors
    agg_posteriors_df = calculate_aggregated_posteriors(bayesian_results, strategies)

    # Perform statistical comparisons
    strategy_comparisons = compare_strategies(agg_posteriors_df, strategies)

    # Print summary table
    print("\n=== Strategy Comparison Against All Others ===")
    for agent in sorted(strategy_comparisons['agent_type'].unique()):
        print(f"\nAgent: {agent}")
        agent_results = strategy_comparisons[strategy_comparisons['agent_type'] == agent]
        
        # Sort by mean posterior probability (highest first)
        agent_results = agent_results.sort_values('mean', ascending=False)
        
        # Print formatted table
        print("-" * 80)
        # print(f"{'Strategy':<12} {'Mean %':<8} {'Others %':<10} {'Diff %':<8} {\"Cohen's d\":<10} {'Wilcoxon p':<12} {'Sig.':<5}")
        print("-" * 80)
        
        for _, row in agent_results.iterrows():
            # Add significance markers
            sig = ""
            if not np.isnan(row['wilcoxon_pvalue']):
                if row['wilcoxon_pvalue'] < 0.001:
                    sig = "***"
                elif row['wilcoxon_pvalue'] < 0.01:
                    sig = "**"
                elif row['wilcoxon_pvalue'] < 0.05:
                    sig = "*"
                    
            print(f"{row['strategy']:<12} {row['mean']:<8.2f} {row['others_mean']:<10.2f} " +
                  f"{row['mean_difference']:<+8.2f} {row['cohens_d']:<+10.2f} " +
                  f"{row['wilcoxon_pvalue']:<12.4f} {sig:<5}")

    # Create visualizations
    visualize_strategy_comparisons(agg_posteriors_df, strategy_comparisons, strategies)

    # # Write results to CSV file
    # agg_posteriors_df.to_csv(os.path.join(path, "aggregated_strategy_posteriors.csv"), index=False)
    # strategy_comparisons.to_csv(os.path.join(path, "strategy_comparison_results.csv"), index=False)

    # print("\nResults saved to CSV files in the working directory")
    
    return agg_posteriors_df, strategy_comparisons

# For permutation testing (optional extension)
def run_permutation_test(aggregated_df, strategies, n_permutations=1000):
    """
    Run permutation tests to compare each strategy against all others.
    
    Args:
        aggregated_df: DataFrame with aggregated posterior probabilities
        strategies: List of strategy names
        n_permutations: Number of permutations to run
        
    Returns:
        DataFrame with permutation test results
    """
    results = []
    
    # For each agent type
    for agent in aggregated_df['agent_type'].unique():
        agent_data = aggregated_df[aggregated_df['agent_type'] == agent]
        
        # For each strategy
        for strategy in strategies:
            # Get all subjects that have data for this agent type
            subjects = agent_data['subject'].unique()
            
            # Prepare arrays for paired comparison
            strategy_values = []
            others_values = []
            
            for subject in subjects:
                subject_data = agent_data[agent_data['subject'] == subject]
                
                # Get this strategy's posterior
                this_strat = subject_data[subject_data['strategy'] == strategy]['mean_posterior'].values
                
                # Get mean of all other strategies
                other_strats = subject_data[subject_data['strategy'] != strategy]['mean_posterior'].values
                other_strat_mean = np.mean(other_strats)
                
                if len(this_strat) > 0:
                    strategy_values.append(this_strat[0])
                    others_values.append(other_strat_mean)
            
            # Only run tests if we have enough paired samples
            if len(strategy_values) >= 5:
                # Calculate observed difference
                observed_diff = np.mean(strategy_values) - np.mean(others_values)
                
                # Run permutation test
                count_greater = 0
                
                for _ in range(n_permutations):
                    # Randomly permute the labels
                    combined = strategy_values + others_values
                    np.random.shuffle(combined)
                    
                    perm_strategy = combined[:len(strategy_values)]
                    perm_others = combined[len(strategy_values):]
                    
                    # Calculate permuted difference
                    perm_diff = np.mean(perm_strategy) - np.mean(perm_others)
                    
                    # Count how many permuted differences are more extreme
                    if abs(perm_diff) >= abs(observed_diff):
                        count_greater += 1
                
                # Calculate p-value
                p_value = count_greater / n_permutations
                
                results.append({
                    'strategy': strategy,
                    'agent_type': agent,
                    'mean': np.mean(strategy_values),
                    'others_mean': np.mean(others_values),
                    'mean_difference': observed_diff,
                    'permutation_pvalue': p_value,
                    'n_subjects': len(strategy_values)
                })
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    # Get working directory
    path = os.path.dirname(os.path.abspath(__file__))
    os.chdir(path)
    
    # Ensure bayesian_results and strategies are loaded
    # This assumes you've run the Bayesian strategy model section (2.1) already
    # and have bayesian_results and strategies defined
    
    # Run the analysis
    agg_df, comparison_df = run_strategy_comparison(bayesian_results, strategies, path)
    
    # Optional: Run permutation tests for more robust statistical comparison
    perm_results = run_permutation_test(agg_df, strategies, n_permutations=1000)
    
    # # Save permutation results
    # perm_results.to_csv(os.path.join(path, "permutation_test_results.csv"), index=False)
    
    # print("\nPermutation test results saved to CSV file")

# %% 6. Test Agent Order Effect
"""=== 6. Test agent order effect ==="""
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, f_oneway, kruskal
from scipy.cluster.hierarchy import fcluster
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

def analyze_agent_order_effect(meta_cluster_df, clustering_results, bayesian_results, 
                              strategies, strategy_categories, path):
    """
    Test the effect of agent order on the strategic profiles of 4 subclusters.
    """
    print("=== Testing Agent Order Effect on 4 Subclusters ===")

    print(f"meta_cluster_df columns: {meta_cluster_df.columns.tolist()}")
    
    # 1. Extract 4 subclusters from hierarchical clustering
    subclusters_df = extract_4_subclusters(meta_cluster_df, clustering_results)
    print(f"subclusters_df columns: {subclusters_df.columns.tolist()}")

    # 2. Load agent order information from raw data
    agent_order_df = load_agent_order_data(path)
    
    # 3. Join agent order with subcluster assignments
    analysis_df = prepare_analysis_data(subclusters_df, agent_order_df, bayesian_results, strategies)
    print(f"analysis_df columns: {analysis_df.columns.tolist()}")
    
    # 4. Analyze agent order effect per cluster
    cluster_order_analysis(analysis_df, strategies, strategy_categories)
    
    # 5. Compare agent order effects across clusters
    compare_order_effects_across_clusters(analysis_df, strategies, strategy_categories)
    
    return analysis_df

def extract_4_subclusters(meta_cluster_df, clustering_results):
    """
    Extract 4 subclusters from hierarchical clustering results.
    """
    print("\n1. Extracting 4 subclusters from hierarchical clustering")
    
    linkage_matrix = clustering_results['linkage_matrix']
    
    # Get cluster labels by cutting the dendrogram at 4 clusters
    subcluster_labels = fcluster(linkage_matrix, 4, criterion='maxclust') - 1
    
    # Create DataFrame with subcluster assignments
    subclusters_df = pd.DataFrame({
        'subject': meta_cluster_df['subject'].values,
        'meta_cluster': meta_cluster_df['meta_cluster'].values,
        'subcluster': subcluster_labels
    })
    
    # Show cluster distribution
    cluster_counts = subclusters_df['subcluster'].value_counts().sort_index()
    print(f"Subcluster distribution: {dict(cluster_counts)}")
    
    # Visualize the relationship between meta-clusters and subclusters
    meta_sub_counts = subclusters_df.groupby(['meta_cluster', 'subcluster']).size().unstack(fill_value=0)
    print("\nRelationship between meta-clusters and subclusters:")
    print(meta_sub_counts)
    
    return subclusters_df

def load_agent_order_data(path):
    """
    Load agent order data from the raw data files.
    """
    print("\n2. Loading agent order data")
    
    data_path = os.path.join(path, "DATA")
    print(f"Loading from: {data_path}")
    
    # Initialize list to store agent order data
    agent_order_data = []
    
    try:
        # List all files in the directory
        files = os.listdir(data_path)
        subject_files = [f for f in files if f.endswith('.csv')]
        
        for file in subject_files:
            file_path = os.path.join(data_path, file)
            
            try:
                # Extract subject ID from filename
                subject_id = file.split('_')[1].split('.')[0] if '_' in file else file.split('.')[0]
                
                # Load subject data
                subject_df = pd.read_csv(file_path)
                
                # Extract agent order information
                if 'agent_type' in subject_df.columns and 'forest_nr' in subject_df.columns:
                    # Get first occurrence of each agent type to determine order
                    agent_order = subject_df.drop_duplicates('agent_type').sort_values('forest_nr')
                    
                    # Record the order
                    if len(agent_order) >= 3:
                        first_agent = agent_order.iloc[0]['agent_type']
                        second_agent = agent_order.iloc[1]['agent_type']
                        third_agent = agent_order.iloc[2]['agent_type']
                        
                        agent_order_data.append({
                            'subject': subject_id,
                            'first_agent': first_agent,
                            'second_agent': second_agent,
                            'third_agent': third_agent,
                            'agent_order': f"{first_agent}-{second_agent}-{third_agent}"
                        })
            except Exception as e:
                print(f"Error processing file {file}: {e}")
                
    except Exception as e:
        print(f"Error accessing data directory: {e}")
        
    # Convert to DataFrame
    if agent_order_data:
        agent_order_df = pd.DataFrame(agent_order_data)
        print(f"Loaded agent order data for {len(agent_order_df)} subjects")
        
        # Summarize agent orders
        order_counts = agent_order_df['agent_order'].value_counts()
        print("\nAgent order distribution:")
        for order, count in order_counts.items():
            print(f"  {order}: {count} subjects ({count/len(agent_order_df):.1%})")
            
        return agent_order_df
    else:
        print("No agent order data could be loaded")
        return pd.DataFrame()

def prepare_analysis_data(subclusters_df, agent_order_df, bayesian_results, strategies):
    """
    Prepare data for analysis by joining subclusters with agent order information
    and extracting relevant strategy measures.
    """
    print("\n3. Preparing analysis data")
    
    # Verify that subclusters_df has the subcluster column
    print(f"subclusters_df columns: {subclusters_df.columns.tolist()}")
    if 'subcluster' not in subclusters_df.columns:
        print("ERROR: 'subcluster' column missing from subclusters_df!")
    
    # Ensure subject IDs are in the same format before merging
    subclusters_df['subject'] = subclusters_df['subject'].astype(str)
    agent_order_df['subject'] = agent_order_df['subject'].astype(str)
    
    # Merge subcluster assignments with agent order data
    merged_df = pd.merge(subclusters_df, agent_order_df, on='subject', how='inner')
    print(f"Merged data contains {len(merged_df)} subjects")
    print(f"Merged data columns: {merged_df.columns.tolist()}")
    
    # Create a DataFrame with all strategy probabilities
    all_strategies_data = []
    
    for subject_id in merged_df['subject']:
        subject_key = f'sbj_{subject_id}'
        
        if subject_key in bayesian_results:
            # Get subject cluster info - ensure we grab this correctly
            subject_row = merged_df[merged_df['subject'] == subject_id].iloc[0]
            
            # Explicitly check for each column, don't assume it exists
            subcluster = subject_row['subcluster'] if 'subcluster' in subject_row else None
            meta_cluster = subject_row['meta_cluster'] if 'meta_cluster' in subject_row else None
            agent_order = subject_row['agent_order'] if 'agent_order' in subject_row else None
            first_agent = subject_row['first_agent'] if 'first_agent' in subject_row else None
            second_agent = subject_row['second_agent'] if 'second_agent' in subject_row else None
            third_agent = subject_row['third_agent'] if 'third_agent' in subject_row else None
            
            # For each agent type
            for agent_type in ['allC', 'allD', 'rand']:
                if agent_type in bayesian_results[subject_key]:
                    # Determine agent position
                    agent_position = None
                    if agent_type == first_agent:
                        agent_position = 1
                    elif agent_type == second_agent:
                        agent_position = 2
                    elif agent_type == third_agent:
                        agent_position = 3
                    
                    # Get final posterior probabilities
                    final_posteriors = bayesian_results[subject_key][agent_type]['posteriors'][-1]
                    
                    # Create new row with all data
                    row_data = {
                        'subject': subject_id,
                        'agent_type': agent_type,
                        'subcluster': subcluster,
                        'meta_cluster': meta_cluster,
                        'agent_order': agent_order,
                        'first_agent': first_agent,
                        'second_agent': second_agent,
                        'third_agent': third_agent,
                        'agent_position': agent_position
                    }
                    
                    # Add all strategy probabilities directly
                    for i, strategy in enumerate(strategies):
                        if i < len(final_posteriors):
                            row_data[strategy] = final_posteriors[i] * 100  # Convert to percentage
                    
                    all_strategies_data.append(row_data)
    
    # Create the final analysis DataFrame
    analysis_df = pd.DataFrame(all_strategies_data)
    
    print(f"Final analysis data contains {len(analysis_df)} subject-agent combinations")
    print(f"Strategy columns: {[col for col in analysis_df.columns if col in strategies]}")
    
    return analysis_df

def cluster_order_analysis(analysis_df, strategies, strategy_categories):
    """
    Analyze agent order effects within each cluster.
    """
    print("\n4. Analyzing agent order effect within each cluster")
    
    # Print available columns to debug
    print(f"Available columns in DataFrame: {analysis_df.columns.tolist()}")
    print(f"Strategy columns expected: {strategies}")
    
    # Create category columns by aggregating strategy probabilities
    for category, strats in strategy_categories.items():
        # Find which strategies actually exist in both the strategies list AND the DataFrame
        valid_strats = [s for s in strats if s in strategies and s in analysis_df.columns]
        
        if valid_strats:
            print(f"Creating category '{category}' from strategies: {valid_strats}")
            analysis_df[f'category_{category}'] = analysis_df[valid_strats].sum(axis=1)
        else:
            print(f"WARNING: No valid strategies found for category '{category}'")
            print(f"Expected strategies: {strats}")
            # Create empty category column to avoid errors later
            analysis_df[f'category_{category}'] = 0.0
    
    # Rest of the function remains the same...
    # Analyze each cluster separately
    for cluster in sorted(analysis_df['subcluster'].unique()):
        cluster_data = analysis_df[analysis_df['subcluster'] == cluster]
        
        print(f"\n=== Subcluster {cluster} (n={len(cluster_data['subject'].unique())}) ===")
        
        # Test order effects for each agent type
        for agent in ['allC', 'allD', 'rand']:
            agent_data = cluster_data[cluster_data['agent_type'] == agent]
            
            if len(agent_data) < 3:
                print(f"  Agent {agent}: Insufficient data for analysis")
                continue
                
            print(f"\n  Agent {agent} order effects:")
            
            # Group by agent position
            position_groups = agent_data.groupby('agent_position')
            
            if len(position_groups) <= 1:
                print(f"    All subjects saw {agent} in the same position - no order effect to test")
                continue
                
            # Run ANOVA for each strategy
            for strategy in strategies:
                if strategy in agent_data.columns:
                    try:
                        positions_data = [group[strategy].values for _, group in position_groups]
                        if all(len(data) > 0 for data in positions_data):
                            f_stat, p_val = f_oneway(*positions_data)
                            
                            if p_val < 0.05:
                                print(f"    * {strategy}: F={f_stat:.2f}, p={p_val:.4f} (SIGNIFICANT)")
                            else:
                                print(f"    {strategy}: F={f_stat:.2f}, p={p_val:.4f}")
                        else:
                            print(f"    {strategy}: Insufficient data for some positions")
                    except Exception as e:
                        print(f"    {strategy}: Analysis error - {str(e)}")
            
            # Run ANOVA for each category
            print("\n    Strategy categories:")
            for category in strategy_categories.keys():
                cat_col = f'category_{category}'
                
                if cat_col in agent_data.columns:
                    try:
                        positions_data = [group[cat_col].values for _, group in position_groups]
                        if all(len(data) > 0 for data in positions_data):
                            f_stat, p_val = f_oneway(*positions_data)
                            
                            if p_val < 0.05:
                                print(f"    * {category}: F={f_stat:.2f}, p={p_val:.4f} (SIGNIFICANT)")
                                
                                # If significant, run post-hoc test
                                posthoc = pairwise_tukeyhsd(
                                    agent_data[cat_col], 
                                    agent_data['agent_position']
                                )
                                print("\n    Post-hoc analysis:")
                                print(posthoc)
                            else:
                                print(f"    {category}: F={f_stat:.2f}, p={p_val:.4f}")
                        else:
                            print(f"    {category}: Insufficient data for some positions")
                    except Exception as e:
                        print(f"    {category}: Analysis error - {str(e)}")
        
        # Visualize differences with boxplots
        plt.figure(figsize=(15, 10))
        plt.suptitle(f'Agent Order Effects in Subcluster {cluster}', fontsize=16)
        
        # Loop through categories for boxplots
        for i, category in enumerate(strategy_categories.keys()):
            cat_col = f'category_{category}'
            
            if cat_col in cluster_data.columns:
                plt.subplot(len(strategy_categories), 1, i+1)
                
                # Create boxplot with seaborn
                sns.boxplot(
                    data=cluster_data, 
                    x='agent_type', 
                    y=cat_col, 
                    hue='agent_position',
                    palette='viridis'
                )
                
                plt.title(f'Category: {category}')
                plt.xlabel('Agent Type')
                plt.ylabel('Strategy Probability (%)')
                plt.legend(title='Agent Position')
                plt.grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.show()

def compare_order_effects_across_clusters(analysis_df, strategies, strategy_categories):
    """
    Compare how agent order effects differ across clusters.
    """
    print("\n5. Comparing agent order effects across clusters")
    
    # Print debug info about DataFrame structure
    print(f"Analysis DataFrame shape: {analysis_df.shape}")
    print(f"Analysis DataFrame columns: {analysis_df.columns.tolist()}")
    print(f"Sample of first few rows:")
    print(analysis_df.head())
    
    # Prepare data for plotting
    plt.figure(figsize=(16, 12))
    plt.suptitle("Agent Order Effects Across Subclusters", fontsize=18)
    
    # For each strategy category
    subplot_count = 0
    for i, category in enumerate(strategy_categories.keys()):
        cat_col = f'category_{category}'
        
        if cat_col in analysis_df.columns:
            subplot_count += 1
            plt.subplot(len(strategy_categories), 1, subplot_count)
            
            # Calculate order effect size for each subject
            effect_sizes = []
            
            for subject in analysis_df['subject'].unique():
                subject_data = analysis_df[analysis_df['subject'] == subject]
                
                # Need all 3 agent types to calculate effect size
                if len(subject_data) >= 3:
                    # Get max difference in category probability across agent types
                    max_val = subject_data[cat_col].max()
                    min_val = subject_data[cat_col].min()
                    effect_size = max_val - min_val
                    
                    # Extract cluster value - safer approach
                    if 'subcluster' in subject_data.columns.tolist():
                        cluster = subject_data['subcluster'].iloc[0]
                    elif 'cluster' in subject_data.columns.tolist():
                        cluster = subject_data['cluster'].iloc[0]
                    else:
                        print(f"WARNING: No cluster column found for subject {subject}")
                        print(f"Available columns: {subject_data.columns.tolist()}")
                        cluster = 0  # Default value
                    
                    effect_sizes.append({
                        'subject': subject,
                        'cluster': cluster,
                        'effect_size': effect_size
                    })
            
            if effect_sizes:
                effect_df = pd.DataFrame(effect_sizes)
                print(f"\nEffect sizes DataFrame for category '{category}':")
                print(f"Shape: {effect_df.shape}")
                print(f"Columns: {effect_df.columns.tolist()}")
                print(f"Cluster values: {effect_df['cluster'].unique()}")
                
                # Create boxplot of effect sizes by cluster
                sns.boxplot(
                    data=effect_df,
                    x='cluster',
                    y='effect_size',
                    palette='viridis'
                )
            
            if effect_sizes:  # Make sure we have data before creating DataFrame
                effect_df = pd.DataFrame(effect_sizes)
                
                # Create boxplot of effect sizes by cluster
                sns.boxplot(
                    data=effect_df,
                    x='cluster',
                    y='effect_size',
                    palette='viridis'
                )
                
                # Add individual points
                sns.stripplot(
                    data=effect_df,
                    x='cluster',
                    y='effect_size',
                    color='black',
                    alpha=0.5,
                    jitter=True
                )
                
                # Add ANOVA test result if we have enough data
                if len(effect_df['cluster'].unique()) > 1:
                    try:
                        # Make sure each cluster has at least one value
                        clusters_with_data = [
                            group['effect_size'].values 
                            for _, group in effect_df.groupby('cluster')
                            if len(group) > 0
                        ]
                        
                        if len(clusters_with_data) > 1:
                            f_stat, p_val = f_oneway(*clusters_with_data)
                            annotation = f"ANOVA: F={f_stat:.2f}, p={p_val:.4f}"
                            if p_val < 0.05:
                                annotation += " (SIGNIFICANT)"
                            plt.annotate(annotation, xy=(0.5, 0.95), xycoords='axes fraction', 
                                        ha='center', va='top', fontsize=12,
                                        bbox=dict(boxstyle='round', fc='white', alpha=0.7))
                    except Exception as e:
                        print(f"ANOVA error for {category}: {e}")
                
                plt.title(f'Agent Order Effect Size for {category}')
                plt.xlabel('Subcluster')
                plt.ylabel('Effect Size (Max - Min Probability)')
                plt.grid(True, linestyle='--', alpha=0.7)
            else:
                plt.text(0.5, 0.5, f"No effect data available for {category}", 
                        ha='center', va='center', fontsize=14)
                plt.axis('off')
        else:
            print(f"Warning: Category column '{cat_col}' not found in data")
    
    # Adjust layout if we actually created any subplots
    if subplot_count > 0:
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.show()
    else:
        plt.close()  # Close empty figure
        print("No strategy categories to plot")
    
    # Formal testing with mixed-effects model
    print("\nFormal testing of cluster differences in agent order effects:")
    
    for category in strategy_categories.keys():
        cat_col = f'category_{category}'
        
        if cat_col in analysis_df.columns:
            print(f"\nCategory: {category}")
            
            try:
                # Create model formula: category ~ C(agent_position) * C(subcluster) + (1|subject)
                formula = f"{cat_col} ~ C(agent_position) * C(subcluster)"
                
                # Fit model
                model = ols(formula, data=analysis_df).fit()
                
                # Get ANOVA table
                anova_table = sm.stats.anova_lm(model, typ=2)
                
                print("\nANOVA results:")
                print(anova_table)
                
                # Interpret interaction effect
                interaction_p = anova_table.loc["C(agent_position):C(subcluster)", "PR(>F)"]
                
                if interaction_p < 0.05:
                    print(f"\nSignificant interaction between agent position and subcluster (p={interaction_p:.4f})")
                    print("This means the agent order effect DIFFERS across subclusters")
                else:
                    print(f"\nNo significant interaction between agent position and subcluster (p={interaction_p:.4f})")
                    print("This means the agent order effect is SIMILAR across subclusters")
                    
                # Check main effects
                position_p = anova_table.loc["C(agent_position)", "PR(>F)"]
                cluster_p = anova_table.loc["C(subcluster)", "PR(>F)"]
                
                if position_p < 0.05:
                    print(f"Significant main effect of agent position (p={position_p:.4f})")
                    print("This indicates a general agent order effect regardless of cluster")
                
                if cluster_p < 0.05:
                    print(f"Significant main effect of subcluster (p={cluster_p:.4f})")
                    print("This indicates general differences between subclusters regardless of agent order")
                    
            except Exception as e:
                print(f"Could not run mixed-effects model: {e}")
    
    return

# Execute the analysis if run as a script
if __name__ == "__main__":
    # This assumes that necessary variables are already loaded
    analysis_results = analyze_agent_order_effect(
        meta_cluster_df,
        clustering_results,
        bayesian_results,
        strategies,
        strategy_categories,
        path
    )