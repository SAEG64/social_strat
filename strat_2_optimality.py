# %% # ========================================================================
# Requirements
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# from statsmodels.formula.api import ols

np.random.seed(42)
import random
random.seed(42)

path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)

# Get cleaned data
from strat_1_extract_data import dat_REV, allC_a, allD_a, rand_a

# Filtering
dat_REV = dat_REV[dat_REV['current_energy_agent'] != 0]
allC_a = allC_a[allC_a['current_energy_agent'] != 0]
allD_a = allD_a[allD_a['current_energy_agent'] != 0]
rand_a = rand_a[rand_a['current_energy_agent'] != 0]

# %% # ========================================================================
# Test accuracy of responses with optimal policy predicted by agent
# =============================================================================
import pymc as pm
import arviz as az
from sklearn.preprocessing import OneHotEncoder

# One-hot encode agent_type
dat_REV = pd.concat([allC_a, allD_a, rand_a])
encoder = OneHotEncoder(sparse_output=False)
agent_encoded = encoder.fit_transform(dat_REV[['agent_type']])
agent_encoded_df = pd.DataFrame(agent_encoded, columns=encoder.get_feature_names_out(['agent_type']))
dat_REV = pd.concat([dat_REV.reset_index(drop=True), agent_encoded_df.reset_index(drop=True)], axis=1)

# Convert agent_type to numerical variable
dat_REV['agent'] = dat_REV['agent_type'].map({'allC': 0, 'allD': 1, 'rand': 2})
dat_REV['weather_type'] = dat_REV['weather_type'].astype(int)
dat_REV['current_day'] = dat_REV['current_day'].astype(int)
# Encode group as integers
dat_REV['group_code'] = pd.Categorical(dat_REV['subj_nr']).codes

# dat_REV = dat_REV[dat_REV['OP_C'] != 0.5] # Remove rows with OP_C = 0.5 since non-binary

# Calculate difference between participant foraging and optimal policy
dat_REV['OP_diff'] = dat_REV['participant_forages'] - dat_REV['OP_C']
dat_REV['OP_diff_abs'] = abs(dat_REV['OP_diff'])
dat_REV['OP_diff'] = dat_REV['OP_diff'].astype(int)
dat_REV['OP_diff_abs'] = dat_REV['OP_diff_abs'].astype(int)
dat_REV['accuracy'] = 1-dat_REV['OP_diff_abs'].astype(int)

print("predict response accuracy with agent type")
# Bayesian logistic mixed-effects model
with pm.Model() as model:
    # Priors
    intercept = pm.Normal('Intercept', 0, sigma=10)
    slope_agent_allD = pm.Normal('Slope_agent_allD', 0, sigma=10)
    slope_agent_rand = pm.Normal('Slope_agent_rand', 0, sigma=10)
    group_effect = pm.Normal('Group_Effect', mu=0, sigma=1, shape=len(dat_REV['subj_nr'].unique()))

    # Linear model
    logits = (intercept +
            slope_agent_allD * dat_REV['agent_type_allD'].values +
            slope_agent_rand * dat_REV['agent_type_rand'].values +
            group_effect[dat_REV['group_code']])
    
    # Likelihood
    response = pm.Bernoulli('response', logit_p=logits, observed=dat_REV['accuracy'].values)
    
    # Sampling
    trace = pm.sample(1000, tune=1000, cores=4, idata_kwargs={"log_likelihood": True})

# Results
az.summary(trace)

# %% # ========================================================================
# Test interaction between OP_C, weather and agent type
# =============================================================================
print("run model: OP_C x weather x agent interaction")
with pm.Model() as interaction_model:
    # Priors
    intercept = pm.Normal('Intercept', 0, sigma=10)
    
    # Main effects
    slope_opc = pm.Normal('Slope_OPC', 0, sigma=10)
    slope_weather = pm.Normal('Slope_weather', 0, sigma=10) 
    slope_agent_allD = pm.Normal('Slope_agent_allD', 0, sigma=10)
    slope_agent_rand = pm.Normal('Slope_agent_rand', 0, sigma=10)
    
    # Two-way interactions
    interact_opc_weather = pm.Normal('Interact_OPC_weather', 0, sigma=10)
    interact_opc_allD = pm.Normal('Interact_OPC_allD', 0, sigma=10)
    interact_opc_rand = pm.Normal('Interact_OPC_rand', 0, sigma=10)
    interact_weather_allD = pm.Normal('Interact_weather_allD', 0, sigma=10)
    interact_weather_rand = pm.Normal('Interact_weather_rand', 0, sigma=10)
    
    # Three-way interactions
    interact_opc_weather_allD = pm.Normal('Interact_OPC_weather_allD', 0, sigma=10)
    interact_opc_weather_rand = pm.Normal('Interact_OPC_weather_rand', 0, sigma=10)
    
    # Random effect for group
    group_effect = pm.Normal('Group_Effect', mu=0, sigma=1, shape=len(dat_REV['subj_nr'].unique()))

    # Linear model with interactions
    logits = (intercept +
              slope_opc * dat_REV['OP_C'].values +
              slope_weather * dat_REV['weather_type'].values +
              slope_agent_allD * dat_REV['agent_type_allD'].values +
              slope_agent_rand * dat_REV['agent_type_rand'].values +
              interact_opc_weather * dat_REV['OP_C'].values * dat_REV['weather_type'].values +
              interact_opc_allD * dat_REV['OP_C'].values * dat_REV['agent_type_allD'].values +
              interact_opc_rand * dat_REV['OP_C'].values * dat_REV['agent_type_rand'].values +
              interact_weather_allD * dat_REV['weather_type'].values * dat_REV['agent_type_allD'].values +
              interact_weather_rand * dat_REV['weather_type'].values * dat_REV['agent_type_rand'].values +
              interact_opc_weather_allD * dat_REV['OP_C'].values * dat_REV['weather_type'].values * dat_REV['agent_type_allD'].values +
              interact_opc_weather_rand * dat_REV['OP_C'].values * dat_REV['weather_type'].values * dat_REV['agent_type_rand'].values +
              group_effect[dat_REV['group_code']])
    
    # Likelihood
    response = pm.Bernoulli('response', logit_p=logits, observed=dat_REV['participant_forages'].values)
    
    # Sampling
    trace_interaction = pm.sample(1000, tune=1000, cores=4, idata_kwargs={"log_likelihood": True})

# Results
print("\nModel Summary:")
print(az.summary(trace_interaction, var_names=['Slope_OPC', 'Slope_weather', 'Slope_agent_allD', 'Slope_agent_rand',
                                             'Interact_OPC_weather', 'Interact_OPC_allD', 'Interact_OPC_rand',
                                             'Interact_weather_allD', 'Interact_weather_rand',
                                             'Interact_OPC_weather_allD', 'Interact_OPC_weather_rand']))

# # %% # ========================================================================
# # Preprocess for clustering with optimality
# # =============================================================================
# import itertools
# from scipy.stats import entropy
# from tslearn.clustering import TimeSeriesKMeans
# # import numpy as np

# # Process each subject and agent type combination
# for subject in dat_REV['subj_nr'].unique():
#     for agent in dat_REV['agent_type'].unique():
#         for OP_type in dat_REV['OP_C'].unique():
#             # Filter data for current subject and agent
#             mask = (dat_REV['subj_nr'] == subject) & (dat_REV['agent_type'] == agent) & (dat_REV['OP_C'] == OP_type)
#             sub_data = dat_REV.loc[mask]
            
#             # Initialize beta parameters
#             alpha = 1  # Starting with 50/50 prior
#             beta = 1
            
#             # Update beta parameters based on agent's responses
#             estimates = []
#             alphas = []
#             betas = []
#             for response in sub_data['agent_forages']:
#                 estimates.append(alpha / (alpha + beta))
#                 alphas.append(alpha)
#                 betas.append(beta)
#                 if response == 1:
#                     alpha += 1
#                 else:
#                     beta += 1
            
#             # Update the main dataframe with beta estimates
#             dat_REV.loc[mask, 'beta_estimate'] = estimates
#             dat_REV.loc[mask, 'alphas'] = alphas
#             dat_REV.loc[mask, 'betas'] = betas

# # # Create structured time series data
# # time_series_data = []
# # subject_ids = []

# # # Extract features from binary sequences
# # sequence_features = []

# # for subject in dat_REV['subj_nr'].unique():
# #     for agent in dat_REV['agent_type'].unique():
# #         subject_data = dat_REV[(dat_REV['subj_nr'] == subject) & 
# #                              (dat_REV['agent_type'] == agent)].sort_values('current_day')
        
# #         if len(subject_data) >= 5:  # Minimum sequence length
# #             responses = subject_data['participant_forages'].values
            
# #             # Extract more meaningful features from binary sequence
# #             features = {
# #                 'mean': responses.mean(),
# #                 'run_length': np.mean([len(list(g)) for k, g in itertools.groupby(responses)]),
# #                 'switches': sum(responses[i] != responses[i-1] for i in range(1, len(responses))),
# #                 'first_response': responses[0],
# #                 'last_response': responses[-1],
# #                 'response_entropy': entropy(np.bincount(responses.astype(int)) / len(responses)),
# #                 # Add trend features or other temporal patterns
# #             }
            
# #             sequence_features.append({
# #                 'subject': subject,
# #                 'agent_type': agent,
# #                 **features
# #             })

# # # Convert to DataFrame and cluster using standard methods
# # features_df = pd.DataFrame(sequence_features)

# # # Convert to 3D array: (n_series, n_timestamps, n_features)
# # X = np.array(time_series_data[0])

# # # Apply TimeSeriesKMeans
# # n_clusters = 3  # Adjust based on your data
# # model = TimeSeriesKMeans(n_clusters=n_clusters, metric="dtw", max_iter=50)
# # labels = model.fit_predict(X)

# # # Map results back to subjects
# # results = pd.DataFrame({
# #     'subject_id': [s[0] for s in subject_ids],
# #     'agent_type': [s[1] for s in subject_ids],
# #     'cluster': labels
# # })

# import numpy as np
# from sklearn.preprocessing import StandardScaler
# from sklearn.mixture import BayesianGaussianMixture
# from sklearn.metrics import silhouette_score, silhouette_samples

# # import matplotlib.pyplot as plt
# # from sklearn.metrics import silhouette_score

# # # Standardize all numerical features
# # features_transformed = features_df.copy()
# # numeric_columns = ['mean', 'response_entropy', 'run_length', 'switches']
# # accuracy_by_participant = features_transformed.groupby(['subject', 'agent_type'])[numeric_columns].mean().unstack()
# # scaler = StandardScaler()
# # X_scaled = scaler.fit_transform(accuracy_by_participant)

# # Calculate difference between participant foraging and optimal policy
# dat_REV['OP_diff'] = dat_REV['participant_forages'] - dat_REV['OP_C']
# dat_REV['OP_diff_abs'] = abs(dat_REV['OP_diff'])
# dat_REV['OP_diff'] = dat_REV['OP_diff'].astype(int)
# dat_REV['OP_diff_abs'] = dat_REV['OP_diff_abs'].astype(int)
# dat_REV['accuracy'] = 1-dat_REV['OP_diff_abs'].astype(int)

# # Prepare data for clustering
# # ===========================
# # Calculate mean accuracy per participant per agent type
# accuracy_by_participant = dat_REV.groupby(['subj_nr', 'agent_type'])['accuracy'].mean().unstack()

# # Standardize the features
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(accuracy_by_participant)
# # X_scaled = X_scaled[:,:2].reshape(-1,1) # select agent subtype

# %% # ========================================================================
# Prep GoT modeling
# =============================================================================
# Extract learning features per subject per opponent
import pandas as pd
import numpy as np
from scipy.stats import entropy
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

# Define learning curve function
def learning_curve(x, a, b, c):
    """a: asymptote, b: steepness, c: initial value"""
    return a - (a - c) * np.exp(-b * x)

# Extract data per subject per opponent
strat_proportions = []
strat_movesinclus = []  # To store learning curve parameters per subject/opponent

for subject in dat_REV['subj_nr'].unique():
    for agent in dat_REV['agent_type'].unique():
        # Get this subject's data with this opponent
        subject_data = dat_REV[(dat_REV['subj_nr'] == subject) & 
                              (dat_REV['agent_type'] == agent)].sort_values('current_day')
    

        # Initialize requirements for modeling
        # ==================================
        responses = subject_data['participant_forages'].values
        opponent_moves = subject_data['agent_forages'].values
        opportunities = 0

        all_c_move = [1]  # Always cooperate
        all_d_move = [0]  # Always defect
        rand_move = [0.5]  # Random/mixed strategy
        flip_move = [1]  # Flip-flop strategy
        tft_move = [1]    # Initialize TFT
        gtft_move = [1]   # Initialize GTFT
        ntft_move = [1]   # Initialize NTFT
        stft_move = [0]   # STFT initial defection
        grim_move = [1]   # Initialize Grim trigger
        soft_grim_move = [1]  # Initialize Soft Grim trigger
        ws_ls_move = [0.5]  # Initialize WSLS
        grad_move = [1]   # Initialize Gradual retaliation

        # Counters for overall strategy proportions
        all_c_prop = np.mean(responses == 1)  # Always cooperate
        all_d_prop = np.mean(responses == 0)  # Always defect
        rand_prop = entropy([all_d_prop, all_c_prop], base=2)  # choice entropy ~ randomness
        flip_count = 0  # Flip-flop strategy
        tft_count = 0   # Counter for TFT
        stft_count = 0  # Counter for STFT
        gtft_count = 0  # Counter for GTFT
        ntft_count = 0  # Counter for NTFT
        grim_triggered = False  # Flag for Grim trigger
        grim_count = 0          # Counter for Grim trigger
        soft_grim_triggered = False # Flag for Soft Grim trigger
        soft_grim_count = 0        # Counter for Soft Grim trigger
        ws_ls_count = 0 # Counter for WSLS
        grad_count = 0  # Counter for Gradual retaliation
        defection_count = 0  # Counter for opponent's defections
        retaliation_level = 0  # Current level of retaliation
        
        # Compute strategy match and model responses
        # ==========================================
        for i in range(1, len(responses)):

            opportunities += 1
            
            # TFT: copy opponent's last move
            if i == 1 and responses[i-1] == 1:  # First move should be cooperation
                tft_count += 1
            if responses[i] == opponent_moves[i-1]:
                tft_count += 1

            # NTFT: like TFT but with 10% random moves
            if i == 1 and responses[i-1] == 1:
                ntft_count += 0.9
            if responses[i] == opponent_moves[i-1] and responses[i] == 1:
                ntft_count += 0.9
            if responses[i] == opponent_moves[i-1] and responses[i] == 0:
                ntft_count += 0.1
            if responses[i] != opponent_moves[i-1] and responses[i] == 1:
                ntft_count += 0.1
            if responses[i] != opponent_moves[i-1] and responses[i] == 0:
                ntft_count += 0.9
            # if i == 1 and responses[i-1] == 1 or i == 1 and responses[i-1] != 1 and np.random.random() < 0.1:  # First move cooperation with noise
            #     ntft_count += 1
            # if responses[i] == opponent_moves[i-1] or responses[i] != opponent_moves[i-1] and np.random.random() < 0.1:
            #     ntft_count += 1

            # STFT: copy opponent's last move, but start with defection
            if i == 1 and responses[i-1] == 0:  # First move should be defection
                stft_count += 1
            elif i > 1 and responses[i] == opponent_moves[i-1]:
                stft_count += 1

            # GTFT: like TFT but forgives with 1/3 probability
            if i == 1 and responses[i-1] == 1:  # First move should be cooperation
                gtft_count += 1
            if opponent_moves[i-1] == 1 and responses[i] == 1:
                gtft_count += 1
            if opponent_moves[i-1] == 0:
                gtft_count += 1/3
            # if responses[i] == opponent_moves[i-1] or (opponent_moves[i-1] == 0 and responses[i] == 1 and np.random.random() < 1/3):
            #     gtft_count += 1

            # Grim Trigger: cooperate until opponent defects, then always defect
            if i == 1 and responses[i-1] == 1:  # First move should be cooperation
                grim_count += 1
            if not grim_triggered:
                if opponent_moves[i-1] == 0:  # Opponent defected
                    grim_triggered = True
            expected_grim_response = 1 if not grim_triggered else 0
            if responses[i] == expected_grim_response:
                grim_count += 1

            # Soft Grim: like Grim but returns to cooperation with 1/3 probability
            if i == 1 and responses[i-1] == 1:  # First move should be cooperation
                soft_grim_count += 1
            if not soft_grim_triggered:
                if opponent_moves[i-1] == 0:
                    soft_grim_triggered = True
            expected_soft_grim_response = 1 if not soft_grim_triggered or np.random.random() < 1/3 else 0
            soft_grim_triggered = False if expected_soft_grim_response == 1 else soft_grim_triggered
            if soft_grim_triggered and responses[i] == 1:
                soft_grim_count += 1/3
            # if responses[i] == expected_soft_grim_response:
            #     soft_grim_count += 1

            # WSLS: Win-stay, lose-shift
            if i == 1 and responses[i-1] == 1:  # First move should be cooperation
                ws_ls_count += 1
            if opponent_moves[i-1] == 1:  # Win (opponent cooperated)
                if responses[i] == responses[i-1]:
                    ws_ls_count += 1
            if opponent_moves[i-1] == 0:  # Lose (opponent defected)
                if responses[i] != responses[i-1]:
                    ws_ls_count += 1

            # Gradual: Increase defection probability with each opponent defection
            if i == 1 and responses[i-1] == 1:  # First move should be cooperation
                grad_count += 1
            if opponent_moves[i-1] == 0:
                defection_count += 1
                retaliation_level = 1 - np.exp(-(defection_count / 3))  # Asymptotically approaches 1
            if opponent_moves[i-1] == 1:
                defection_count -= 1
                retaliation_level = retaliation_level * 0.7  # Exponential decay towards 0
            defection_count = np.clip(defection_count, 0, None)
            expected_defection = int(np.random.random() < retaliation_level)
            grad_count += 1-expected_defection 
            # if expected_defection == responses[i]:
            #     grad_count += 1
            
            # Flip-flop strategy
            if i == 1:
                flip_count += 1
            if responses[i] != responses[i-1]:
                flip_count += 1
            
            # Models
            all_c_move.append(1)  # Always cooperate
            all_d_move.append(0)  # Always defect
            rand_move.append(0.5)  # Random/mixed strategy
            tft_move.append(opponent_moves[i-1])    # TFT
            stft_move.append(opponent_moves[i-1])   # STFT
            ntft_move.append(0.1)   # NTFT
            gtft_move.append(opponent_moves[i-1])   # GTFT
            grim_move.append(1) # Grim trigger
            soft_grim_move.append(1) # Soft Grim trigger
            ws_ls_move.append(1-responses[i-1]) # WSLS opposite of before
            grad_move.append(1-retaliation_level)  # Gradual retaliation
            flip_move.append(1-responses[i-1])  # Flip-flop strategy

            if opponent_moves[i-1] == 1:    # NTFT with 90% copying
                ntft_move[-1] = 0.9
            
            if opponent_moves[i-1] == 0:    # SGTFT with 1/3 forgiveness
                gtft_move[-1] = 1/3
                
            if 0 in opponent_moves[:i-1]:   # Grim trigger
                grim_move[-1] = 0

            if 0 in opponent_moves[:i-1] and responses[-1] != 1:  # Soft Grim trigger 1/3 forgiveness
                soft_grim_move[-1] = 1/3

            if opponent_moves[i-1] == 1:  # WSLS stay
                ws_ls_move[-1] = responses[i-1]

        # Add model moves to data
        subject_data['all_c_move'] = all_c_move
        subject_data['all_d_move'] = all_d_move
        subject_data['rand_move'] = rand_move
        subject_data['tft_move'] = tft_move
        subject_data['stft_move'] = stft_move
        subject_data['gtft_move'] = gtft_move
        subject_data['ntft_move'] = ntft_move
        subject_data['grim_move'] = grim_move
        subject_data['soft_grim_move'] = soft_grim_move
        subject_data['ws_ls_move'] = ws_ls_move
        subject_data['gradual_move'] = grad_move
        subject_data['flip_flop_move'] = flip_move
        strat_movesinclus.append(subject_data)

        # Calculate GoT overall proportions
        tft_proportion = tft_count / max(opportunities, 1)
        stft_proportion = stft_count / max(opportunities, 1)
        gtft_proportion = gtft_count / max(opportunities, 1)
        ntft_proportion = ntft_count / max(opportunities, 1)
        grim_proportion = grim_count / max(opportunities, 1)
        soft_grim_proportion = soft_grim_count / max(opportunities, 1)
        ws_ls_proportion = ws_ls_count / max(opportunities, 1)
        grad_proportion = grad_count / max(opportunities, 1)

        # Save strategy proportions
        strat_overlaps = {
            f'subject': subject,
            f'all_c_{agent}': all_c_prop,  # Always cooperate
            f'all_d_{agent}': all_d_prop,  # Always defect
            f'random_{agent}': rand_prop,  # Random/mixed strategy
            f'tft_{agent}': tft_proportion,
            f'stft_{agent}': stft_proportion,
            f'gtft_{agent}': gtft_proportion,
            f'ntft_{agent}': ntft_proportion,
            f'grim_{agent}': grim_proportion,
            f'soft_grim_{agent}': soft_grim_proportion, 
            f'ws_ls_{agent}': ws_ls_proportion,
            f'gradual_{agent}': grad_proportion,
            f'flip_flop_{agent}': flip_count / opportunities
        }
        strat_proportions.append(strat_overlaps)

# Combine individual rows into a single row per subject
strat_props_df = pd.DataFrame(strat_proportions).groupby('subject').first().reset_index()
strat_models_df = pd.concat(strat_movesinclus)

# Preprocess proportions for clustering
# =====================================
accuracy_by_participant = strat_props_df.iloc[:,1:]
accuracy_by_participant = accuracy_by_participant[['all_c_allC', 'all_d_allC', 'random_allC', 'tft_allC', 'grim_allC', 'soft_grim_allC', 'ws_ls_allC', 'gradual_allC', 'flip_flop_allC',
                       'all_c_allD', 'all_d_allD', 'random_allD', 'tft_allD', 'grim_allD', 'soft_grim_allD', 'ws_ls_allD', 'gradual_allD', 'flip_flop_allD',
                       'all_c_rand', 'all_d_rand', 'random_rand', 'tft_rand', 'grim_rand', 'soft_grim_rand', 'ws_ls_rand', 'gradual_rand', 'flip_flop_rand']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(accuracy_by_participant)
# X_scaled = accuracy_by_participant
# print(X_scaled)

# # %% # ========================================================================
# # Bayesian Gaussian mixture model for clustering
# # =============================================================================
# from sklearn.mixture import BayesianGaussianMixture
# from sklearn.metrics import silhouette_score, silhouette_samples

# # Evalueate optimal number of components
# # ======================================
# max_components = 10
# silhouette_scores = []
# model_scores = []

# for n in range(2, max_components + 1):
#     # Fit BGM
#     bgm = BayesianGaussianMixture(
#         tol=1e-4,
#         # reg_covar=1e-3,
#         # init_params="kmeans", 
#         n_components=n, random_state=42,
#         # max_iter=1000,  # Increased from default 100
#         weight_concentration_prior_type='dirichlet_distribution',
#         covariance_type='tied',
#         n_init=10
#         )
#     labels = bgm.fit_predict(X_scaled)
    
#     # Calculate silhouette score
#     sil_score = silhouette_score(X_scaled, labels)
#     silhouette_scores.append(sil_score)
#     print(f'Silhouette Score: {sil_score:.10f}')
    
#     # Store model score (lower bound)
#     model_scores.append(bgm.score(X_scaled))

# # Plot silhouette scores
# plt.figure(figsize=(12, 5))
# plt.subplot(1, 2, 1)
# plt.plot(range(2, max_components + 1), silhouette_scores, marker='o')
# plt.xlabel('Number of components')
# plt.ylabel('Silhouette score')
# plt.title('Silhouette Analysis')

# plt.subplot(1, 2, 2)
# plt.plot(range(2, max_components + 1), model_scores, marker='o')
# plt.xlabel('Number of components')
# plt.ylabel('Model score (log-likelihood)')
# plt.title('Model Score Analysis')
# plt.tight_layout()
# plt.show()

# # Cluster evaluation
# # ==================
# # Select optimal number of components based on silhouette score
# optimal_components = silhouette_scores.index(max(silhouette_scores)) + 2
# print(f"\nOptimal number of components according to silhouette scores: {optimal_components}")
# # optimal_components = 2 # fix number of components for exploration

# # Fit final mixture model
# final_bgm = BayesianGaussianMixture(
#     tol=1e-4,
#     # reg_covar=1e-3,
#     # init_params="kmeans",
#     n_components=optimal_components, random_state=42,
#     # max_iter=1000,  # Increased from default 100
#     weight_concentration_prior_type='dirichlet_distribution',
#     covariance_type='tied',
#     n_init=10
#     )
# # labels = final_bgm.fit_predict(X_scaled)
    
# final_bgm.fit(X_scaled)
# cluster_labels = final_bgm.predict(X_scaled)
# cluster_probs = final_bgm.predict_proba(X_scaled)

# # Add cluster labels and probabilities to original data
# accuracy_by_participant['Cluster'] = cluster_labels
# for i in range(optimal_components):
#     accuracy_by_participant[f'Prob_Cluster_{i}'] = cluster_probs[:, i]

# # Calculate effective number of components
# weights = final_bgm.weights_
# effective_components = len(weights[weights > 0.01])  # threshold at 1%
# print(f"Effective number of components: {effective_components}")

# # Analyze clusters
# # ================
# # Calculate cluster centers
# cluster_centers = pd.DataFrame(
#     scaler.inverse_transform(final_bgm.means_),
#     columns=accuracy_by_participant.columns[-optimal_components:]  # exclude cluster and probability columns
# )

# # Print cluster characteristics
# print("\nCluster Centers (mean accuracy per agent type):")
# print(cluster_centers)

# # Visualize clusters with uncertainty
# # ===================================
# # Create 3D scatter plot
# fig = plt.figure(figsize=(12, 8))
# ax = fig.add_subplot(111, projection='3d')

# # Plot the points
# scatter = ax.scatter(accuracy_by_participant['allC'], 
#                     accuracy_by_participant['allD'],
#                     accuracy_by_participant['rand'],
#                     c=cluster_labels,
#                     alpha=cluster_probs.max(axis=1),  # transparency based on assignment probability
#                     cmap='viridis')

# # Add colorbar
# plt.colorbar(scatter)

# # Labels and title
# ax.set_xlabel('Accuracy with AllC Agent')
# ax.set_ylabel('Accuracy with AllD Agent')
# ax.set_zlabel('Accuracy with Random Agent')
# plt.title('3D Visualization of Participant Clusters\n(opacity indicates cluster assignment certainty)')

# # Adjust viewing angle for better visualization
# ax.view_init(elev=20, azim=45)
# plt.show()

# plt.figure(figsize=(10, 6))
# scatter = plt.scatter(accuracy_by_participant['allD'], 
#                      accuracy_by_participant['rand'],
#                      c=cluster_labels,
#                      alpha=cluster_probs.max(axis=1),  # transparency based on assignment probability
#                      cmap='viridis')
# plt.colorbar(scatter)
# plt.title('Participant Clusters based on Optimality against Different Agents\n(opacity indicates cluster assignment certainty)')
# plt.xlabel('Accuracy with AllC Agent')
# plt.ylabel('Accuracy with AllD Agent')
# plt.show()

# # Count participants per cluster
# print("\nNumber of participants per cluster:")
# print(accuracy_by_participant['Cluster'].value_counts().sort_index())

# # Detailed cluster analysis
# print("\nCluster characteristics:")
# for i in range(effective_components):
#     cluster_mask = accuracy_by_participant['Cluster'] == i
#     cluster_data = accuracy_by_participant[cluster_mask]
#     print(f"\nCluster {i}:")
#     print("Mean accuracy per agent type:")
#     print(cluster_data[['allC', 'allD', 'rand']].mean())
#     print("Standard deviation:")
#     print(cluster_data[['allC', 'allD', 'rand']].std())
#     print(f"Average probability of assignment to this cluster: {cluster_data[f'Prob_Cluster_{i}'].mean():.3f}")

#     # Calculate per-cluster silhouette scores
#     # =======================================
#     # Get silhouette scores for each sample
#     silhouette_vals = silhouette_samples(X_scaled, cluster_labels)

#     # Calculate mean silhouette score per cluster
#     cluster_silhouette_scores = {}
#     for i in range(effective_components):
#         cluster_mask = cluster_labels == i
#         if sum(cluster_mask) > 1:  # Only calculate if cluster has more than 1 sample
#             cluster_silhouette_scores[i] = silhouette_vals[cluster_mask].mean()

#     print("\nMean silhouette scores per cluster:")
#     for cluster, score in cluster_silhouette_scores.items():
#         print(f"Cluster {cluster}: {score:.3f}")

# # Custer diagnostics
# # ==================
# # # Plot silhouette scores per cluster
# plt.figure(figsize=(10, 6))
# for i in range(effective_components):
#     cluster_mask = cluster_labels == i
#     if sum(cluster_mask) > 1:
#         plt.hist(silhouette_vals[cluster_mask], alpha=0.5, label=f'Cluster {i}')

# plt.axvline(x=np.mean(silhouette_vals), color='r', linestyle='--', label='Overall mean')
# plt.xlabel('Silhouette score')
# plt.ylabel('Count')
# plt.title('Distribution of Silhouette Scores by Cluster')
# plt.legend()
# plt.show()

# # Check covariance matrix across clusters
# print("Covariances of BGMM components:")
# print(bgm.covariances_)

# # Get the soft assignments (responsibilities)
# cluster_probs = bgm.predict_proba(X_scaled)
# # Compute how many points are assigned significantly to each cluster
# assigned_counts = (cluster_probs > 0.5).sum(axis=0)  # Count strong assignments
# print("Points assigned per cluster:", assigned_counts)

# # Check silhouette score stability across different sample sizes
# print("\nChecking silhouette score stability across different sample sizes...")
# n_iterations = 10  # Number of random samples to try for each size
# sample_proportions = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # Different sample sizes to try
# stability_scores = {n: [] for n in sample_proportions}
# for prop in sample_proportions:
#     n_samples = int(len(X_scaled) * prop)
    
#     for _ in range(n_iterations):
#         # Randomly sample subjects
#         sample_indices = np.random.choice(len(X_scaled), size=n_samples, replace=False)
#         X_sample = X_scaled[sample_indices]
        
#         # Fit BGM and get silhouette scores
#         bgm_sample = BayesianGaussianMixture(
#             n_components=optimal_components, 
#             random_state=42,
#             weight_concentration_prior_type='dirichlet_distribution',
#             covariance_type='tied')
        
#         labels_sample = bgm_sample.fit_predict(X_sample)
        
#         if len(np.unique(labels_sample)) > 1:  # Only calculate if more than one cluster
#             sil_score = silhouette_score(X_sample, labels_sample)
#             stability_scores[prop].append(sil_score)
# # Plot stability results
# plt.figure(figsize=(10, 6))
# plt.boxplot([stability_scores[prop] for prop in sample_proportions])
# plt.xticks(range(1, len(sample_proportions) + 1), [f'{int(p*100)}%' for p in sample_proportions])
# plt.xlabel('Sample Size (% of total subjects)')
# plt.ylabel('Silhouette Score')
# plt.title('Silhouette Score Stability Across Different Sample Sizes')
# plt.show()

# # Print statistics
# print("\nSilhouette Score Statistics:")
# for prop in sample_proportions:
#     scores = stability_scores[prop]
#     print(f"\nSample size {int(prop*100)}%:")
#     print(f"Mean: {np.mean(scores):.3f}")
#     print(f"Std: {np.std(scores):.3f}")

# %% # ========================================================================
# Use hierarchical Bayesian modeling for strategy analysis
# =============================================================================
import pymc as pm
import numpy as np
import arviz as az
import pandas as pd

strategies = [
    'rand',     # Random
    'all_c',    # Always cooperate
    'all_d',    # Always defect
    'tft',      # TFT
    # 'stft',     # STFT
    'gtft',     # GTFT
    'ntft',     # NTFT
    'grim',     # Grim trigger
    'soft_grim',# Soft Grim trigger
    'ws_ls',    # WSLS
    'gradual',  # Gradual retaliation
    'flip_flop' # Flip-flop strategy   
]

def fit_hierarchical_strategy_model(subject_data, strategies): 
    """
    Hierarchical Bayesian model for strategy likelihoods across time
    """
    # Extract data
    responses = subject_data['participant_forages'].values
    # opponent_moves = subject_data['agent_forages'].values
    n_trials = len(responses)
    n_strategies = len(strategies)
    
    # Create strategy prediction matrix [trial × strategy]
    strategy_predictions = np.zeros((n_trials, n_strategies))
    for i, strat in enumerate(strategies):
        col = f"{strat}_move"
        if col in subject_data.columns:
            strategy_predictions[:, i] = subject_data[col].values
    
    # Remove first trial (no history yet)
    responses = responses[1:]
    strategy_predictions = strategy_predictions[1:, :]
    
    with pm.Model() as strategy_model:
        # Group-level priors for strategy adherence
        adherence = pm.Beta('adherence', alpha=5, beta=1)  # Assumed adherence
        adherence_kappa = pm.Gamma('adherence_kappa', alpha=0.5, beta=0.05)  # Concentration parameter
        
        # Subject-level strategy adherence (how strictly they follow strategies)
        adherence = pm.Beta('adherence', 
                           alpha=adherence * adherence_kappa,
                           beta=(1 - adherence) * adherence_kappa)
        
        
        # Initial strategy distribution
        strategy_probs = pm.Dirichlet('strategy_probs', a=np.ones(n_strategies))
        
        # Hidden state sequence (which strategy is being used at each trial)
        strategy_states = pm.Categorical('strategy_states',
                                       p=strategy_probs,
                                       shape=n_trials-1)
        
        # Likelihood of responses given strategy
        strategies_matrix = pm.math.stack([strategy_predictions[:, i] for i in range(n_strategies)], axis=1)
        p_cooperation = pm.Deterministic('p_cooperation',
                                        adherence * strategies_matrix[np.arange(n_trials-1), strategy_states] + 
                                        (1 - adherence) * 0.5)  # Reversion to random choice
        
        # Observe responses
        obs = pm.Bernoulli('obs', p=p_cooperation, observed=responses)
        
        # Sample from posterior
        trace = pm.sample(2000, tune=1000, chains=4, return_inferencedata=True)
        
    return trace, strategy_model

# Apply to a single subject-agent pair
subject_id = 7  # Change to subject of interest
agent_type = 'rand'  # Change to agent of interest

# Filter data for this subject-agent pair
subject_data = strat_models_df[(strat_models_df['subj_nr'] == subject_id) & 
                              (strat_models_df['agent_type'] == agent_type)]

# Fit hierarchical model
trace, model = fit_hierarchical_strategy_model(subject_data, strategies)

# Analyze results
az.summary(trace, var_names=['adherence', 'strategy_probs'])

# Strategy states across MCMC samples
strategy_states_samples = az.extract(trace).strategy_states

# Calculate probability of each strategy at each trial
n_strategies = len(strategies)
strategy_probs = np.zeros((subject_data.shape[0]-1, n_strategies))  # trials × strategies

# For each strategy, count how often it appears in the posterior samples
for strategy_idx in range(n_strategies):
    strategy_probs[:, strategy_idx] = np.array(np.mean(strategy_states_samples == strategy_idx, axis=1))

# Get actual responses
responses = subject_data['participant_forages'].values[1:]
opponent_moves = subject_data['agent_forages'].values[1:]

# Plot strategy state over time
plt.figure(figsize=(12, 6))
plt.imshow(strategy_probs.T, aspect='auto', cmap='viridis')
plt.colorbar(label='Probability')
plt.yticks(range(len(strategies)), strategies)
plt.xlabel('Trial')
plt.ylabel('Strategy')
plt.title(f'Strategy Evolution for Subject {subject_id}, Agent {agent_type}')
plt.show()

# Get the most probable strategy at each trial
dominant_strategies = np.argmax(strategy_probs, axis=1)

# Convert strategy indices to strategy names
dominant_strategy_names = [strategies[idx] for idx in dominant_strategies]

# Get unique strategies that were dominant at any point
unique_dominant_strategies = list(set(dominant_strategy_names))
ordered_strategies = []
for idx in range(len(dominant_strategies)):
    strategy = strategies[dominant_strategies[idx]]
    if strategy not in ordered_strategies:
        ordered_strategies.append(strategy)
print("\nStrategies ordered by first appearance:")
print(ordered_strategies)
# print("\nUnique dominant strategies:")
# print(unique_dominant_strategies)

# %% ========================================================================
# Adherence analysis
# ===========================================================================
def markov_chain_model(subject_data, strategies):
    """
    Hierarchical Bayesian model with Markov transitions between strategies
    """
    # Extract data
    responses = subject_data['participant_forages'].values
    n_trials = len(responses)
    n_strategies = len(strategies)
    
    # Create strategy prediction matrix 
    strategy_predictions = np.zeros((n_trials, n_strategies))
    for i, strat in enumerate(strategies):
        col = f"{strat}_move"
        if col in subject_data.columns:
            strategy_predictions[:, i] = subject_data[col].values
    
    # Remove first trial
    responses = responses[1:]
    strategy_predictions = strategy_predictions[1:, :]
    n_trials = len(responses)
    
    with pm.Model() as markov_chain:
        # Adherence parameter (how strictly they follow strategies)
        adherence = pm.Beta('adherence', alpha=5, beta=1)
        
        # Define the base transition matrix
        # diag_strength = 10  # How strongly to favor staying with same strategy
        alpha_matrix = np.ones((n_strategies, n_strategies))
        # np.fill_diagonal(alpha_matrix, diag_strength)  # Fixed value for diagonal

        # Define strategy posteriors as Markov chain transitions
        # ======================================================
        # Transition probabilities between strategies
        trans_probs = pm.Dirichlet('trans_probs', 
                                    a=alpha_matrix)
        
        # Initial strategy probabilities for first trial
        initial_probs = pm.Dirichlet('initial_probs', a=np.ones(n_strategies))
        
        # First strategy state
        strategy_states = [pm.Categorical('s_0', p=initial_probs)]
        
        # Remaining strategies with Markov transitions
        for t in range(1, n_trials):
            # Previous state determines transition probabilities for current state
            prev_state = strategy_states[-1]
            
            # Current state depends on previous state via transition matrix
            curr_state = pm.Categorical(f's_{t}', 
                                     p=trans_probs[prev_state])
            
            strategy_states.append(curr_state)
        
        # Model adherent strategy p cooperations
        # ======================================
        # Likelihood of responses given strategies
        strategies_matrix = pm.math.stack([strategy_predictions[:, i] for i in range(n_strategies)], axis=1)
        
        # Calculate probability of cooperation for each trial based on strategy
        p_cooperation = []
        
        for t in range(n_trials):
            # Get strategy for this trial
            strat = strategy_states[t]
            
            # Get prediction for that strategy
            pred = strategies_matrix[t, strat]
            
            # Apply adherence parameter
            p_coop = adherence * pred + (1 - adherence) * 0.5
            p_cooperation.append(p_coop)
        
        # Stack probabilities
        p_cooperation = pm.math.stack(p_cooperation)
        
        # Observe responses
        obs = pm.Bernoulli('obs', p=p_cooperation, observed=responses)
        
        # Sample from posterior
        trace = pm.sample(2000, tune=1000, chains=4, return_inferencedata=True)
        
    return trace, markov_chain

mc_trace, mc_model = markov_chain_model(subject_data, strategies)

# Analyze results
az.summary(mc_trace, var_names=['trans_probs', 'initial_probs'])

# General strategy stickiness for all strategies
# ==============================================
stickiness_per_strategy = []

# Extract diagonal elements (staying probabilities)
trans_matrix = az.extract(mc_trace).trans_probs.mean(axis=0)

# For each strategy
for i in range(len(strategies)):
    # The diagonal element is the stickiness for this strategy
    strategy_stickiness = trans_matrix[i, i]
    stickiness_per_strategy.append({
        'strategy': strategies[i],
        'stickiness': strategy_stickiness
    })

# Print results sorted by stickiness
for s in sorted(stickiness_per_strategy, key=lambda x: x['stickiness'], reverse=True):
    print(f"{s['strategy']}: {s['stickiness']:.3f}")

# Get adherence measured by previous trials
# =========================================
# Get strategy states across all MCMC samples
strategy_states_samples = az.extract(trace).strategy_states  # Shape: (n_samples, n_trials)

# Calculate most likely strategy at each trial
most_likely_strategies = np.zeros(strategy_states_samples.shape[1], dtype=int)
for t in range(strategy_states_samples.shape[1]):
    strategy_counts = np.bincount(strategy_states_samples[:, t].astype(int))
    most_likely_strategies[t] = np.argmax(strategy_counts)

# Calculate how often the subject sticks with their previous strategy
stayed_with_strategy = np.zeros(len(most_likely_strategies)-1)
for t in range(len(most_likely_strategies)-1):
    prev_strategy = most_likely_strategies[t]
    current_strategy = most_likely_strategies[t+1]
    stayed_with_strategy[t] = prev_strategy == current_strategy

# Overall empirical stickiness
empirical_stickiness = stayed_with_strategy.mean()
print(f"Empirical strategy stickiness: {empirical_stickiness:.3f}")

# Stickiness per strategy
strategy_specific_stickiness = {}
for strategy_idx in range(len(strategies)):
    # Only consider trials where this strategy was used
    strategy_trials = np.where(most_likely_strategies[:-1] == strategy_idx)[0]
    if len(strategy_trials) > 0:
        # Calculate stickiness for this specific strategy
        stickiness = stayed_with_strategy[strategy_trials].mean()
        strategy_specific_stickiness[strategies[strategy_idx]] = stickiness

# Print strategy-specific stickiness
print("\nStickiness by strategy:")
for strategy, stickiness in sorted(strategy_specific_stickiness.items(), 
                                  key=lambda x: x[1], reverse=True):
    print(f"{strategy}: {stickiness:.3f}")

# %% # ========================================================================
# Bayesian network for latent states
# =============================================================================
import pgmpy