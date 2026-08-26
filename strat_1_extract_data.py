#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 15 11:38:50 2023

@author: sergej
"""

# %% ==========================================================================
# Requirements and sample selection
# =============================================================================

import pandas as pd
import numpy as np
import glob
import os
import re

path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)

# -----------------------------------------------------------------------------
# Select dataset
# -----------------------------------------------------------------------------

# Choose:
# "pilot"
# "replication"

sample = "replication"

if sample not in ["pilot", "replication"]:
    raise ValueError(
        "sample must be either 'pilot' or 'replication'"
    )

# Pseudonymized, preprocessed data
data_path = os.path.join(
    path,
    "DATA_FIN",
    sample
)

if not os.path.isdir(data_path):
    raise FileNotFoundError(
        f"Data folder does not exist: {data_path}"
    )

print("=" * 60)
print(f"Loading {sample.upper()} sample")
print(f"Data path: {data_path}")
print("=" * 60)


# %% ==========================================================================
# Load preprocessed participant data
# =============================================================================

datal = []
names = []
survi = []
trial_report = []

# Get all participant CSV files
files = sorted(
    glob.glob(
        os.path.join(data_path, "*.csv")
    )
)

if len(files) == 0:
    raise FileNotFoundError(
        f"No CSV files found in {data_path}"
    )


for sid, fle in enumerate(files, start=1):

    filename = os.path.basename(fle)

    # -------------------------------------------------------------------------
    # Extract pseudonym from filename
    # e.g. pilot_001 or replication_001
    # -------------------------------------------------------------------------

    match = re.search(
        rf"{sample}_\d+",
        filename
    )

    if match is None:
        print(
            f"Skipping file without valid {sample} pseudonym: "
            f"{filename}"
        )
        continue

    sbj = match.group(0)

    # -------------------------------------------------------------------------
    # Read already-preprocessed participant data
    # -------------------------------------------------------------------------

    dat = pd.read_csv(fle)

    # Explicitly store pseudonymous participant ID
    dat["subject_id"] = sbj

    # Numerical subject index used by existing analyses
    dat["subj_nr"] = sid

    # Store subject
    names.append(sbj)

    # -------------------------------------------------------------------------
    # Basic reporting
    # -------------------------------------------------------------------------

    trial_report.append({
        "participant": sbj,
        "experimental_trials": len(dat),
        "missing_choices":
            dat["participant_forages"].isna().sum()
    })

    # -------------------------------------------------------------------------
    # Survival counts
    # -------------------------------------------------------------------------

    succ = {
        "subj_nr": [sid, sid, sid],
        "agent_type": ["rand", "allC", "allD"],
        "reward": [
            len(
                dat[
                    (dat["current_day"] == 3)
                    & (dat["new_state_participant"] != 0)
                    & (dat["agent_type"] == "rand")
                ]
            ),
            len(
                dat[
                    (dat["current_day"] == 3)
                    & (dat["new_state_participant"] != 0)
                    & (dat["agent_type"] == "allC")
                ]
            ),
            len(
                dat[
                    (dat["current_day"] == 3)
                    & (dat["new_state_participant"] != 0)
                    & (dat["agent_type"] == "allD")
                ]
            )
        ]
    }

    survi.append(succ)

    # Add participant dataframe to combined dataset
    datal.append(dat)


# -----------------------------------------------------------------------------
# Combine subjects
# -----------------------------------------------------------------------------

if len(datal) == 0:
    raise RuntimeError(
        f"No valid {sample} participant files were loaded."
    )

datall = pd.concat(
    datal,
    axis=0
).reset_index(drop=True)

datall = datall.ffill().infer_objects()


# -----------------------------------------------------------------------------
# Dataset overview
# -----------------------------------------------------------------------------

print()
print("=" * 60)
print(f"{sample.upper()} DATASET")
print("=" * 60)

print(f"Participants loaded: {len(names)}")
print(f"Rows loaded: {len(datall)}")

if len(trial_report) > 0:

    report_df = pd.DataFrame(trial_report)

    print(
        "Missing responses: "
        f"{report_df['missing_choices'].sum()}"
    )

print("=" * 60)

# %% ==========================================================================
# Final trial inclusion for computational analyses
# =============================================================================

n_before_agent_death_filter = len(datall)

excluded_agent_dead = datall["current_energy_agent"] == 0
n_agent_dead_excluded = excluded_agent_dead.sum()

datall = datall.loc[~excluded_agent_dead].copy()

n_final_analysis_trials = len(datall)

trials_per_subject = (
    datall.groupby("subj_nr")
          .size()
)

print("\n" + "=" * 60)
print("TASK COMPLETION AND TRIAL INCLUSION")
print("=" * 60)
print(f"Complete participants included: {len(names)}")
print()
print(f"Experimental trials before analysis filter: "
      f"{n_before_agent_death_filter}")
print(f"Trials excluded because agent energy = 0: "
      f"{n_agent_dead_excluded}")
print(f"Final analysis trials: {n_final_analysis_trials}")
print()
print(
    "Final trials per participant: "
    f"M = {trials_per_subject.mean():.2f}, "
    f"SD = {trials_per_subject.std(ddof=1):.2f}, "
    f"range = [{trials_per_subject.min()}, "
    f"{trials_per_subject.max()}]"
)

if len(trial_report) > 0:
    report_df = pd.DataFrame(trial_report)

    print(
        "Missing responses across included participants: "
        f"{report_df['missing_choices'].sum()}"
    )

print("=" * 60)

print(
    f"Theoretical maximum trials for included participants: "
    f"{len(names) * 270}"
)

print(
    f"Trials not reached because games terminated early / "
    f"task structure: "
    f"{len(names) * 270 - n_before_agent_death_filter}"
)

# %% # ========================================================================
# Get response types and MDP values
# =============================================================================
import optimal_policies_HC as op

# Modify variable type
datall['weather_type'] = datall['good_weather_TF'].astype(int)
# Get column indices for key variables
weather_idx = datall.columns.get_loc('weather_type')
day_idx = datall.columns.get_loc('current_day') 
participant_state_idx = datall.columns.get_loc('current_energy_participant')
agent_state_idx = datall.columns.get_loc('current_energy_agent')
# Get MDP values and response types
# allC
allC_a = datall[(datall['agent_type']=='allC')]
allC_a['OP_C'] = [op.pi_allC[int(allC_a.iloc[i, weather_idx]),int(allC_a.iloc[i, day_idx]-1),int(allC_a.iloc[i, participant_state_idx]),int(allC_a.iloc[i, agent_state_idx])] for i in range(len(allC_a))]
allC_a['OP_V'] = [op.vi_allC[int(allC_a.iloc[i, weather_idx]),int(allC_a.iloc[i, day_idx]-1),int(allC_a.iloc[i, participant_state_idx]),int(allC_a.iloc[i, agent_state_idx])] for i in range(len(allC_a))]
# allD
allD_a = datall[(datall['agent_type']=='allD')]
allD_a['OP_C'] = [op.pi_allD[int(allD_a.iloc[i, weather_idx]),int(allD_a.iloc[i, day_idx]-1),int(allD_a.iloc[i, participant_state_idx]),int(allD_a.iloc[i, agent_state_idx])] for i in range(len(allD_a))]
allD_a['OP_V'] = [op.vi_allD[int(allD_a.iloc[i, weather_idx]),int(allD_a.iloc[i, day_idx]-1),int(allD_a.iloc[i, participant_state_idx]),int(allD_a.iloc[i, agent_state_idx])] for i in range(len(allD_a))]
# rand
rand_a = datall[(datall['agent_type']=='rand')]
rand_a['OP_C'] = [op.pi_rand[int(rand_a.iloc[i, weather_idx]),int(rand_a.iloc[i, day_idx]-1),int(rand_a.iloc[i, participant_state_idx]),int(rand_a.iloc[i, agent_state_idx])] for i in range(len(rand_a))]
rand_a['OP_V'] = [op.vi_rand[int(rand_a.iloc[i, weather_idx]),int(rand_a.iloc[i, day_idx]-1),int(rand_a.iloc[i, participant_state_idx]),int(rand_a.iloc[i, agent_state_idx])] for i in range(len(rand_a))]

# Concat and save full data
dat_REV = pd.concat([allC_a, allD_a, rand_a])
task_nme = "strat_task"
os.makedirs(path + '/DATA/dat_CAT', exist_ok=True)    # Create directory if it does not exist
data = dat_REV.to_csv(path + "/DATA/dat_CAT/"+ task_nme + "_datall.csv", index = False)

# Datasheet for survivl rates
datrew = pd.concat([pd.DataFrame.from_dict(survi[i]) for i in range(len(survi))]).reset_index(drop = True)
datrew['agent type'] = datrew['agent_type']
datrew = datrew.rename(columns={"reward": "survival"})

# %% # Compute some preliminary results
if __name__ == '__main__':
    print()
    print()
    print("========================")
    print("Running in main directly")
    print("========================")
    print()
    print()

    # =============================================================================
    # Aggregate across all features (including time)
    # =============================================================================
    import seaborn as sns
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    dat = dat_REV.rename(columns={"mean": r"$\p$ foraging", "agent_type": "agent type", "current_day": "day number", "current_energy_participant": "food points player", "current_energy_agent": "food points agent", "weather_type": "weather type", "OP_C": "response type"})
    dat['count'] = 1
    dat['foraging'] = dat['participant_forages']
    df_sample = dat.groupby(['day number', 'food points player', 'food points agent', 'weather type', 'agent type', 'subj_nr'])['count'].agg(['sum'])
    df_sample_f = dat.groupby(['day number', 'food points player', 'food points agent', 'weather type', 'agent type', 'subj_nr'])['foraging'].agg(['mean'])
    df_sample = df_sample.reset_index()
    df_sample_f = df_sample_f.reset_index()
    df_sample['foraging'] = df_sample_f['mean']
    df_sample = df_sample.rename(columns={"sum": "sampling"})
    df_sample['day'] = df_sample['day number']
    df_sample['self'] = df_sample['food points player']
    df_sample['other'] = df_sample['food points agent']
    df_sample['weather'] = df_sample['weather type']
    df_sample['weather'] = df_sample['weather'].apply(lambda x: 'bad' if x == 0 else 'good')
    df_sample['env'] = df_sample['weather'].astype(str) + ' ' + df_sample['day'].astype(str)
    df_sample['agent'] = df_sample['agent type'].astype(str) + ' ' + df_sample['other'].astype(str)

    g = sns.FacetGrid(df_sample, col="env", row="agent")
    g.map_dataframe(sns.boxplot, "self", "foraging",
                    showcaps=False, boxprops={'alpha': 0.4})
    g.map_dataframe(sns.stripplot, "self", "foraging",
                    dodge=1.2, jitter=0.4)
    g.set_axis_labels(x_var="State", y_var="Arbitraty",
                    fontsize=16)
    g.fig.suptitle('Aggregate Across all Possible State Combinations',
                    size = 26)
    g.fig.subplots_adjust(top=0.9)  # Adjust layout to fit the title
    g.set_titles("agent & state: {row_name}\nweather & day: {col_name}", size=14)
    g.fig.subplots_adjust(hspace=0.4, wspace=0.4)  # Increase space between rows (hspace) and columns (wspace)
    for ax in g.axes.flat:
        ax.tick_params(axis="both", labelsize=14)  # Increase both x and y tick labels

    # =============================================================================
    # First day: check sampling of initial states
    # =============================================================================
    # Filter day 1
    dat_first = dat_REV[dat_REV['current_day'] == 1]

    dat_first = dat_first.rename(columns={"mean": r"$\p$ foraging", "agent_type": "agent type", "current_day": "day number", "current_energy_participant": "food points player", "current_energy_agent": "food points agent", "weather_type": "weather type", "OP_C": "response type"})
    dat_first['count'] = 1
    df_sample = dat_first.groupby(['food points player', 'food points agent', 'weather type', 'agent type', 'subj_nr'])['count'].agg(['sum'])
    df_sample = df_sample.reset_index()
    df_sample = df_sample.rename(columns={"sum": "sampling"})
    df_sample['self'] = df_sample['food points player']
    df_sample['other'] = df_sample['food points agent']
    df_sample['weather'] = df_sample['weather type']
    df_sample['agent'] = df_sample['agent type']
    df_sample['state'] = df_sample['self'].astype(str) + df_sample['other'].astype(str)
    df_sample['weather'] = df_sample['weather'].apply(lambda x: 'bad' if x == 0 else 'good')
    
    # Plot
    palette = {'good': 'lightgreen', 'bad': 'salmon'}
    g = sns.FacetGrid(df_sample, col="state", row="agent")
    g.map_dataframe(sns.boxplot, "weather", "sampling",
                    showcaps=False, boxprops={'alpha': 0.4})
    g.map_dataframe(sns.stripplot, "weather", "sampling",
                    dodge=1.2, jitter=0.4)
    g.set_axis_labels(x_var="Weather Type", y_var="Sampling",
                    fontsize=20)
    g.fig.suptitle('Sampling across all possible state combinations',
                    size = 26)
    g.fig.subplots_adjust(top=0.9)  # Adjust layout to fit the title
    g.set_titles("agent: {row_name} | food: {col_name}", size=14)
    for ax in g.axes.flat:
        ax.tick_params(axis="both", labelsize=14)  # Increase both x and y tick labels

    # =============================================================================
    # First day: marginal effects across all features
    # =============================================================================
    from statsmodels.formula.api import ols
    import statsmodels.api as sm

    df_states = dat_first.groupby(['food points player', 'food points agent', 'weather type', 'agent type', 'subj_nr'])["participant_forages"].agg(['mean'])
    df_states = df_states.reset_index()
    df_states = df_states.rename(columns={"mean": "foraging"})
    df_states['self'] = df_states['food points player']
    df_states['other'] = df_states['food points agent']
    df_states['weather'] = df_states['weather type']
    df_states['agent'] = df_states['agent type']
    df_states['state'] = df_states['self'].astype(str) + df_states['other'].astype(str)
    df_states['weather'] = df_states['weather'].apply(lambda x: 'bad' if x == 0 else 'good')

    # Plot
    palette = {'good': 'lightgreen', 'bad': 'salmon'}
    g = sns.FacetGrid(df_states, col="state", row="agent")
    g.map_dataframe(sns.boxplot, "weather", "foraging", palette="hls",
                    showcaps=False, boxprops={'alpha': 0.4})
    g.map_dataframe(sns.stripplot, "weather", "foraging", palette="hls",
                    dodge=1.2, jitter=0.4)
    g.set_axis_labels(x_var="Weather Type", y_var="$\\mathit{p}$ Foraging",
                    fontsize=20)
    g.fig.suptitle('State effects across agents',
                    size = 26)
    g.fig.subplots_adjust(top=0.9)  # Adjust layout to fit the title
    g.set_titles("agent: {row_name} | food: {col_name}", size=14)
    for ax in g.axes.flat:
        ax.tick_params(axis="both", labelsize=14)  # Increase both x and y tick labels

    # Analysis of variance for all features
    model = ols('foraging ~ C(self) * C(other) * C(weather) * C(agent)', data=df_states).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print("===============================================")
    print("Testing marginal effects across all features")
    print(anova_table)

    # =============================================================================
    # All days: test OP vs. other features
    # =============================================================================
    from sklearn.linear_model import LogisticRegression
    from scipy.special import expit
    
    dat_REV['weather'] = dat_REV['weather_type']
    dat_REV['agent'] = dat_REV['agent_type']
    dat_REV['foraging'] = dat_REV['participant_forages']
    df_agg = dat_REV.groupby(['weather', 'agent', 'OP_C','subj_nr'])["foraging"].agg(['mean'])
    df_agg = df_agg.reset_index()
    df_agg = df_agg.rename(columns={"mean": "foraging"})
    df_agg = df_agg[df_agg['OP_C'] != 0.5]  # filter out indifferent states
    
    # Transform MDP values to probabilities between 0 and 1
    dat_REV['MDP_V_prob'] = 0.0

    # For each subject
    for subj in dat_REV['subj_nr'].unique():
        subj_data = dat_REV[dat_REV['subj_nr'] == subj]
        
        # Fit logistic regression
        log_reg = LogisticRegression()
        X = subj_data['OP_V'].values.reshape(-1, 1)
        y = subj_data['participant_forages'].values
        
        try:
            log_reg.fit(X, y)
            # Transform MDP values using fitted coefficients
            transformed_values = expit(X * log_reg.coef_[0] + log_reg.intercept_)
            dat_REV.loc[dat_REV['subj_nr'] == subj, 'MDP_V_prob'] = transformed_values
        except:
            # If fitting fails, use raw probabilities 
            dat_REV.loc[dat_REV['subj_nr'] == subj, 'MDP_V_prob'] = expit(X)

    # Calculate OPV mean and standard error for each condition
    opv_stats = dat_REV.groupby(['weather', 'agent', 'OP_C', 'subj_nr'])['MDP_V_prob'].agg(['mean', 'sem']).reset_index()

    # Merge with df_agg for plotting 
    df_agg = pd.merge(df_agg, opv_stats, on=['weather', 'agent', 'OP_C', 'subj_nr'])
    df_agg['MDP_V_mean'] = df_agg['mean']
    df_agg['MDP_V_sem'] = df_agg['sem']
    # Convert MDP values to probabilities using logistic regression for each participant
    # Aggregate MDP_V_mean across feature combinations
    mdp_means = dat_REV.groupby(['weather', 'agent', 'OP_C'])['MDP_V_prob'].mean().reset_index()
    mdp_means.columns = ['weather', 'agent', 'OP_C', 'mean_mdp']

    # Plot
    # Merge with mean MDP values
    df_agg = pd.merge(df_agg, mdp_means, on=['weather', 'agent', 'OP_C'])
    
    # Plot
    g = sns.FacetGrid(df_agg, col="weather", row="agent")
    g.map_dataframe(sns.boxplot, "OP_C", "foraging", palette="hls",
                    showcaps=False, boxprops={'alpha': 0.4})
    g.map_dataframe(sns.stripplot, "OP_C", "foraging", palette="hls",
                    dodge=1.2, jitter=0.4)
    
    # Add MDP value means as red lines
    def add_mdp_lines(x, y, **kwargs):
        data = kwargs.pop("data")
        ax = plt.gca()
        
        for i, oc in enumerate(data['OP_C'].unique()):
            # Get data for this OP_C value
            subset = data[data['OP_C'] == oc]
            # Create color map for subjects
            unique_subjects = subset['subj_nr'].unique()
            n_subjects = len(unique_subjects)
            colors = plt.cm.rainbow(np.linspace(0, 1, n_subjects))
            subject_colors = dict(zip(unique_subjects, colors))

            # # Plot line for each subject
            # for _, row in subset.iterrows():
            #     # Slightly offset each subject for visibility
            #     offset = (row['subj_nr'] % 10) * 0.02  # Small random offset
            #     ax.hlines(row['MDP_V_mean'], i-0.4+offset, i+0.4+offset, 
            #             colors=subject_colors[row['subj_nr']], linestyles='--', alpha=0.8, lw=0.8)
            
            # Optional: Add mean across subjects
            mean_across_subjects = subset['MDP_V_mean'].mean()
            ax.hlines(mean_across_subjects, i-0.4, i+0.4, 
                    colors='purple', linestyles='-', lw=3)
    g.map_dataframe(add_mdp_lines, "OP_C", "foraging")
    
    # Analysis of variance
    df_agg = df_agg[df_agg['agent'] != 'rand'] # exclude rand due to collinearity
    model = ols('foraging ~ C(OP_C) * C(agent) * C(weather) ', data=df_agg).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print("===============================================")
    print("Testing feature versus response type without")
    print("rand agent due to collinearity issue")
    print(anova_table)
