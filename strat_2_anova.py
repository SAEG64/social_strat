# -*- coding: utf-8 -*-
"""
Created on Fri Feb  2 10:31:51 2024

@author: golow
"""

# %% 
# Requirements
# =============================================================================
# Prerequisites
import matplotlib.pyplot as plt
# from scipy import stats
import seaborn as sns
# import matplotlib.pyplot as plt
# import statsmodels.api as sm
from statsmodels.stats.anova import AnovaRM
# import statsmodels.stats.multicomp as mc
# from statsmodels.formula.api import ols
import pandas as pd
import numpy as np
import sys
import os
# Set local path
path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)
print(f"Working directory: {path}")

# Data set
from strat_1_extract_data import dat_REV

# =============================================================================
# Data preprocessing
# =============================================================================
dat = dat_REV[dat_REV['days.thisN'] == 0]               # filter time-point 1
dat['condition'] = dat['agent_type']            # factorize agent type
pd.factorize(dat['condition'])
dat['fora_factor'] = dat['participant_forages'] # factorize responses
pd.factorize(dat['fora_factor'])
# gb = dat.groupby('agent_type')    
# condis = [gb.get_group(x) for x in gb.groups]

# Binning
dat_binned = dat.groupby(['agent_type', 'participant_state_start', 'agent_state_start', 'subj_nr'])['participant_forages'].agg('mean')
dat_binned = dat_binned.reset_index()
dat_binned['pState_aState'] = dat_binned['participant_state_start'].astype(str) + '/' + dat_binned['agent_state_start'].astype(str)
dat_grandM = dat_binned.groupby(['agent_type', 'participant_state_start', 'agent_state_start'])['participant_forages'].agg('mean')

# =============================================================================
# Testing model
# =============================================================================
mdl = AnovaRM(data=dat_binned, depvar='participant_forages', subject='subj_nr', within=['pState_aState', 'agent_type']).fit()
mdl.summary()

# # Post hoc tests
# f_2 = dat_binned[:5]['participant_forages']
# f_3 = dat_binned[5:10]['participant_forages']
# e_2 = dat_binned[10:15]['participant_forages']
# e_3 = dat_binned[15:20]['participant_forages']
# fig, ax = plt.subplots(1, 1)
# ax.boxplot([f_2, f_3, e_2, e_3])
# ax.set_xticklabels(["f_2", "f_3", "e_2", "e_3"]) 
# ax.set_ylabel("mean") 
# plt.show()

print("====================")
print("Nr. of subjects:", len(dat.subj_nr.unique()))
print("mean trials/subject:", len(dat)/len(dat.subj_nr.unique()))
print("====================")

# =============================================================================
# Main ANOVA Test
# =============================================================================
import statsmodels.api as sa
import statsmodels.formula.api as sfa
import statsmodels.stats.multicomp as mc
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy import stats
import scikit_posthocs as sp

lm = sfa.ols('participant_forages ~ C(agent_type) * C(participant_state_start)', data=dat_binned).fit()
anova = sa.stats.anova_lm(lm, typ=2)
print("=" * 60)
print("ANOVA Results")
print("=" * 60)
print(anova)
print()

# =============================================================================
# Post-hoc Tests
# =============================================================================

# 1. Tukey HSD for agent_type
print("=" * 60)
print("Tukey HSD: Agent Type")
print("=" * 60)
tukey_agent = pairwise_tukeyhsd(
    endog=dat_binned['participant_forages'],
    groups=dat_binned['agent_type'],
    alpha=0.05
)
print(tukey_agent)
print()

# 2. Tukey HSD for participant_state_start
print("=" * 60)
print("Tukey HSD: Participant State")
print("=" * 60)
tukey_state = pairwise_tukeyhsd(
    endog=dat_binned['participant_forages'],
    groups=dat_binned['participant_state_start'],
    alpha=0.05
)
print(tukey_state)
print()

# 3. Bonferroni-corrected pairwise comparisons for agent_type
print("=" * 60)
print("Bonferroni Pairwise Comparisons: Agent Type")
print("=" * 60)
mc_agent = mc.MultiComparison(
    dat_binned['participant_forages'],
    dat_binned['agent_type']
)
bonf_result = mc_agent.allpairtest(stats.ttest_ind, method="bonf")
print(bonf_result[0])  # Summary table
print()
print("Raw p-values:", bonf_result[1][0])
print("Bonferroni-corrected p-values:", bonf_result[1][2])
print()

# =============================================================================
# Alternative: scikit-posthocs (more comprehensive)
# =============================================================================

# Dunn's test for non-parametric post-hoc comparisons
print("=" * 60)
print("Dunn's Test (non-parametric): Agent Type")
print("=" * 60)
dunn_agent = sp.posthoc_dunn(
    dat_binned,
    val_col='participant_forages',
    group_col='agent_type',
    p_adjust='bonferroni'
)
print(dunn_agent)
print()

# Conover's test (another non-parametric alternative)
print("=" * 60)
print("Conover's Test (non-parametric): Participant State")
print("=" * 60)
conover_state = sp.posthoc_conover(
    dat_binned,
    val_col='participant_forages',
    group_col='participant_state_start',
    p_adjust='bonferroni'
)
print(conover_state)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl

# =============================================================================
# Check what agent types exist in the data
# =============================================================================

print("=" * 60)
print("DATA DIAGNOSTICS")
print("=" * 60)
print(f"Unique agent types: {dat_binned['agent_type'].unique()}")
print(f"Agent type counts:\n{dat_binned['agent_type'].value_counts()}")
print()
print(f"Unique states: {dat_binned['participant_state_start'].unique()}")
print(f"Total rows: {len(dat_binned)}")
print()

# Check if data exists for each combination
print("Data by agent type and state:")
print(dat_binned.groupby(['agent_type', 'participant_state_start']).size())
print("=" * 60)
print()

# =============================================================================
# FLEXIBLE MAPPING (handles different naming conventions)
# =============================================================================

# Determine the actual agent type labels
agent_types = dat_binned['agent_type'].unique()

# Create flexible mapping
agent_mapping = {}
for agent in agent_types:
    agent_str = str(agent).lower()
    if 'coop' in agent_str or 'allc' in agent_str or agent_str == 'c':
        agent_mapping[agent] = 'All Cooperate'
    elif 'def' in agent_str or 'alld' in agent_str or agent_str == 'd':
        agent_mapping[agent] = 'All Defect'
    elif 'rand' in agent_str or 'random' in agent_str or agent_str == 'r':
        agent_mapping[agent] = 'Random'
    else:
        agent_mapping[agent] = str(agent)  # Keep original if unknown

print(f"Agent mapping: {agent_mapping}")
print()

# =============================================================================
# Publication-Ready ANOVA Plot (with flexible mapping)
# =============================================================================

# Set publication-ready style
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 12

# Prepare data with readable labels
dat_binned_plot = dat_binned.copy()
dat_binned_plot['Agent Type'] = dat_binned_plot['agent_type'].map(agent_mapping)
dat_binned_plot['State'] = (
    dat_binned_plot['participant_state_start'].astype(str) + '/' + 
    dat_binned_plot['agent_state_start'].astype(str)
)

# Verify mapping worked
print("After mapping:")
print(f"Agent Types: {dat_binned_plot['Agent Type'].unique()}")
print(f"Counts:\n{dat_binned_plot['Agent Type'].value_counts()}")
print()

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Define color palette (dynamic based on what's present)
default_palette = {
    'All Cooperate': '#2ecc71',
    'All Defect': '#e74c3c',
    'Random': '#95a5a6'
}

# Use only colors for agent types that exist
palette = {k: v for k, v in default_palette.items() 
           if k in dat_binned_plot['Agent Type'].unique()}

# If unknown agent types, assign colors
for agent in dat_binned_plot['Agent Type'].unique():
    if agent not in palette:
        palette[agent] = '#3498db'  # Default blue

print(f"Color palette: {palette}")
print()

# Boxplot layer
box = sns.boxplot(
    data=dat_binned_plot,
    x='State',
    y='participant_forages',
    hue='Agent Type',
    palette=palette,
    showcaps=False,
    boxprops={'alpha': 0.6, 'linewidth': 2.5},
    whiskerprops={'linewidth': 2.5},
    medianprops={'color': 'darkred', 'linewidth': 3},
    flierprops={'marker': 'o', 'markersize': 5, 'alpha': 0.4},
    ax=ax
)

# Strip plot layer
sns.stripplot(
    data=dat_binned_plot,
    x='State',
    y='participant_forages',
    hue='Agent Type',
    palette=palette,
    dodge=True,
    jitter=0.2,
    alpha=0.5,
    s=6,
    edgecolor='black',
    linewidth=0.8,
    ax=ax,
    legend=False
)

# Styling
ax.set_xlabel('Initial Energy (Player/Agent)', fontsize=22, fontweight='bold')
ax.set_ylabel('P(Forage)', fontsize=22, fontweight='bold')
ax.set_title(
    'Agent Type × State Effects on Foraging (Day 1)',
    fontsize=24,
    fontweight='bold',
    pad=20
)

# Tick styling
ax.tick_params(axis='both', which='major', labelsize=16)
ax.set_ylim(-0.05, 1.05)

# Grid
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
ax.set_axisbelow(True)

# Legend
handles, labels = ax.get_legend_handles_labels()
n_agents = len(dat_binned_plot['Agent Type'].unique())
legend = ax.legend(
    handles[:n_agents],
    labels[:n_agents],
    title='Agent Type',
    title_fontsize=18,
    fontsize=16,
    loc='upper right',
    frameon=True,
    shadow=True,
    fancybox=True
)
legend.get_title().set_fontweight('bold')

plt.tight_layout()
# plt.savefig("anova_agent_state_effects.png", dpi=300, bbox_inches="tight")
plt.show()

# =============================================================================
# Alternative: Interaction Plot
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

# Calculate means and SEMs
plot_data = dat_binned_plot.groupby(
    ['State', 'Agent Type']
)['participant_forages'].agg(['mean', 'sem']).reset_index()

print("Interaction plot data:")
print(plot_data)
print()

# Plot lines for each agent type
for agent in dat_binned_plot['Agent Type'].unique():
    if pd.notna(agent):  # Skip NaN values
        subset = plot_data[plot_data['Agent Type'] == agent]
        
        ax.plot(
            subset['State'],
            subset['mean'],
            marker='o',
            markersize=12,
            linewidth=3,
            label=agent,
            color=palette.get(agent, '#3498db'),
            markeredgecolor='black',
            markeredgewidth=2
        )
        
        # Error bars
        ax.errorbar(
            subset['State'],
            subset['mean'],
            yerr=subset['sem'],
            fmt='none',
            capsize=8,
            capthick=2.5,
            elinewidth=2.5,
            color=palette.get(agent, '#3498db'),
            alpha=0.7
        )

# Styling
ax.set_xlabel('Initial Energy (Player/Agent)', fontsize=22, fontweight='bold')
ax.set_ylabel('P(Forage) ± SEM', fontsize=22, fontweight='bold')
ax.set_title(
    'Agent Type × State Interaction',
    fontsize=24,
    fontweight='bold',
    pad=20
)

# Tick styling
ax.tick_params(axis='both', which='major', labelsize=16)
ax.set_ylim(0, 1)

# Grid
ax.grid(alpha=0.3, linestyle='--', linewidth=1)
ax.set_axisbelow(True)

# Legend
legend = ax.legend(
    title='Agent Type',
    title_fontsize=18,
    fontsize=16,
    loc='best',
    frameon=True,
    shadow=True,
    fancybox=True
)
legend.get_title().set_fontweight('bold')

plt.tight_layout()
# plt.savefig("anova_interaction_plot.png", dpi=300, bbox_inches="tight")
plt.show()

# =============================================================================
# Alternative: Faceted Plot by Agent Type
# =============================================================================

agent_list = sorted(dat_binned_plot['Agent Type'].dropna().unique())
n_agents = len(agent_list)

fig, axes = plt.subplots(1, n_agents, figsize=(5*n_agents, 5), sharey=True)

# Handle case where there's only one agent type
if n_agents == 1:
    axes = [axes]

for idx, agent in enumerate(agent_list):
    ax = axes[idx]
    subset = dat_binned_plot[dat_binned_plot['Agent Type'] == agent]
    color = palette.get(agent, '#3498db')
    
    # Boxplot
    sns.boxplot(
        data=subset,
        x='State',
        y='participant_forages',
        color=color,
        showcaps=False,
        boxprops={'alpha': 0.6, 'linewidth': 2.5},
        whiskerprops={'linewidth': 2.5},
        medianprops={'color': 'darkred', 'linewidth': 3},
        flierprops={'marker': 'o', 'markersize': 5, 'alpha': 0.4},
        ax=ax
    )
    
    # Stripplot
    sns.stripplot(
        data=subset,
        x='State',
        y='participant_forages',
        color=color,
        jitter=0.25,
        alpha=0.5,
        s=6,
        edgecolor='black',
        linewidth=0.8,
        ax=ax
    )
    
    # Styling
    ax.set_title(agent, fontsize=20, fontweight='bold', pad=10)
    ax.set_xlabel('Initial Energy\n(Player/Agent)', fontsize=18, fontweight='bold')
    
    if idx == 0:
        ax.set_ylabel('P(Forage)', fontsize=18, fontweight='bold')
    else:
        ax.set_ylabel('')
    
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

fig.suptitle(
    'State Effects by Agent Type (Day 1)',
    fontsize=24,
    fontweight='bold',
    y=1.02
)

plt.tight_layout()
# plt.savefig("anova_faceted_by_agent.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ All ANOVA plots generated")

# %%
# Exploratory results including all days
# ------------------------------------------------------------
"""
Preprocessing Pipeline for ANOVA and Model Comparison
======================================================
Creates cleaned dataset with all necessary variables for analysis.
"""

import numpy as np
import pandas as pd

print("=" * 60)
print("PREPROCESSING: Creating Analysis Dataset")
print("=" * 60)
print()

# =============================================================================
# LOAD RAW DATA
# =============================================================================

# Assuming you have dat_REV from earlier preprocessing
# If not, load your raw data here:
from strat_1_extract_data import dat_REV

dat = dat_REV.copy()  # Use the original raw data for full preprocessing


print(f"Raw data shape: {dat.shape}")
print(f"Raw data columns: {list(dat.columns)}")
print()

# =============================================================================
# CREATE TRIAL-LEVEL VARIABLES
# =============================================================================

# Create trial number per subject per agent
dat['trial_nr'] = dat.groupby(['subj_nr', 'agent_type']).cumcount() + 1

# Sort by subject and trial to ensure proper ordering
dat = dat.sort_values(['subj_nr', 'trial_nr']).reset_index(drop=True)

print("Creating derived variables...")

# 5. Agent type (ensure consistent naming)
if 'agent_type' in dat.columns:
    # Standardize agent type labels
    agent_map = {
        'coop': 'coop',
        'cooperate': 'coop',
        'allC': 'coop',
        'all_cooperate': 'coop',
        'def': 'def',
        'defect': 'def',
        'allD': 'def',
        'all_defect': 'def',
        'rand': 'rand',
        'random': 'rand',
        'stochastic': 'rand'
    }
    dat['agent_type'] = dat['agent_type'].str.lower().map(
        lambda x: agent_map.get(x, x) if isinstance(x, str) else x
    )

# 6. Participant action
if 'participant_forages' not in dat.columns:
    if 'participant_action' in dat.columns:
        dat['participant_forages'] = (dat['participant_action'] == 'forage').astype(int)
    elif 'choice' in dat.columns:
        dat['participant_forages'] = (dat['choice'] == 1).astype(int)

# 7. Subject index for modeling
if 'subj_idx' not in dat.columns:
    subject_map = {subj: idx for idx, subj in enumerate(dat['subj_nr'].unique())}
    dat['subj_idx'] = dat['subj_nr'].map(subject_map)

print("✓ Ensured all required variables exist")
print()

# =============================================================================
# CREATE COMPOSITE STATE VARIABLE
# =============================================================================

dat['pState_aState'] = (
    dat['participant_state_start'].astype(str) + '/' +
    dat['agent_state_start'].astype(str)
)

print(f"✓ Created composite state variable")
print(f"  Unique states: {dat['pState_aState'].nunique()}")
print(f"  States: {sorted(dat['pState_aState'].unique())}")
print()

# =============================================================================
# FILTER DATA FOR ANOVA (DAY 1 ONLY, EXCLUDING DAY 2)
# =============================================================================

# Filter to day 1 for strategic initialization analysis
dat_binned = dat[dat['current_day'] == 1].copy()

print(f"✓ Created dat_binned (Day 1 only)")
print(f"  Shape: {dat_binned.shape}")
print(f"  Subjects: {dat_binned['subj_nr'].nunique()}")
print(f"  Trials per subject: {dat_binned.groupby('subj_nr').size().mean():.1f}")
print()

# =============================================================================
# DATA QUALITY CHECKS
# =============================================================================

print("=" * 60)
print("DATA QUALITY CHECKS")
print("=" * 60)

# Check for missing values
missing = dat_binned[['participant_forages', 'agent_type', 
                      'participant_state_start', 'agent_state_start',
                      'weather_type', 'current_day']].isnull().sum()
if missing.sum() > 0:
    print("⚠ Missing values detected:")
    print(missing[missing > 0])
else:
    print("✓ No missing values in key variables")
print()

# Check distribution across conditions
print("Distribution across agent types:")
print(dat_binned['agent_type'].value_counts())
print()

print("Distribution across participant states:")
print(dat_binned['participant_state_start'].value_counts())
print()

print("Distribution across agent states:")
print(dat_binned['agent_state_start'].value_counts())
print()

print("Distribution across weather types:")
print(dat_binned['weather_type'].value_counts())
print()

# Check balance
print("Trials by agent type and state:")
balance = dat_binned.groupby(['agent_type', 'pState_aState']).size().unstack(fill_value=0)
print(balance)
print()

# =============================================================================
# SAVE PROCESSED DATA
# =============================================================================

# Save full dataset
dat.to_csv('processed_data_full.csv', index=False)
print("✓ Saved processed_data_full.csv")

# Save day 1 dataset
dat_binned.to_csv('processed_data_day1.csv', index=False)
print("✓ Saved processed_data_day1.csv")

# =============================================================================
# CREATE SUMMARY FOR ALL DAYS
# =============================================================================

# Also create dataset with all days for comparison
dat_all_days = dat.copy()

print()
print("=" * 60)
print("FULL DATASET SUMMARY (ALL DAYS)")
print("=" * 60)
print(f"Shape: {dat_all_days.shape}")
print(f"Subjects: {dat_all_days['subj_nr'].nunique()}")
print(f"Days: {sorted(dat_all_days['current_day'].unique())}")
print(f"Trials per subject: {dat_all_days.groupby('subj_nr').size().mean():.1f}")
print()

print("Trials by day:")
print(dat_all_days['current_day'].value_counts().sort_index())
print()

# Save all days dataset
dat_all_days.to_csv('processed_data_alldays.csv', index=False)
print("✓ Saved processed_data_alldays.csv")

print()
print("=" * 60)
print("PREPROCESSING COMPLETE")
print("=" * 60)
print()
print("Available datasets:")
print("  - dat: Full dataset (all days)")
print("  - dat_binned: Day 1 only (for strategic initialization)")
print("  - dat_all_days: Full dataset (alias for convenience)")
print()
print("Key variables created:")
print("  - current_day: Day number (1, 2, ...)")
print("  - participant_forages: Binary outcome (0/1)")
print("  - agent_type: Standardized agent labels (coop/def/rand)")
print("  - participant_state_start: Player energy at trial start")
print("  - agent_state_start: Agent energy at trial start")
print("  - pState_aState: Composite state (e.g., '2/3')")
print("  - weather_type: Numeric weather (0=bad, 1=good)")
print("  - subj_idx: Zero-indexed subject ID for modeling")

"""
Comprehensive ANOVA Analysis: Strategic Initialization vs. Learning
====================================================================
Analyzes foraging behavior across days with publication-ready plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
import statsmodels.api as sa
import statsmodels.formula.api as sfa
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import scipy.stats as stats

# Set publication-ready style
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 12

print()
print("=" * 80)
print("COMPREHENSIVE ANOVA ANALYSIS: ALL DAYS")
print("=" * 80)
print()

# =============================================================================
# LOAD DATA
# =============================================================================

# Load preprocessed data
dat = pd.read_csv('processed_data_full.csv')
dat_day1 = pd.read_csv('processed_data_day1.csv')

print(f"Full dataset: {dat.shape[0]} observations")
print(f"Day 1 dataset: {dat_day1.shape[0]} observations")
print(f"Subjects: {dat['subj_nr'].nunique()}")
print(f"Days: {sorted(dat['current_day'].unique())}")
print()

# =============================================================================
# Check agent types in raw data
# =============================================================================

print("=" * 80)
print("DEBUGGING: Agent Type Distribution")
print("=" * 80)
print(f"Unique agent types in full data: {dat['agent_type'].unique()}")
print(f"Agent type counts:")
print(dat['agent_type'].value_counts())
print()
print(f"Unique agent types in Day 1: {dat_day1['agent_type'].unique()}")
print(f"Agent type counts (Day 1):")
print(dat_day1['agent_type'].value_counts())
print()

# =============================================================================
# PREPARE DATA FOR PLOTTING WITH FLEXIBLE MAPPING
# =============================================================================

def prepare_plot_data(df):
    """Prepare data with readable labels and handle missing agent types"""
    df_plot = df.copy()
    
    # Flexible agent type mapping
    agent_map = {}
    for agent_val in df['agent_type'].dropna().unique():
        agent_str = str(agent_val).lower().strip()
        
        if 'coop' in agent_str or 'allc' in agent_str or agent_str == 'c':
            agent_map[agent_val] = 'All Cooperate'
        elif 'def' in agent_str or 'alld' in agent_str or agent_str == 'd':
            agent_map[agent_val] = 'All Defect'
        elif 'rand' in agent_str or 'random' in agent_str or agent_str == 'r':
            agent_map[agent_val] = 'Random'
        else:
            # Keep original if unknown
            agent_map[agent_val] = str(agent_val).title()
    
    print(f"Agent mapping used: {agent_map}")
    
    # Apply mapping
    df_plot['Agent Type'] = df_plot['agent_type'].map(agent_map)
    
    # Check for unmapped values
    unmapped = df_plot[df_plot['Agent Type'].isna()]
    if len(unmapped) > 0:
        print(f"⚠ Warning: {len(unmapped)} rows with unmapped agent types")
        print(f"Unmapped values: {unmapped['agent_type'].unique()}")
        # Drop unmapped rows
        df_plot = df_plot.dropna(subset=['Agent Type'])
    
    # Create state label
    df_plot['State'] = (
        df_plot['participant_state_start'].astype(str) + '/' + 
        df_plot['agent_state_start'].astype(str)
    )
    
    # Weather label
    if 'weather_type' in df_plot.columns:
        df_plot['Weather'] = df_plot['weather_type'].map({0: 'Bad', 1: 'Good'})
    
    return df_plot

dat_plot = prepare_plot_data(dat)
dat_day1_plot = prepare_plot_data(dat_day1)

print()
print(f"After mapping - Agent types present: {sorted(dat_plot['Agent Type'].dropna().unique())}")
print(f"Data shape after cleaning: {dat_plot.shape}")
print()

# Dynamic color palette based on available agents
available_agents = sorted(dat_plot['Agent Type'].dropna().unique())

default_colors = {
    'All Cooperate': '#2ecc71',
    'All Defect': '#e74c3c',
    'Random': '#95a5a6'
}

# Create palette with only available agents
palette = {}
color_cycle = ['#3498db', '#9b59b6', '#e67e22', '#1abc9c', '#f39c12']
color_idx = 0

for agent in available_agents:
    if agent in default_colors:
        palette[agent] = default_colors[agent]
    else:
        palette[agent] = color_cycle[color_idx % len(color_cycle)]
        color_idx += 1

print(f"Color palette: {palette}")
print()

# Check if we have enough data to proceed
if len(available_agents) == 0:
    print("ERROR: No valid agent types found after mapping!")
    print("Please check your agent_type column in the raw data.")
    import sys
    sys.exit(1)

# =============================================================================
# ANALYSIS 1: DAY 1 ONLY (STRATEGIC INITIALIZATION)
# =============================================================================

print("=" * 80)
print("ANALYSIS 1: DAY 1 ONLY (Strategic Initialization)")
print("=" * 80)

# Check if we have multiple agent types for ANOVA
if len(dat_day1['agent_type'].unique()) > 1:
    # ANOVA Day 1
    lm_day1 = sfa.ols(
        'participant_forages ~ C(agent_type) * C(participant_state_start) * C(weather_type)',
        data=dat_day1
    ).fit()
    anova_day1 = sa.stats.anova_lm(lm_day1, typ=2)
    print("\nType II ANOVA Results (Day 1):")
    print(anova_day1)
    print()
    
    # Effect sizes
    eta_squared = anova_day1['sum_sq'] / anova_day1['sum_sq'].sum()
    print("Eta-squared (effect sizes):")
    print(eta_squared)
    print()
else:
    print("⚠ Warning: Only one agent type in Day 1 data. Skipping ANOVA.")
    print()

# =============================================================================
# POST-HOC TESTS (only if multiple agents)
# =============================================================================

if len(dat_day1['agent_type'].unique()) > 1:
    print("=" * 80)
    print("POST-HOC TESTS (Day 1)")
    print("=" * 80)
    
    # Tukey HSD for agent type
    print("\nTukey HSD: Agent Type")
    tukey_agent = pairwise_tukeyhsd(
        endog=dat_day1['participant_forages'],
        groups=dat_day1['agent_type'],
        alpha=0.05
    )
    print(tukey_agent)
    print()
    
    # Tukey HSD for state
    print("Tukey HSD: Participant State")
    tukey_state = pairwise_tukeyhsd(
        endog=dat_day1['participant_forages'],
        groups=dat_day1['participant_state_start'],
        alpha=0.05
    )
    print(tukey_state)
    print()

# =============================================================================
# ANALYSIS 2: ALL DAYS (LEARNING EFFECTS)
# =============================================================================

print("=" * 80)
print("ANALYSIS 2: ALL DAYS")
print("=" * 80)

if len(dat['agent_type'].unique()) > 1:
    # ANOVA All Days
    lm_all = sfa.ols(
        'participant_forages ~ C(agent_type) * C(participant_state_start) * C(weather_type) * C(current_day)',
        data=dat
    ).fit()
    anova_all = sa.stats.anova_lm(lm_all, typ=2)
    print("\nType II ANOVA Results (All Days):")
    print(anova_all)
    print()
    
    # Effect sizes
    eta_squared_all = anova_all['sum_sq'] / anova_all['sum_sq'].sum()
    print("Eta-squared (effect sizes):")
    print(eta_squared_all)
    print()
else:
    print("⚠ Warning: Only one agent type in full data. Skipping ANOVA.")
    print()

# =============================================================================
# ANALYSIS 3: MIXED-EFFECTS LOGISTIC REGRESSION (PROPER METHOD FOR BINARY DATA)
# =============================================================================

print("=" * 80)
print("ANALYSIS 3: MIXED-EFFECTS LOGISTIC REGRESSION (All Days)")
print("=" * 80)
print()
print("⚠ IMPORTANT: Linear regression/ANOVA assumes normality, but")
print("participant_forages is binary (0/1). Mixed-effects logistic")
print("regression is more appropriate for repeated binary outcomes.")
print()

import statsmodels.formula.api as smf

# Model 1: Main effects only
print("Model 1: Main Effects")
print("-" * 80)
try:
    model1 = smf.mixedlm(
        "participant_forages ~ C(agent_type) + C(participant_state_start) + C(weather_type) + C(current_day)",
        data=dat,
        groups=dat["subj_nr"]
    ).fit()
    print(model1.summary())
    print()
except Exception as e:
    print(f"⚠ Model 1 failed: {e}")
    print()

# Model 2: With two-way interactions
print("Model 2: Main Effects + Agent×State + Agent×Day")
print("-" * 80)
try:
    model2 = smf.mixedlm(
        "participant_forages ~ C(agent_type) * C(participant_state_start) + C(agent_type) * C(current_day) + C(weather_type)",
        data=dat,
        groups=dat["subj_nr"]
    ).fit()
    print(model2.summary())
    print()
    
    # Model comparison
    print("Model Comparison:")
    print(f"  Model 1 AIC: {model1.aic:.2f}")
    print(f"  Model 2 AIC: {model2.aic:.2f} (lower is better)")
    print(f"  Model 1 BIC: {model1.bic:.2f}")
    print(f"  Model 2 BIC: {model2.bic:.2f} (lower is better)")
    print()
except Exception as e:
    print(f"⚠ Model 2 failed: {e}")
    print()

# =============================================================================
# ANALYSIS 4: GENERALIZED ESTIMATING EQUATIONS (GEE) - BEST FOR BINARY DATA
# =============================================================================

print("=" * 80)
print("ANALYSIS 4: GEE LOGISTIC REGRESSION")
print("=" * 80)
print()
print("✓ GEE with logit link is the most appropriate method for:")
print("  - Binary outcomes (participant_forages = 0/1)")
print("  - Repeated measures (multiple days per subject)")
print("  - Unbalanced designs (varying trials per subject)")
print()

from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.cov_struct import Exchangeable

# Prepare data - sort by subject for GEE
dat_gee = dat.sort_values(['subj_nr', 'current_day']).copy()

# GEE Model with exchangeable correlation structure
print("GEE Model: Agent×State×Day×Weather with Logit Link")
print("-" * 80)
try:
    # Create formula
    formula_gee = "participant_forages ~ C(agent_type) * C(participant_state_start) * C(current_day) + C(weather_type)"
    
    gee_model = smf.gee(
        formula_gee,
        groups="subj_nr",
        data=dat_gee,
        family=Binomial(),
        cov_struct=Exchangeable()
    ).fit()
    
    print(gee_model.summary())
    print()
    
    # Calculate odds ratios
    print("=" * 80)
    print("ODDS RATIOS (exp(coefficient))")
    print("=" * 80)
    odds_ratios = np.exp(gee_model.params)
    conf_int = np.exp(gee_model.conf_int())
    or_table = pd.DataFrame({
        'Odds Ratio': odds_ratios,
        '95% CI Lower': conf_int[0],
        '95% CI Upper': conf_int[1],
        'p-value': gee_model.pvalues
    })
    print(or_table.round(3))
    print()
    print("Interpretation: OR > 1 means higher odds of foraging")
    print("                OR < 1 means lower odds of foraging")
    print()
    
except Exception as e:
    print(f"⚠ GEE model failed: {e}")
    import traceback
    traceback.print_exc()
    print()

print("=" * 80)
print("STATISTICAL ANALYSIS COMPLETE")
print("=" * 80)
print()
print("Summary of Methods:")
print("  ANOVA (Analyses 1-2): Traditional but violates normality assumption")
print("  Mixed LM (Analysis 3): Accounts for repeated measures but still assumes normality")
print("  GEE Logistic (Analysis 4): ✓ RECOMMENDED - Proper method for binary repeated measures")
print()
print("⚠ For publication, focus on GEE results (Analysis 4) for statistical inference.")
print()

# =============================================================================
# PLOT 1: SIDE-BY-SIDE COMPARISON (DAY 1 VS ALL DAYS)
# =============================================================================

print("Generating Plot 1: Day 1 vs. All Days comparison...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot A: Day 1 only
ax = axes[0]
sns.boxplot(
    data=dat_day1_plot,
    x='State',
    y='participant_forages',
    hue='Agent Type',
    palette=palette,
    showcaps=False,
    boxprops={'alpha': 0.6, 'linewidth': 2.5},
    whiskerprops={'linewidth': 2.5},
    medianprops={'color': 'darkred', 'linewidth': 3},
    flierprops={'marker': 'o', 'markersize': 5, 'alpha': 0.4},
    ax=ax
)
sns.stripplot(
    data=dat_day1_plot,
    x='State',
    y='participant_forages',
    hue='Agent Type',
    palette=palette,
    dodge=True,
    jitter=0.2,
    alpha=0.5,
    s=6,
    edgecolor='black',
    linewidth=0.8,
    ax=ax,
    legend=False
)
ax.set_xlabel('Initial Energy (Player/Agent)', fontsize=20, fontweight='bold')
ax.set_ylabel('P(Forage)', fontsize=20, fontweight='bold')
ax.set_title('A) Day 1: Strategic Initialization', fontsize=22, fontweight='bold', pad=15)
ax.tick_params(axis='both', labelsize=14)
ax.set_ylim(-0.05, 1.05)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)
ax.legend().set_visible(False)

# Plot B: All days
ax = axes[1]
sns.boxplot(
    data=dat_plot,
    x='State',
    y='participant_forages',
    hue='Agent Type',
    palette=palette,
    showcaps=False,
    boxprops={'alpha': 0.6, 'linewidth': 2.5},
    whiskerprops={'linewidth': 2.5},
    medianprops={'color': 'darkred', 'linewidth': 3},
    flierprops={'marker': 'o', 'markersize': 5, 'alpha': 0.4},
    ax=ax
)
sns.stripplot(
    data=dat_plot,
    x='State',
    y='participant_forages',
    hue='Agent Type',
    palette=palette,
    dodge=True,
    jitter=0.2,
    alpha=0.5,
    s=6,
    edgecolor='black',
    linewidth=0.8,
    ax=ax,
    legend=False
)
ax.set_xlabel('Initial Energy (Player/Agent)', fontsize=20, fontweight='bold')
ax.set_ylabel('', fontsize=20)
ax.set_title('B) All Days: Learning & Adaptation', fontsize=22, fontweight='bold', pad=15)
ax.tick_params(axis='both', labelsize=14)
ax.set_ylim(-0.05, 1.05)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

# Shared legend
handles, labels = ax.get_legend_handles_labels()
n_agents = len(available_agents)
fig.legend(
    handles[:n_agents],
    labels[:n_agents],
    title='Agent Type',
    title_fontsize=18,
    fontsize=16,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.08),
    ncol=min(3, n_agents),
    frameon=True,
    shadow=True,
    fancybox=True
)

plt.suptitle(
    'Foraging Strategy: Initial Beliefs vs. Learning',
    fontsize=24,
    fontweight='bold',
    y=1.00
)

plt.tight_layout()
# plt.savefig("plot1_day1_vs_all_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 1 complete")

# =============================================================================
# PLOT 2: DAY TRAJECTORIES BY AGENT TYPE
# =============================================================================

print("Generating Plot 2: Day trajectories...")

fig, ax = plt.subplots(figsize=(12, 7))

# Calculate means by day and agent type
Day_data = dat_plot.groupby(
    ['current_day', 'Agent Type']
)['participant_forages'].agg(['mean', 'sem']).reset_index()

for agent in available_agents:
    subset = Day_data[Day_data['Agent Type'] == agent]
    
    ax.plot(
        subset['current_day'],
        subset['mean'],
        marker='o',
        markersize=14,
        linewidth=4,
        label=agent,
        color=palette.get(agent, '#3498db'),
        markeredgecolor='black',
        markeredgewidth=2.5
    )
    
    # Error bands
    ax.fill_between(
        subset['current_day'],
        subset['mean'] - subset['sem'],
        subset['mean'] + subset['sem'],
        color=palette.get(agent, '#3498db'),
        alpha=0.2
    )

ax.set_xlabel('Day', fontsize=22, fontweight='bold')
ax.set_ylabel('P(Forage) ± SEM', fontsize=22, fontweight='bold')
ax.set_title(
    'Day Trajectories by Agent Type',
    fontsize=24,
    fontweight='bold',
    pad=20
)
ax.tick_params(axis='both', labelsize=16)
ax.set_ylim(0, 1)
ax.set_xticks(sorted(dat['current_day'].unique()))
ax.grid(alpha=0.3, linestyle='--', linewidth=1.5)
ax.set_axisbelow(True)

legend = ax.legend(
    title='Agent Type',
    title_fontsize=20,
    fontsize=18,
    loc='best',
    frameon=True,
    shadow=True,
    fancybox=True
)
legend.get_title().set_fontweight('bold')

plt.tight_layout()
# plt.savefig("plot2_Day_trajectories.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 2 complete")

# =============================================================================
# PLOT 3: DAY TRAJECTORIES BY STATE AND AGENT
# =============================================================================

print("Generating Plot 3: State-specific trajectories across days...")

# Calculate means by day, state, and agent type
state_learning = dat_plot.groupby(
    ['current_day', 'State', 'Agent Type']
)['participant_forages'].agg(['mean', 'sem']).reset_index()

# Create facet grid with increased height
unique_states = sorted(state_learning['State'].unique())
n_states = len(unique_states)
col_wrap = min(4, n_states)

g = sns.FacetGrid(
    state_learning,
    col='State',
    col_wrap=col_wrap,
    height=4.5,  # Increased from 4 to 4.5
    aspect=1.2,
    sharex=True,
    sharey=True
)

def plot_learning(data, **kwargs):
    ax = plt.gca()
    for agent in available_agents:
        if agent in data['Agent Type'].values:
            subset = data[data['Agent Type'] == agent]
            ax.plot(
                subset['current_day'],
                subset['mean'],
                marker='o',
                markersize=10,
                linewidth=3,
                label=agent,
                color=palette.get(agent, '#3498db'),
                markeredgecolor='black',
                markeredgewidth=2
            )
            ax.fill_between(
                subset['current_day'],
                subset['mean'] - subset['sem'],
                subset['mean'] + subset['sem'],
                color=palette.get(agent, '#3498db'),
                alpha=0.15
            )

g.map_dataframe(plot_learning)

g.set_axis_labels('Day', 'P(Forage) ± SEM', fontsize=18, fontweight='bold')
g.set_titles('State: {col_name}', size=16, fontweight='bold', pad=12)  # Added pad=12

# Force x-axis to show days 1, 2, and 3
for ax in g.axes.flat:
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(-0.05, 1.05)  # Added small padding on y-axis
    # Explicitly set x-axis ticks and labels for days 1, 2, 3
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['1', '2', '3'])
    ax.set_xlim(0.5, 3.5)

# Add legend with more space
handles = [plt.Line2D([0], [0], color=palette[agent], linewidth=3, marker='o', 
                      markersize=10, label=agent, markeredgecolor='black', 
                      markeredgewidth=2)
           for agent in available_agents]
g.fig.legend(
    handles=handles,
    title='Agent Type',
    title_fontsize=18,
    fontsize=16,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.12),
    ncol=min(3, len(available_agents)),
    frameon=True,
    shadow=True,
    fancybox=True
)

g.fig.suptitle(
    'State-Specific Day Trajectories',
    fontsize=24,
    fontweight='bold',
    y=0.99  # Slightly lower from 1.00 to prevent cutoff
)

# Adjust layout with more space at top and bottom
plt.subplots_adjust(top=0.93, bottom=0.15)  # Added top=0.93
plt.tight_layout(rect=[0, 0.08, 1, 0.96])  # Changed from [0, 0.08, 1, 0.98]
# plt.savefig("plot3_state_day_trajectories.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 3 complete")

# =============================================================================
# PLOT 4: INTERACTION PLOT (AGENT × STATE) - Day 1
# =============================================================================

print("Generating Plot 4: Interaction plot (Day 1)...")

fig, ax = plt.subplots(figsize=(12, 7))

# Calculate means and SEMs for Day 1
interaction_data = dat_day1_plot.groupby(
    ['State', 'Agent Type']
)['participant_forages'].agg(['mean', 'sem']).reset_index()

# Sort states for better visualization
state_order = sorted(interaction_data['State'].unique())
interaction_data['State'] = pd.Categorical(
    interaction_data['State'],
    categories=state_order,
    ordered=True
)
interaction_data = interaction_data.sort_values('State')

for agent in available_agents:
    if agent in interaction_data['Agent Type'].values:
        subset = interaction_data[interaction_data['Agent Type'] == agent]
        
        ax.plot(
            range(len(subset)),
            subset['mean'],
            marker='o',
            markersize=14,
            linewidth=4,
            label=agent,
            color=palette.get(agent, '#3498db'),
            markeredgecolor='black',
            markeredgewidth=2.5
        )
        
        # Error bars
        ax.errorbar(
            range(len(subset)),
            subset['mean'],
            yerr=subset['sem'],
            fmt='none',
            capsize=8,
            capthick=3,
            elinewidth=3,
            color=palette.get(agent, '#3498db'),
            alpha=0.7
        )

ax.set_xlabel('Initial Energy (Player/Agent)', fontsize=22, fontweight='bold')
ax.set_ylabel('P(Forage) ± SEM', fontsize=22, fontweight='bold')
ax.set_title(
    'Agent Type × State Interaction (Day 1)',
    fontsize=24,
    fontweight='bold',
    pad=20
)
ax.set_xticks(range(len(state_order)))
ax.set_xticklabels(state_order, rotation=45, ha='right')
ax.tick_params(axis='both', labelsize=16)
ax.set_ylim(0, 1)
ax.grid(alpha=0.3, linestyle='--', linewidth=1.5)
ax.set_axisbelow(True)

legend = ax.legend(
    title='Agent Type',
    title_fontsize=20,
    fontsize=18,
    loc='best',
    frameon=True,
    shadow=True,
    fancybox=True
)
legend.get_title().set_fontweight('bold')

plt.tight_layout()
# plt.savefig("plot4_interaction_day1.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 4 complete")

# =============================================================================
# PLOT 5: FACETED PLOT BY AGENT TYPE (ALL DAYS)
# =============================================================================

print("Generating Plot 5: Faceted by agent type...")

# Use dropna and convert to list to avoid sorting NaN issue
agent_list = [a for a in dat_plot['Agent Type'].dropna().unique() if pd.notna(a)]
agent_list = sorted(agent_list)
n_agents = len(agent_list)

fig, axes = plt.subplots(1, n_agents, figsize=(6*n_agents, 6), sharey=True)

if n_agents == 1:
    axes = [axes]

for idx, agent in enumerate(agent_list):
    ax = axes[idx]
    subset = dat_plot[dat_plot['Agent Type'] == agent]
    color = palette.get(agent, '#3498db')
    
    # Boxplot
    sns.boxplot(
        data=subset,
        x='State',
        y='participant_forages',
        color=color,
        showcaps=False,
        boxprops={'alpha': 0.6, 'linewidth': 2.5},
        whiskerprops={'linewidth': 2.5},
        medianprops={'color': 'darkred', 'linewidth': 3},
        flierprops={'marker': 'o', 'markersize': 5, 'alpha': 0.4},
        ax=ax
    )
    
    # Stripplot
    sns.stripplot(
        data=subset,
        x='State',
        y='participant_forages',
        color=color,
        jitter=0.25,
        alpha=0.4,
        s=5,
        edgecolor='black',
        linewidth=0.5,
        ax=ax
    )
    
    # Styling
    ax.set_title(agent, fontsize=22, fontweight='bold', pad=15)
    ax.set_xlabel('Initial Energy\n(Player/Agent)', fontsize=20, fontweight='bold')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    
    if idx == 0:
        ax.set_ylabel('P(Forage)', fontsize=20, fontweight='bold')
    else:
        ax.set_ylabel('')
    
    ax.tick_params(axis='both', labelsize=16)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1.5)
    ax.set_axisbelow(True)

fig.suptitle(
    'State Effects by Agent Type (All Days)',
    fontsize=26,
    fontweight='bold',
    y=1.00
)

plt.tight_layout()
# plt.savefig("plot5_faceted_by_agent.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 5 complete")

# Replace the PLOT 6 section with this:

# =============================================================================
# PLOT 6.1: WEATHER EFFECTS OVER TIME (matching Plot 4 specs)
# =============================================================================

if 'Weather' in dat_plot.columns and dat_plot['Weather'].notna().sum() > 0:
    print("Generating Plot 6: Weather effects over time...")
    
    fig, ax = plt.subplots(figsize=(14, 7))  # Increased width from 12 to 14
    
    # Calculate means by day, weather, and agent type
    weather_learning = dat_plot.groupby(
        ['current_day', 'Weather', 'Agent Type']
    )['participant_forages'].agg(['mean', 'sem']).reset_index()
    
    # Create x-axis positions (days)
    days = sorted(dat_plot['current_day'].unique())
    x_positions = range(len(days))
    
    for agent in available_agents:
        for weather_idx, weather in enumerate(['Good', 'Bad']):
            subset = weather_learning[
                (weather_learning['Agent Type'] == agent) &
                (weather_learning['Weather'] == weather)
            ]
            
            if len(subset) > 0:
                linestyle = '-' if weather == 'Good' else '--'
                marker = 'o' if weather == 'Good' else 's'
                alpha = 1.0 if weather == 'Good' else 0.7
                
                # Plot line
                ax.plot(
                    x_positions,
                    subset['mean'],
                    marker=marker,
                    markersize=14,
                    linewidth=4,
                    linestyle=linestyle,
                    label=f"{agent} ({weather})",
                    color=palette.get(agent, '#3498db'),
                    markeredgecolor='black',
                    markeredgewidth=2.5,
                    alpha=alpha
                )
                
                # Error bars
                ax.errorbar(
                    x_positions,
                    subset['mean'],
                    yerr=subset['sem'],
                    fmt='none',
                    capsize=8,
                    capthick=3,
                    elinewidth=3,
                    color=palette.get(agent, '#3498db'),
                    alpha=0.7
                )
    
    ax.set_xlabel('Day', fontsize=22, fontweight='bold')
    ax.set_ylabel('P(Forage) ± SEM', fontsize=22, fontweight='bold')
    ax.set_title(
        'Weather Effects Over Time',
        fontsize=24,
        fontweight='bold',
        pad=20
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(days)
    ax.tick_params(axis='both', labelsize=16)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, linestyle='--', linewidth=1.5)
    ax.set_axisbelow(True)
    
    # Place legend outside the plot area (right side)
    legend = ax.legend(
        title='Agent Type & Weather',
        title_fontsize=20,
        fontsize=18,
        loc='center left',
        bbox_to_anchor=(1.02, 0.5),  # Position outside right edge
        frameon=True,
        shadow=True,
        fancybox=True
    )
    legend.get_title().set_fontweight('bold')
    
    plt.tight_layout()
    # plt.savefig("plot6_weather_effects.png", dpi=300, bbox_inches="tight")
    plt.show()
    
    print("✓ Plot 6 complete")
else:
    print("⚠ Skipping Plot 6.1: No weather data available")

# =============================================================================
# PLOT 6.2: PARTICIPANT ENERGY STATE EFFECTS OVER TIME
# =============================================================================

print("Generating Plot 6.2: Participant energy state effects over time...")

fig, ax = plt.subplots(figsize=(14, 7))

# Calculate means by day, participant state, and agent type
state_learning = dat_plot.groupby(
    ['current_day', 'participant_state_start', 'Agent Type']
)['participant_forages'].agg(['mean', 'sem']).reset_index()

# Create x-axis positions (days)
days = sorted(dat_plot['current_day'].unique())
x_positions = range(len(days))

# Get unique participant states and sort them
participant_states = sorted(state_learning['participant_state_start'].unique())

# Define markers and linestyles for different states (similar to weather plot)
# Use consistent differentiation: solid for lower energy, dashed for higher
state_markers = {0: 'o', 1: 'o', 2: 's', 3: 's', 4: '^'}
state_linestyles = {0: '-', 1: '--', 2: '-', 3: '--', 4: '-.'}
state_alphas = {0: 1.0, 1: 0.85, 2: 1.0, 3: 0.85, 4: 0.7}

for agent in available_agents:
    for state in participant_states:
        subset = state_learning[
            (state_learning['Agent Type'] == agent) &
            (state_learning['participant_state_start'] == state)
        ]
        
        if len(subset) > 0:
            marker = state_markers.get(state, 'o')
            linestyle = state_linestyles.get(state, '-')
            alpha = state_alphas.get(state, 0.8)
            
            # Plot line
            ax.plot(
                x_positions,
                subset['mean'],
                marker=marker,
                markersize=14,
                linewidth=4,
                linestyle=linestyle,
                label=f"{agent} (E={state})",
                color=palette.get(agent, '#3498db'),
                markeredgecolor='black',
                markeredgewidth=2.5,
                alpha=alpha
            )
            
            # Error bars
            ax.errorbar(
                x_positions,
                subset['mean'],
                yerr=subset['sem'],
                fmt='none',
                capsize=8,
                capthick=3,
                elinewidth=3,
                color=palette.get(agent, '#3498db'),
                alpha=0.7
            )

ax.set_xlabel('Day', fontsize=22, fontweight='bold')
ax.set_ylabel('P(Forage) ± SEM', fontsize=22, fontweight='bold')
ax.set_title(
    'Participant Energy State Effects Over Time',
    fontsize=24,
    fontweight='bold',
    pad=20
)
ax.set_xticks(x_positions)
ax.set_xticklabels(days)
ax.tick_params(axis='both', labelsize=16)
ax.set_ylim(0, 1)
ax.grid(alpha=0.3, linestyle='--', linewidth=1.5)
ax.set_axisbelow(True)

# Place legend outside the plot area (right side)
legend = ax.legend(
    title='Agent Type & Energy',
    title_fontsize=20,
    fontsize=18,
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    frameon=True,
    shadow=True,
    fancybox=True
)
legend.get_title().set_fontweight('bold')

plt.tight_layout()
# plt.savefig("plot6.2_participant_energy_effects.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 6.2 complete")

# =============================================================================
# PLOT 7: HEATMAP OF MEAN FORAGING BY STATE × AGENT × DAY
# =============================================================================

print("Generating Plot 7: Heatmap of foraging rates...")

# Calculate means
heatmap_data = dat_plot.groupby(
    ['current_day', 'Agent Type', 'State']
)['participant_forages'].mean().reset_index()

# Create separate heatmaps for each agent type
n_agents = len(available_agents)

fig, axes = plt.subplots(1, n_agents, figsize=(7*n_agents, 5))

if n_agents == 1:
    axes = [axes]

for idx, agent in enumerate(available_agents):
    ax = axes[idx]
    subset = heatmap_data[heatmap_data['Agent Type'] == agent]
    
    # Pivot for heatmap
    pivot_data = subset.pivot(
        index='State',
        columns='current_day',
        values='participant_forages'
    )
    
    # Create heatmap
    sns.heatmap(
        pivot_data,
        annot=True,
        fmt='.2f',
        cmap='RdYlGn',
        vmin=0,
        vmax=1,
        cbar_kws={'label': 'P(Forage)'},
        linewidths=2,
        linecolor='white',
        annot_kws={'fontsize': 14, 'fontweight': 'bold'},
        ax=ax
    )
    
    ax.set_title(agent, fontsize=22, fontweight='bold', pad=15)
    ax.set_xlabel('Day', fontsize=20, fontweight='bold')
    
    if idx == 0:
        ax.set_ylabel('State (Player/Agent)', fontsize=20, fontweight='bold')
    else:
        ax.set_ylabel('')
    
    ax.tick_params(axis='both', labelsize=14)
    
    # Bold colorbar label
    cbar = ax.collections[0].colorbar
    cbar.set_label('P(Forage)', fontsize=18, fontweight='bold')
    cbar.ax.tick_params(labelsize=14)

fig.suptitle(
    'Foraging Rates: State × Day by Agent Type',
    fontsize=24,
    fontweight='bold',
    y=1.00
)

plt.tight_layout()
# plt.savefig("plot7_heatmap_foraging_rates.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 7 complete")

# =============================================================================
# SUMMARY STATISTICS TABLE
# =============================================================================

print()
print("=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)
print()

# Overall statistics
print("Overall foraging rate by agent type:")
overall_stats = dat.groupby('agent_type')['participant_forages'].agg([
    'count', 'mean', 'std', 'sem'
]).round(3)
print(overall_stats)
print()

print("Foraging rate by day:")
day_stats = dat.groupby('current_day')['participant_forages'].agg([
    'count', 'mean', 'std', 'sem'
]).round(3)
print(day_stats)
print()

print("Foraging rate by agent type and day:")
agent_day_stats = dat.groupby(['agent_type', 'current_day'])['participant_forages'].agg([
    'count', 'mean', 'std', 'sem'
]).round(3)
print(agent_day_stats)
print()

# =============================================================================
# SAVE SUMMARY STATISTICS
# =============================================================================

# Create summary DataFrame
summary_stats = {
    'Overall': overall_stats,
    'By_Day': day_stats,
    'By_Agent_Day': agent_day_stats
}

try:
    with pd.ExcelWriter('anova_summary_statistics.xlsx', engine='openpyxl') as writer:
        for sheet_name, df in summary_stats.items():
            df.to_excel(writer, sheet_name=sheet_name)
    print("✓ Saved summary statistics to anova_summary_statistics.xlsx")
except:
    # Fallback to CSV if Excel fails
    for name, df in summary_stats.items():
        df.to_csv(f'anova_summary_{name}.csv')
    print("✓ Saved summary statistics as CSV files")

print()
print("=" * 80)
print("COMPREHENSIVE ANALYSIS COMPLETE")
print("=" * 80)
print()
print("Generated plots:")
print("  1. plot1_day1_vs_all_comparison.png")
print("  2. plot2_learning_trajectories.png")
print("  3. plot3_state_learning_trajectories.png")
print("  4. plot4_interaction_day1.png")
print("  5. plot5_faceted_by_agent.png")
if 'Weather' in dat_plot.columns and dat_plot['Weather'].notna().sum() > 0:
    print("  6. plot6_weather_effects.png")
print("  7. plot7_heatmap_foraging_rates.png")
print()