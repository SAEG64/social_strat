"""
Publication-Ready Exploratory Data Analysis
============================================
Behavioral patterns across state space.
"""
# %% # ========================================================================
# Analyse behavioral patterns across state space
# =============================================================================

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from statsmodels.formula.api import ols
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from strat_1_extract_data import dat_REV

# Set publication-ready style
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 12

print()
print("=" * 60)
print("EXPLORATORY ANALYSIS WITH PUBLICATION-READY PLOTS")
print("=" * 60)
print()

# =============================================================================
# PREPROCESSING: Load and prepare data
# =============================================================================

# Assuming dat_REV is already loaded from main preprocessing
# If not, load it here:
# dat_REV = pd.read_csv("path_to_your_data.csv")

# Create working copy
dat = dat_REV.copy()

# Rename columns for readability
dat = dat.rename(columns={
    "mean": r"$\p$ foraging",
    "agent_type": "agent type",
    "current_day": "day number",
    "current_energy_participant": "food points player",
    "current_energy_agent": "food points agent",
    "weather_type": "weather type",
    "OP_C": "response type"
})

# Add derived columns
dat['count'] = 1
dat['foraging'] = dat['participant_forages']
dat['weather'] = dat['weather type']
dat['agent'] = dat['agent type']

# =============================================================================
# PLOT 1: Aggregate across all features (including time)
# =============================================================================

print("Generating Plot 1: State space aggregation...")

# Aggregate data
df_sample = dat.groupby([
    'day number', 'food points player', 'food points agent',
    'weather type', 'agent type', 'subj_nr'
])['count'].sum().reset_index(name='sampling')

df_sample_f = dat.groupby([
    'day number', 'food points player', 'food points agent',
    'weather type', 'agent type', 'subj_nr'
])['foraging'].mean().reset_index(name='foraging')

df_sample['foraging'] = df_sample_f['foraging']

# Create categorical labels
df_sample['day'] = df_sample['day number']
df_sample['self'] = df_sample['food points player']
df_sample['other'] = df_sample['food points agent']
df_sample['weather'] = df_sample['weather type'].apply(
    lambda x: 'bad' if x == 0 else 'good'
)
df_sample['env'] = df_sample['weather'] + ' day ' + df_sample['day'].astype(str)
df_sample['agent'] = df_sample['agent type'].astype(str) + ' (' + df_sample['other'].astype(str) + ')'

# Create facet grid
g = sns.FacetGrid(
    df_sample,
    col="env",
    row="agent",
    height=3.5,
    aspect=1.0,
    margin_titles=True
)

# Boxplot layer
g.map_dataframe(
    sns.boxplot,
    "self",
    "foraging",
    showcaps=False,
    boxprops={'alpha': 0.5, 'linewidth': 2},
    whiskerprops={'linewidth': 2},
    medianprops={'color': 'red', 'linewidth': 2.5},
    flierprops={'marker': 'o', 'markersize': 4, 'alpha': 0.5}
)

# Strip plot layer
g.map_dataframe(
    sns.stripplot,
    "self",
    "foraging",
    dodge=False,
    jitter=0.2,
    alpha=0.6,
    size=3,
    edgecolor='black',
    linewidth=0.5
)

# Styling
g.set_axis_labels("Food Points (Player)", "P(Forage)", fontsize=18, fontweight='bold')
g.fig.suptitle(
    'Foraging Behavior Across State Space',
    size=24,
    fontweight='bold',
    y=0.995
)
g.set_titles("Agent & Other: {row_name} | Weather & Day: {col_name}", size=14, fontweight='bold')

# Adjust layout
g.fig.subplots_adjust(top=0.94, hspace=0.3, wspace=0.25)

# Format tick labels
for ax in g.axes.flat:
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(-0.05, 1.05)

plt.tight_layout()
# plt.savefig("aggregate_state_space.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 1 complete")

# =============================================================================
# PLOT 2: First day sampling distribution
# =============================================================================

print("\nGenerating Plot 2: First day sampling...")

# Filter day 1
dat_first = dat[dat['day number'] == 1].copy()

# Aggregate sampling counts
df_sample_d1 = dat_first.groupby([
    'food points player', 'food points agent',
    'weather type', 'agent type', 'subj_nr'
])['count'].sum().reset_index(name='sampling')

df_sample_d1['self'] = df_sample_d1['food points player']
df_sample_d1['other'] = df_sample_d1['food points agent']
df_sample_d1['weather'] = df_sample_d1['weather type'].apply(
    lambda x: 'Bad' if x == 0 else 'Good'
)
df_sample_d1['agent'] = df_sample_d1['agent type']
df_sample_d1['state'] = (
    df_sample_d1['self'].astype(str) + '/' + df_sample_d1['other'].astype(str)
)

# Create facet grid
palette = {'Good': '#2ecc71', 'Bad': '#e74c3c'}
g = sns.FacetGrid(
    df_sample_d1,
    col="state",
    row="agent",
    height=3.5,
    aspect=0.9,
    margin_titles=True
)

# Boxplot layer
g.map_dataframe(
    sns.boxplot,
    "weather",
    "sampling",
    palette=palette,
    showcaps=False,
    boxprops={'alpha': 0.6, 'linewidth': 2},
    whiskerprops={'linewidth': 2},
    medianprops={'color': 'darkred', 'linewidth': 2.5},
    flierprops={'marker': 'o', 'markersize': 4, 'alpha': 0.5}
)

# Strip plot layer
g.map_dataframe(
    sns.stripplot,
    "weather",
    "sampling",
    palette=palette,
    dodge=False,
    jitter=0.25,
    alpha=0.7,
    size=4,
    edgecolor='black',
    linewidth=0.5
)

# Styling
g.set_axis_labels("Weather Type", "Sampling Count", fontsize=18, fontweight='bold')
g.fig.suptitle(
    'Initial State Sampling Distribution (Day 1)',
    size=24,
    fontweight='bold',
    y=0.995
)
g.set_titles("Agent: {row_name} | Food (Self/Other): {col_name}", size=14, fontweight='bold')

# Adjust layout
g.fig.subplots_adjust(top=0.94, hspace=0.3, wspace=0.25)

# Format tick labels
for ax in g.axes.flat:
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
# plt.savefig("day1_sampling_distribution.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 2 complete")

# =============================================================================
# PLOT 3: First day marginal effects
# =============================================================================

print("\nGenerating Plot 3: First day marginal effects...")

# Aggregate foraging rates
df_states = dat_first.groupby([
    'food points player', 'food points agent',
    'weather type', 'agent type', 'subj_nr'
])["participant_forages"].mean().reset_index(name='foraging')

df_states['self'] = df_states['food points player']
df_states['other'] = df_states['food points agent']
df_states['weather'] = df_states['weather type'].apply(
    lambda x: 'Bad' if x == 0 else 'Good'
)
df_states['agent'] = df_states['agent type']
df_states['state'] = (
    df_states['self'].astype(str) + '/' + df_states['other'].astype(str)
)

# Create facet grid
palette_marginal = {'Good': '#3498db', 'Bad': '#e67e22'}
g = sns.FacetGrid(
    df_states,
    col="state",
    row="agent",
    height=3.5,
    aspect=0.9,
    margin_titles=True
)

# Boxplot layer
g.map_dataframe(
    sns.boxplot,
    "weather",
    "foraging",
    palette=palette_marginal,
    showcaps=False,
    boxprops={'alpha': 0.6, 'linewidth': 2},
    whiskerprops={'linewidth': 2},
    medianprops={'color': 'darkred', 'linewidth': 2.5},
    flierprops={'marker': 'o', 'markersize': 4, 'alpha': 0.5}
)

# Strip plot layer
g.map_dataframe(
    sns.stripplot,
    "weather",
    "foraging",
    palette=palette_marginal,
    dodge=False,
    jitter=0.25,
    alpha=0.7,
    size=4,
    edgecolor='black',
    linewidth=0.5
)

# Styling
g.set_axis_labels("Weather Type", "P(Forage)", fontsize=18, fontweight='bold')
g.fig.suptitle(
    'State Effects on Foraging (Day 1)',
    size=24,
    fontweight='bold',
    y=0.995
)
g.set_titles("Agent: {row_name} | Food (Self/Other): {col_name}", size=14, fontweight='bold')

# Adjust layout
g.fig.subplots_adjust(top=0.94, hspace=0.3, wspace=0.25)

# Format tick labels
for ax in g.axes.flat:
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(-0.05, 1.05)

plt.tight_layout()
# plt.savefig("day1_marginal_effects.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 3 complete")

# =============================================================================
# STATISTICAL TEST: Marginal effects (Day 1)
# =============================================================================

print("\n" + "=" * 60)
print("ANOVA: Marginal Effects Across All Features (Day 1)")
print("=" * 60)

model = ols(
    'foraging ~ C(self) * C(other) * C(weather) * C(agent)',
    data=df_states
).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print(anova_table)

# =============================================================================
# PLOT 4: Response type vs MDP predictions (all days)
# =============================================================================

print("\nGenerating Plot 4: Response type analysis...")

# Prepare data
dat_REV['weather'] = dat_REV['weather_type']
dat_REV['agent'] = dat_REV['agent_type']
dat_REV['foraging'] = dat_REV['participant_forages']

# Aggregate by response type
df_agg = dat_REV.groupby([
    'weather', 'agent', 'OP_C', 'subj_nr'
])["foraging"].mean().reset_index(name='foraging')

# Filter out indifferent states
df_agg = df_agg[df_agg['OP_C'] != 0.5]

# Transform MDP values to probabilities
dat_REV['MDP_V_prob'] = 0.0

for subj in dat_REV['subj_nr'].unique():
    subj_data = dat_REV[dat_REV['subj_nr'] == subj]
    
    log_reg = LogisticRegression(max_iter=1000)
    X = subj_data['OP_V'].values.reshape(-1, 1)
    y = subj_data['participant_forages'].values
    
    try:
        log_reg.fit(X, y)
        transformed = expit(X * log_reg.coef_[0] + log_reg.intercept_)
        dat_REV.loc[dat_REV['subj_nr'] == subj, 'MDP_V_prob'] = transformed
    except:
        dat_REV.loc[dat_REV['subj_nr'] == subj, 'MDP_V_prob'] = expit(X)

# Calculate MDP statistics
opv_stats = dat_REV.groupby([
    'weather', 'agent', 'OP_C', 'subj_nr'
])['MDP_V_prob'].agg(['mean', 'sem']).reset_index()

df_agg = pd.merge(df_agg, opv_stats, on=['weather', 'agent', 'OP_C', 'subj_nr'])
df_agg['MDP_V_mean'] = df_agg['mean']
df_agg['MDP_V_sem'] = df_agg['sem']

# Aggregate MDP means
mdp_means = dat_REV.groupby([
    'weather', 'agent', 'OP_C'
])['MDP_V_prob'].mean().reset_index(name='mean_mdp')

df_agg = pd.merge(df_agg, mdp_means, on=['weather', 'agent', 'OP_C'])

# Create labels
df_agg['weather_label'] = df_agg['weather'].apply(
    lambda x: 'Bad Weather' if x == 0 else 'Good Weather'
)
df_agg['OP_label'] = df_agg['OP_C'].apply(
    lambda x: 'Cooperate' if x == 1 else 'Defect'
)

# Create facet grid
g = sns.FacetGrid(
    df_agg,
    col="weather_label",
    row="agent",
    height=4,
    aspect=1.2,
    margin_titles=True
)

# Boxplot layer
g.map_dataframe(
    sns.boxplot,
    "OP_label",
    "foraging",
    palette="Set2",
    showcaps=False,
    boxprops={'alpha': 0.6, 'linewidth': 2},
    whiskerprops={'linewidth': 2},
    medianprops={'color': 'darkred', 'linewidth': 2.5},
    flierprops={'marker': 'o', 'markersize': 4, 'alpha': 0.5}
)

# Strip plot layer
g.map_dataframe(
    sns.stripplot,
    "OP_label",
    "foraging",
    palette="Set2",
    dodge=False,
    jitter=0.25,
    alpha=0.6,
    size=4,
    edgecolor='black',
    linewidth=0.5
)

# Add MDP prediction lines
def add_mdp_lines(x, y, **kwargs):
    data = kwargs.pop("data")
    ax = plt.gca()
    
    for i, oc_label in enumerate(data['OP_label'].unique()):
        subset = data[data['OP_label'] == oc_label]
        mean_mdp = subset['MDP_V_mean'].mean()
        
        ax.hlines(
            mean_mdp,
            i - 0.4,
            i + 0.4,
            colors='purple',
            linestyles='-',
            linewidth=3,
            alpha=0.8,
            label='MDP Prediction' if i == 0 else ""
        )

g.map_dataframe(add_mdp_lines, "OP_label", "foraging")

# Styling
g.set_axis_labels("Response Type", "P(Forage)", fontsize=18, fontweight='bold')
g.fig.suptitle(
    'Behavior vs. MDP-Optimal Response',
    size=24,
    fontweight='bold',
    y=0.995
)
g.set_titles("Agent: {row_name} | {col_name}", size=14, fontweight='bold')

# Adjust layout
g.fig.subplots_adjust(top=0.94, hspace=0.3, wspace=0.2)

# Format tick labels
for ax in g.axes.flat:
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(-0.05, 1.05)

# Add legend to first subplot
g.axes[0, 0].legend(loc='upper left', fontsize=12, frameon=True, shadow=True)

plt.tight_layout()
# plt.savefig("response_type_vs_mdp.png", dpi=300, bbox_inches="tight")
plt.show()

print("✓ Plot 4 complete")

# =============================================================================
# STATISTICAL TEST: Response type analysis
# =============================================================================

print("\n" + "=" * 60)
print("ANOVA: Response Type vs Features (excluding 'rand')")
print("=" * 60)

df_agg_test = df_agg[df_agg['agent'] != 'rand'].copy()
model = ols(
    'foraging ~ C(OP_C) * C(agent) * C(weather)',
    data=df_agg_test
).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print(anova_table)

print("\n" + "=" * 60)
print("ALL PLOTS COMPLETE")
print("=" * 60)