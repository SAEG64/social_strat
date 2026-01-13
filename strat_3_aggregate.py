# %% # ========================================================================
# Requirements
# =============================================================================
import os
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.formula.api import ols
# Get cleaned data
from strat_1_extract_data import dat_REV, allC_a, allD_a, rand_a

path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)

# Filtering
dat_REV = dat_REV[dat_REV['current_energy_agent'] != 0]
# dat_REV = dat_REV[dat_REV['OP_C'] != 0.5]
allC_a = allC_a[allC_a['current_energy_agent'] != 0]
allD_a = allD_a[allD_a['current_energy_agent'] != 0]
rand_a = rand_a[rand_a['current_energy_agent'] != 0]

# Aggregate data across respnse type
datagg = dat_REV.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C', 'OP_V'])['participant_forages'].agg(['mean'])
datagg = datagg.reset_index()
datagg['response type'] = datagg['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))
datagg = datagg.rename(columns={"mean": r"$\p$ foraging", "agent_type": "agent type", "current_day": "day number", "current_energy_participant": "food points player", "current_energy_agent": "food points agent", "weather_type": "weather type"})

# %% # ========================================================================
# Aggregate across weather types and agents
# =============================================================================
# Filter first day (or not)
df = datagg#[datagg['day number'] ==1]
# Aggregate data
df_conditions = df.groupby(['weather type', 'subj_nr', 'agent type'])[r"$\p$ foraging"].agg(['mean'])
# df_conditions = dat_first.groupby(['weather type', 'subj_nr', 'response type'])["participant_forages"].agg(['mean'])
df_conditions = df_conditions.reset_index()
df_conditions = df_conditions.rename(columns={"mean": "foraging"})

# Plot
fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
ax = sns.boxplot(x="weather type", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, showcaps=False, boxprops={'alpha': 0.4})
sns.stripplot(x="weather type", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, dodge=True)
ax.set_title('Agent Type and\nweather Effects',
            loc ='left', size = 26)
ax.tick_params(bottom=True, left=True, size=5, direction= "in")
ax.tick_params(axis="x", labelsize=20)
ax.tick_params(axis="y", labelsize=20, labelbottom = False)
plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
plt.xlabel("Weather Type", fontsize=26)
handles, labels = ax.get_legend_handles_labels()
l = plt.legend(handles[0:3], labels[0:3], bbox_to_anchor=(1.05, 0.5), loc=2,
            borderaxespad=0., fontsize=20)
l.set_title('Agent Type',prop={'size': 20})

# Analysis of variance
df_conditions['weather'] = df_conditions['weather type']
df_conditions['agent'] = df_conditions['agent type']
model = ols('foraging ~ C(weather) * C(agent)', data=df_conditions).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print("==============================================================")
print("ANOVA foraging ~ C(weather) * C(agent)")
print(anova_table)

# %% # ========================================================================
# Aggregate across response types and agents
# =============================================================================
# Filter first day (or not)
df = datagg#[datagg['day number'] ==1]
# Aggregate data
df_conditions = df.groupby(['agent type', 'subj_nr', 'response type'])[r"$\p$ foraging"].agg(['mean'])
# df_conditions = dat_first.groupby(['agent type', 'subj_nr', 'response type'])["participant_forages"].agg(['mean'])
df_conditions = df_conditions.reset_index()
df_conditions = df_conditions.rename(columns={"mean": "foraging"})
# Filter indifferent state (because only in allC agent)
df_conditions = df_conditions[df_conditions['response type'] != 'indifferent']

# Plot
fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
ax = sns.boxplot(x="response type", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, showcaps=False, boxprops={'alpha': 0.4})
sns.stripplot(x="response type", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, dodge=True)
ax.set_title('Response Type and\nAgent Effects',
            loc ='left', size = 26)
ax.tick_params(bottom=True, left=True, size=5, direction= "in")
ax.tick_params(axis="x", labelsize=20)
ax.tick_params(axis="y", labelsize=20, labelbottom = False)
plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
plt.xlabel("Response Type", fontsize=26)
handles, labels = ax.get_legend_handles_labels()
l = plt.legend(handles[0:3], labels[0:3], bbox_to_anchor=(1.05, 0.5), loc=2,
            borderaxespad=0., fontsize=20)
l.set_title('Agent Type',prop={'size': 20})

# Analysis of variance
df_conditions['agent'] = df_conditions['agent type']
df_conditions['OP_C'] = df_conditions['response type']
model = ols('foraging ~ C(OP_C) * C(agent)', data=df_conditions).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print("==============================================================")
print("ANOVA foraging ~ C(OP_C) * C(agent)")
print(anova_table)

# %% # ========================================================================
# Aggregate across energy and agent
# =============================================================================
# Filter first day (or not)
df = datagg#[datagg['day number'] ==1]
# Filter our all D agent (because strong energy effect)
# df = df[df['agent type'] != 'allC']
# Aggregate data
df_conditions = df.groupby(['agent type', 'subj_nr', 'food points player'])[r"$\p$ foraging"].agg(['mean'])
# df_conditions = dat_first.groupby(['weather type', 'subj_nr', 'response type'])["participant_forages"].agg(['mean'])
df_conditions = df_conditions.reset_index()
df_conditions = df_conditions.rename(columns={"mean": "foraging"})

# Plot
fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
ax = sns.boxplot(x="food points player", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, showcaps=False, boxprops={'alpha': 0.4})
sns.stripplot(x="food points player", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, dodge=True)
# # Add lines connecting dots for each participant
# for subject in df_conditions['subj_nr'].unique():
#     for agent in df_conditions['agent type'].unique():
#         subj_data = df_conditions[(df_conditions['subj_nr'] == subject) & 
#                                 (df_conditions['agent type'] == agent)]
#         if not subj_data.empty:
#             # Add x-axis jitter based on agent type for proper line positioning
#             dodge = {'allD': -1.2, 'rand': -0.8}  # Matches seaborn's default dodge width
#             x_positions = subj_data['food points player'].map(lambda x: x + dodge[agent])
#             plt.plot(x_positions, subj_data['foraging'], 
#                     color=sns.color_palette("tab10")[list(df_conditions['agent type'].unique()).index(agent)],
#                     alpha=0.5, zorder=1, linewidth=1)
ax.set_title('Energy and\nAgent Effects',
            loc ='left', size = 26)
ax.tick_params(bottom=True, left=True, size=5, direction= "in")
ax.tick_params(axis="x", labelsize=20)
ax.tick_params(axis="y", labelsize=20, labelbottom = False)
plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
plt.xlabel("Energy Self", fontsize=26)
handles, labels = ax.get_legend_handles_labels()
l = plt.legend(handles[0:len(pd.unique(df_conditions['agent type']))], 
               labels[0:len(pd.unique(df_conditions['agent type']))], bbox_to_anchor=(1.05, 0.5), loc=2,
            borderaxespad=0., fontsize=20)
l.set_title('Agent Type',prop={'size': 20})

# Analysis of variance
df_conditions['energy'] = df_conditions['food points player']
df_conditions['agent'] = df_conditions['agent type']
model = ols('foraging ~ C(energy) * C(agent)', data=df_conditions).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print("==============================================================")
print("ANOVA foraging ~ energy * C(agent)")
print(anova_table)

# %% # ========================================================================
# Aggregate across days and agent
# =============================================================================
# Filter first day (or not)
df = datagg#[datagg['day number'] ==1]
# Aggregate data
df_conditions = df.groupby(['agent type', 'subj_nr', 'day number'])[r"$\p$ foraging"].agg(['mean'])
# df_conditions = dat_first.groupby(['weather type', 'subj_nr', 'response type'])["participant_forages"].agg(['mean'])
df_conditions = df_conditions.reset_index()
df_conditions = df_conditions.rename(columns={"mean": "foraging"})

# Plot
fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
ax = sns.boxplot(x="day number", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, showcaps=False, boxprops={'alpha': 0.4})
sns.stripplot(x="day number", y="foraging", palette="tab10",
            hue="agent type", data=df_conditions, dodge=True)
ax.set_title('Days and\nAgent Effects',
            loc ='left', size = 26)
ax.tick_params(bottom=True, left=True, size=5, direction= "in")
ax.tick_params(axis="x", labelsize=20)
ax.tick_params(axis="y", labelsize=20, labelbottom = False)
plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
plt.xlabel("Days", fontsize=26)
handles, labels = ax.get_legend_handles_labels()
l = plt.legend(handles[0:3], labels[0:3], bbox_to_anchor=(1.05, 0.5), loc=2,
            borderaxespad=0., fontsize=20)
l.set_title('Agent Type',prop={'size': 20})

# Plot with regression line for each agent type
fig, ax = plt.subplots(figsize=(6, 6), dpi=600)
for agent in df_conditions['agent type'].unique():
    agent_data = df_conditions[df_conditions['agent type'] == agent]
    sns.regplot(x="day number", y="foraging", data=agent_data, 
                scatter=False, label=agent, color=sns.color_palette("tab10")[list(df_conditions['agent type'].unique()).index(agent)])

sns.scatterplot(x="day number", y="foraging", hue="agent type", palette="tab10",
                data=df_conditions, s=100, ax=ax)
ax.set_title('Days and\nAgent Effects', loc='left', size=26)
ax.tick_params(bottom=True, left=True, size=5, direction="in")
ax.tick_params(axis="x", labelsize=20)
ax.tick_params(axis="y", labelsize=20, labelbottom=False)
plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
plt.xlabel("Days", fontsize=26)
handles, labels = ax.get_legend_handles_labels()
l = plt.legend(handles[0:len(pd.unique(df_conditions['agent type']))], 
               labels[0:len(pd.unique(df_conditions['agent type']))], bbox_to_anchor=(1.05, 0.5), loc=2,
            borderaxespad=0., fontsize=20)
l.set_title('Agent Type',prop={'size': 20})

# Analysis of variance
df_conditions['days'] = df_conditions['day number']
df_conditions['agent'] = df_conditions['agent type']
model = ols('foraging ~ C(days) * C(agent)', data=df_conditions).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print("==============================================================")
print("ANOVA foraging ~ days * C(agent)")
print(anova_table)

# # %% # ========================================================================
# # Agent allC: check overall response type
# # =============================================================================
# df_C = allC_a.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C'])['participant_forages'].agg(['mean'])
# df_C = df_C.reset_index()
# df_C = df_C.rename(columns={"mean": 'participant_forages'})
# df_C['OP_C'] = df_C['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))
# df_C_REV = df_C.groupby(['subj_nr', 'OP_C'])['participant_forages'].agg(['mean'])
# df_C_REV = df_C_REV.reset_index()
# df_C_REV = df_C_REV.rename(columns={"mean": "foraging", "OP_C": "response type"})
# df_C_REV['OP_C'] = df_C_REV['response type']

# # Plot
# fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
# ax = sns.boxplot(x="response type", y="foraging", palette="tab10",
#             data=df_C_REV, showcaps=False, boxprops={'alpha': 0.4})
# sns.stripplot(x="response type", y="foraging", palette="tab10",
#             data=df_C_REV, dodge=True)
# ax.set_title('All C Aggregated\nAcross Response Type',
#              loc ='left', size = 26)
# ax.tick_params(bottom=True, left=True, size=5, direction= "in")
# ax.tick_params(axis="x", labelsize=20)
# ax.tick_params(axis="y", labelsize=20, labelbottom = False)
# plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
# plt.xlabel("Response Type", fontsize=26)

# # %% # ========================================================================
# # Agent allC: aggregate across time-points
# # =============================================================================
# df_C = allC_a.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C'])['participant_forages'].agg(['mean'])
# df_C = df_C.reset_index()
# df_C = df_C.rename(columns={"mean": 'participant_forages'})
# df_C['OP_C'] = df_C['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))
# df_C_R = df_C.groupby(['subj_nr', 'current_day', 'OP_C'])['participant_forages'].agg(['mean'])
# df_C_R = df_C_R.reset_index()
# df_C_R = df_C_R.rename(columns={"mean": "foraging", "participant_forages": "foraging", 'current_day': "day", "OP_C": "response type"})

# # Plot
# fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
# ax = sns.boxplot(x="day", y="foraging", palette="tab10",
#             hue="response type", data=df_C_R, showcaps=False, boxprops={'alpha': 0.4})
# sns.stripplot(x="day", y="foraging", palette="tab10",
#             hue="response type", data=df_C_R, dodge=True)
# ax.set_title('All C Effect\nAcross Time-Points',
#             loc ='left', size = 26)
# ax.tick_params(bottom=True, left=True, size=5, direction= "in")
# ax.tick_params(axis="x", labelsize=20)
# ax.tick_params(axis="y", labelsize=20, labelbottom = False)
# plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
# plt.xlabel("Day Number", fontsize=26)
# handles, labels = ax.get_legend_handles_labels()
# l = plt.legend(handles[0:3], labels[0:3], bbox_to_anchor=(1.05, 0.5), loc=2,
#             borderaxespad=0., fontsize=20)
# l.set_title('Response Type',prop={'size': 20})

# # %% # ========================================================================
# # Agent allD: aggregate across time-points
# # =============================================================================
# df_D = allD_a.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C'])['participant_forages'].agg(['mean'])
# df_D = df_D.reset_index()
# df_D = df_D.rename(columns={"mean": 'participant_forages'})
# df_D['OP_C'] = df_D['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))
# df_D_REV = df_D.groupby(['subj_nr', 'OP_C'])['participant_forages'].agg(['mean'])
# df_D_REV = df_D_REV.reset_index()
# df_D_REV = df_D_REV.rename(columns={"mean": "foraging", "OP_C": "response type"})
# df_D_REV['OP_C'] = df_D_REV['response type']

# df_D_R = df_D.groupby(['subj_nr', 'current_day', 'OP_C'])['participant_forages'].agg(['mean'])
# df_D_R = df_D_R.reset_index()
# df_D_R = df_D_R.rename(columns={"mean": "foraging", "participant_forages": "foraging", 'current_day': "day", "OP_C": "response type"})

# # Plot
# fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
# ax = sns.boxplot(x="day", y="foraging", palette="tab10",
#             hue="response type", data=df_D_R, showcaps=False, boxprops={'alpha': 0.4})
# sns.stripplot(x="day", y="foraging", palette="tab10",
#             hue="response type", data=df_D_R, dodge=True)
# ax.set_title('All D Effect\nAcross Time-Points',
#             loc ='left', size = 26)
# ax.tick_params(bottom=True, left=True, size=5, direction= "in")
# ax.tick_params(axis="x", labelsize=20)
# ax.tick_params(axis="y", labelsize=20, labelbottom = False)
# plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
# plt.xlabel("Day Number", fontsize=26)
# handles, labels = ax.get_legend_handles_labels()
# l = plt.legend(handles[0:2], labels[0:2], bbox_to_anchor=(1.05, 0.5), loc=2,
#             borderaxespad=0., fontsize=20)
# l.set_title('Response Type',prop={'size': 20})

# # %% # ========================================================================
# # Agent rand: aggregate across time-points
# # =============================================================================
# df_r = rand_a.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C'])['participant_forages'].agg(['mean'])
# df_r = df_r.reset_index()
# df_r = df_r.rename(columns={"mean": 'participant_forages'})
# df_r['OP_C'] = df_r['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))
# df_r_REV = df_r.groupby(['subj_nr', 'OP_C'])['participant_forages'].agg(['mean'])
# df_r_REV = df_r_REV.reset_index()
# df_r_REV = df_r_REV.rename(columns={"mean": "foraging", "OP_C": "response type"})
# df_r_REV['OP_C'] = df_r_REV['response type']

# df_r_R = df_r.groupby(['subj_nr', 'current_day', 'OP_C'])['participant_forages'].agg(['mean'])
# df_r_R = df_r_R.reset_index()
# df_r_R = df_r_R.rename(columns={"mean": "foraging", "participant_forages": "foraging", 'current_day': "day", "OP_C": "response type"})

# # Plot
# fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
# ax = sns.boxplot(x="day", y="foraging", palette="tab10",
#             hue="response type", data=df_r_R, showcaps=False, boxprops={'alpha': 0.4})
# sns.stripplot(x="day", y="foraging", palette="tab10",
#             hue="response type", data=df_r_R, dodge=True)
# ax.set_title('Random Effect\nAcross Time-Points',
#             loc ='left', size = 26)
# ax.tick_params(bottom=True, left=True, size=5, direction= "in")
# ax.tick_params(axis="x", labelsize=20)
# ax.tick_params(axis="y", labelsize=20, labelbottom = False)
# plt.ylabel("$\\mathit{p}$ Foraging", fontsize=26)
# plt.xlabel("Day Number", fontsize=26)
# handles, labels = ax.get_legend_handles_labels()
# l = plt.legend(handles[0:2], labels[0:2], bbox_to_anchor=(1.05, 0.5), loc=2,
#             borderaxespad=0., fontsize=20)
# l.set_title('Response Type',prop={'size': 20})

# # %% # ========================================================================
# # Temporal evolution of responsses
# # allC
# df_C = allC_a.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C'])['participant_forages'].agg(['mean'])
# df_C = df_C.reset_index()
# df_C = df_C.rename(columns={"mean": 'participant_forages'})
# df_C['OP_C'] = df_C['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))
# # allD
# df_D = allD_a.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C'])['participant_forages'].agg(['mean'])
# df_D = df_D.reset_index()
# df_D = df_D.rename(columns={"mean": 'participant_forages'})
# df_D['OP_C'] = df_D['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))
# # rand
# df_r = rand_a.groupby(['subj_nr', 'agent_type', 'current_day', 'current_energy_participant', 'current_energy_agent','weather_type', 'OP_C'])['participant_forages'].agg(['mean'])
# df_r = df_r.reset_index()
# df_r = df_r.rename(columns={"mean": 'participant_forages'})
# df_r['OP_C'] = df_r['OP_C'].apply(lambda x: 'defect' if x == 0 else ('indifferent' if x == 0.5 else 'cooperate'))

# # %% # ========================================================================
# # Temporal evolution of responses
# # =============================================================================
# # Calculate cumulative average for each response type separately
# def calculate_cumulative_average(df):
#     df['resp_t'] = df.groupby('OP_C')['participant_forages'].transform(lambda x: x.expanding().mean())
#     return df

# dfa_C = calculate_cumulative_average(allC_a)
# dfa_D = calculate_cumulative_average(allD_a)
# dfa_r = calculate_cumulative_average(rand_a)

# # Plot
# dfa_C['index_roll'] = dfa_C.groupby(['OP_C', 'subj_nr']).cumcount()
# dfa_D['index_roll'] = dfa_D.groupby(['OP_C', 'subj_nr']).cumcount()
# dfa_r['index_roll'] = dfa_r.groupby(['OP_C', 'subj_nr']).cumcount()

# # Plotting function
# def plot_temporal_evolution(dfa, agent_type):
#     fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
#     sns.lineplot(x="index_roll", y="resp_t", palette="tab10",
#                 hue="OP_C", data=dfa, legend = 'full', ax=ax)
#     ax.set_title(f'{agent_type} Temporal Evolution\nof Response Type',
#                 loc ='left', size = 26)
#     ax.tick_params(bottom=True, left=True, size=5, direction= "in")
#     ax.tick_params(axis="x", labelsize=20)
#     ax.tick_params(axis="y", labelsize=20, labelbottom = False)
#     ax.set_ylabel("$\\mathit{p}$ Foraging", fontsize=26)
#     ax.set_xlabel("Index Roll", fontsize=26)
#     handles, labels = ax.get_legend_handles_labels()
#     ax.legend(handles[0:3], labels[0:3], bbox_to_anchor=(1.05, 0.5), loc=2,
#                 borderaxespad=0., fontsize=20, title='Response Type')
#     ax.get_legend().get_title().set_fontsize(20)
#     plt.show()

# plot_temporal_evolution(dfa_C, 'All C')
# plot_temporal_evolution(dfa_D, 'All D')
# plot_temporal_evolution(dfa_r, 'Random')

# # %% # ========================================================================
# # Cumulative average responses across time
# # =============================================================================

# # Calculate cumulative average for each response type separately
# def calculate_cumulative_average(df):
#     df_averaged = df.groupby(['index_roll', 'OP_C'])['resp_t'].mean().reset_index()
#     return df_averaged

# dfas_C_averaged = calculate_cumulative_average(dfa_C)
# dfas_D_averaged = calculate_cumulative_average(dfa_D)
# dfas_r_averaged = calculate_cumulative_average(dfa_r)

# # Plotting function
# def plot_temporal_evolution(df, agent_type):
#     fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
#     sns.lineplot(x="index_roll", y="resp_t", palette="tab10",
#                 hue="OP_C", data=df, legend = 'full', ax=ax)
#     ax.set_title(f'{agent_type} Temporal Evolution\nof Response Type',
#                 loc ='left', size = 26)
#     ax.tick_params(bottom=True, left=True, size=5, direction= "in")
#     ax.tick_params(axis="x", labelsize=20)
#     ax.tick_params(axis="y", labelsize=20, labelbottom = False)
#     ax.set_ylabel("$\\mathit{p}$ Foraging", fontsize=26)
#     ax.set_xlabel("Index Roll", fontsize=26)
#     handles, labels = ax.get_legend_handles_labels()
#     ax.legend(handles[0:3], labels[0:3], bbox_to_anchor=(1.05, 0.5), loc=2,
#                 borderaxespad=0., fontsize=20, title='Response Type')
#     ax.get_legend().get_title().set_fontsize(20)
#     plt.show()

# plot_temporal_evolution(dfas_C_averaged, 'All C')
# plot_temporal_evolution(dfas_D_averaged, 'All D')
# plot_temporal_evolution(dfas_r_averaged, 'Random')

# # %% # ==========================================================================
# # Check selective states across agent types
# # =============================================================================
# allC_agg = datagg[datagg['agent type']=='allC']
# allD_agg = datagg[datagg['agent type']=='allD']
# rand_agg = datagg[datagg['agent type']=='rand']
# import numpy as np
# CCD_allC = allC_agg[(allC_agg['food points player']==2) & (allC_agg['food points agent']==2) & (allC_agg['weather type']==1)]
# CCD_allD = allD_agg[(allD_agg['food points player']==2) & (allD_agg['food points agent']==2) & (allD_agg['weather type']==1)]
# CCD_rand = rand_agg[(rand_agg['food points player']==2) & (rand_agg['food points agent']==2) & (rand_agg['weather type']==1)]
# print('Effect of agent type on "richest" state (LP = 2/2 in good weather')
# print('allC fora rate:', np.mean(CCD_allC['$\p$ foraging']))
# print('allD fora rate:', np.mean(CCD_allD['$\p$ foraging']))
# print('rand fora rate:', np.mean(CCD_rand['$\p$ foraging']))
