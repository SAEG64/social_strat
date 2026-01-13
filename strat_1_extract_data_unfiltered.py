#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 15 11:38:50 2023

@author: sergej
"""

# %% # ========================================================================
# Get requirements
# =============================================================================
import pandas as pd
import numpy as np
import glob
import os

# Future proof code
# pd.set_option('future.no_silent_downcasting', True)  # Enable future behavior

# Import game parammeters
path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)
data_path = path + "/data_online/pavlovia/strat_task_392853_2025-03-13_22h14.55_8f7ced1d-013e-4d87-aaae-32e72a8a9931/data/"
# Get subject names
demographics = pd.read_csv(path + '/data_online/prolific_export_67ab68936698d3d9d8059b2e.csv')
sbj_names = list(demographics['Participant id'])
sbj_compl = list(demographics['Status'])
# Already payed subjects
old_d= set(['5eac3c1950fecd25d2d6d5ed',
            '643970192e8d2be5b50ced4a',
            '60cf51d3a85f8780e661ac6a',
            '57d5ab3a722df500017f3622',
            '5e9595109db1250009897586'])
filtered_sbj = [x for x in sbj_names if x not in old_d]
payed= ['677572e3d1833a082de139b0',
        '66c3ee0c060ef644fe8cc051',
        '5e67b68142ad85022e87275a',
        '5640c3ff074be600115e9e40', 
        '5c3f86e236052e00016ba692', 
        '66b1fb04c83a801ed24a43bf', 
        '5cfb6a6eeac4de0001c60f05',
        '6333c1f5756acfabfde457ed', 
        '677379e8550e9edf176e7b80', 
        '673dfc450b2bd1b5f696ad48',
        '647dfaca60dc6f90350e765b', 
        '5bec8053b6b5ab00017c7349', 
        '669828f3d7d50b5323134622', 
        '62fb7bd5e0c65f772ce189c8', 
        '5ea9b62d21f5961002f796d0', 
        '673c8c2a86f12a6e2c1764a4', 
        '66b73f9ba035651170b94c76', 
        '5aeb063b2f05b500013028a0', 
        '6730d9093af730fa8f4abd93', 
        '67addf8c9533d9fc40da65b2', 
        '60d4558116de644bde568dde', 
        '6647551798c6f5d413f63c16', 
        '676054ef296caad582258e02', 
        '64401708880c30ec28b9aef4', 
        '63d79c177448168e7afd6930', 
        '587625efdb3e720001e233fb', 
        '676066cffcf3f8b4093a7e26', 
        '63d152150ad28a2b24aa507a'
]

# sys.stdout = open(os.devnull, 'w')  # block print

# %% # ========================================================================
# Preprocess the data
# =============================================================================
datal = []  # final data sets
names = []  # subject names of final data
exclu = []  # meet exclusion criteria
probl = []  # technical issues
smeop = []  # two times same opponent
incom = []  # incomplete data
survi = []  # count ruvived forests
alOne = []  # forests where sbj played alone in food state 1
suici = []  # count Nr of times exclusion criterion is met
espec = []  # specifications of "test exclusion trial"
bonus = []  # calculated bonus pay
rec_subj = []
lp_mean_friCond = []
lp_mean_egoCond = []
sid = 0

for itr, fle in enumerate(glob.glob(data_path + "*.csv")):
    # Filter task name
    task_nme = fle[len(data_path + '5b258c9ba7cee100011d8aad_'):-len("_2024-08-16_10h14.14.532.csv")]
    # print("task name: " + str(task_nme))
    if task_nme != "strat_task":
        continue
    # print("task name: " + str(task_nme))
    ## Construct subject and file names
    # Get subject names
    sbj = fle[len(data_path):-len("_" + task_nme + "_2024-08-16_10h14.14.532.csv")]
    rec_tme = fle[len(data_path + sbj + "_" + task_nme + "_"):-
                  len(".csv")]  # time when data was recorded
    # print(sbj)#, rec_tme)
    # Filter out data by sbj_names
    if sbj not in sbj_names:
        continue
        if sbj_compl[sbj_names.index(sbj)] != "APPROVED" and sbj_compl[sbj_names.index(sbj)] != "AWAITING REVIEW":
            print('ups')
            # print("===============================")
            # print("subject: " + str(sbj))
            # print("Invalid name/prolific ID")
            # print("========================")
            continue
    sid += 1
    
    # print("task name: " + str(task_nme))
    # print(data_path + sbj + "_"  + task_nme + "_" + rec_tme + ".csv")

    # Check data complete and valid
    # =============================================================================
    # Check if data exists
    try:
        dat = pd.read_csv(data_path + sbj + "_"  + task_nme + "_" + rec_tme + ".csv")
    except:
        continue
    # print('current task version:', dat.iloc[0]['session'])
    # print('subject recruited:', sbj)

    # print(np.max(dat['game_sets.thisN']))
    # Filter if data incomplete 1
    if 'game_sets.thisN' not in dat or np.max(dat['game_sets.thisN']) != 3:
        continue
    # Filter if data incomplete 2
    blid = [dat.index[dat['game_sets.thisN'] == 2],
            dat.index[dat['game_sets.thisN'] == 3]]
    last_ag = dat.iloc[int(blid[0][0]):int(blid[1][0])]
    last_ag = last_ag.dropna(subset=['forest_nr']).reset_index(drop = True)
    last_ag = last_ag.ffill().infer_objects()  # fill missing values by forward method
    if last_ag.iloc[-1]["forest_nr"] != 30:
        # print("===============")
        # print("data incomplete")
        # print("subject: " + str(sbj))
        # print("could be technical issues or early abort")
        # print("========================================")
        incom.append(sbj)
        continue
    # print('subject completed task:', sbj)
    # Filter exclusion criterion
    forced_choice = dat[(dat['current_energy_participant'] == 1) & (dat['current_energy_agent'] == 0)]
    excl_criteria = forced_choice['participant_attacks'] == 1
    # print('subject commited "suicide":', sum(excl_criteria))
    # print('Nr of forced choices:', len(forced_choice))
    if sum(excl_criteria)/len(forced_choice) > 0.4:
        # print("==============")
        # print("exclusion flag")
        # print("subject: " + str(sbj))
        # print("forced choices failed, participants commits 'suicide' too often")
        # print("===============================================================")
        exclu.append(sbj)   # Collect excluded subjects
        continue
    # List of final subjects
    rec_subj.append(str(sbj))
    # Add subject Nr
    dat["subj_nr"] = sid
    # print("subject: " + str(sbj))
    # Save info about exclusion criteria
    espec.append([sbj, excl_criteria])
    alOne.append(len(list(excl_criteria)))
    suici.append(sum(excl_criteria))
    dat['total_reward_of_player'] = [1 if dat.iloc[i]['current_day'] == 2 and dat.iloc[i]['new_state_participant'] != 0 else 0 for i in range(len(dat))]
    
    # Modify dataframe and count rewards
    # =============================================================================
    # Drop nans
    dat = dat.dropna(subset=['forest_nr']).reset_index(drop = True)
    # Fill nans
    dat = dat.ffill().infer_objects()  # fill missing values by forward method
    # print(len(dat[dat['current_day']==1]))
    # Erase training rounds
    dat = dat[dat['agent_type'] != "trainer"]
    # dat = dat[dat['forest_nr'] != 1]    
    # dat = dat[dat['forest_nr'] != 2]    
    # dat = dat[dat['forest_nr'] != 3]   
    # print(len(dat[dat['current_day']==1]))
    # Overall survival rates
    rews = {"subj_nr": dat.iloc[0]["subj_nr"],
            "reward": len([1 for i in range(len(dat)) if dat.iloc[i]['current_day'] == 3 and dat.iloc[i]['new_state_participant'] != 0]) * 0.05 * 0.83}
    succ = {"subj_nr": [dat.iloc[0]["subj_nr"], dat.iloc[0]["subj_nr"], dat.iloc[0]["subj_nr"]],
            "agent_type": ['rand', 'allC', 'allD'],
            "reward": [len([1 for i in range(len(dat)) if dat.iloc[i]['current_day'] == 3 and dat.iloc[i]['new_state_participant'] != 0 and dat.iloc[i]['agent_type'] == 'rand']),
                       len([1 for i in range(len(dat)) if dat.iloc[i]['current_day'] == 3 and dat.iloc[i]['new_state_participant'] != 0 and dat.iloc[i]['agent_type'] == 'allC']),
                       len([1 for i in range(len(dat)) if dat.iloc[i]['current_day'] == 3 and dat.iloc[i]['new_state_participant'] != 0 and dat.iloc[i]['agent_type'] == 'allD'])]}
    survi.append(succ)
    # Bonus pay to list
    bonus.append([sbj, str(round(rews['reward'], 2))])
    # Final data set
    datal.append(dat)
    os.makedirs(path + '/DATA', exist_ok=True)    # Create directory if it does not exist
    dat.to_csv(path + '/DATA/' + task_nme + sbj + "_" + rec_tme + '.csv', index=False)
    # Final subjects' prolific IDs
    names.append(sbj)

# sys.stdout = sys.__stdout__ # enable print

# %% # ========================================================================
# Print details of data recording
# =============================================================================
print("============================================")
print("============================================")
print("Data overview")
print("recorded N:", len(names) + len(exclu) + len(smeop) + len(probl) + len(incom))
print("valid subj:", len(names))
print("excluded N:", len(exclu))
print("technical problems:", len(probl))
print("problem with agent:", len(smeop))
print("early abort:", len(incom))
print("============================================")
print("============================================")

print("Following data sets were incomplete or missing")
for nme in sbj_names:
    if nme not in names and nme not in exclu:
        print(nme)
print("============================================")

print("Valid recorded subjects")
for i in range(len(bonus)):
    print(names[i])
print("============================================")
print("Pending bonus payment")
for i in range(len(bonus)):
    if bonus[i][0] not in payed:
        print(bonus[i][0] + ", " + str(bonus[i][1]))
if set([bonus[i][0] for i in range(len(bonus))]).issubset(set(payed)) == True:
    print(np.nan)
print("============================================")

datall = pd.concat(datal, axis=0).reset_index(drop=True)
datall = datall.ffill().infer_objects()  # fill missing values by forward method

# %% # ========================================================================
# Filter data of interest
# =============================================================================
# datall = datall[datall["current_energy_agent"] != 0]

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

# Compute some preliminary results
if __name__ == '__main__':
    print()
    print()
    print("========================")
    print("Running in main directly")
    print("========================")
    print()
    print()

    # %% # ========================================================================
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

    # %% # ========================================================================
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

    # %% # ========================================================================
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

    # %% # ========================================================================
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
