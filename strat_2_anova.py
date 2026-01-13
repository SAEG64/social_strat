# -*- coding: utf-8 -*-
"""
Created on Fri Feb  2 10:31:51 2024

@author: golow
"""

# =============================================================================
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
dat = pd.read_csv(path + "/DATA/dat_CAT/strat_task_datall.csv")

# =============================================================================
# Data preprocessing
# =============================================================================
dat = dat[dat['days.thisN'] == 0]               # filter time-point 1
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

# Exploratory overall effect
fig, ax = plt.subplots(figsize=(6, 6), dpi = 600)
ax = sns.boxplot(x='pState_aState', y='participant_forages', data=dat_binned, hue='agent_type')
plt.xlabel('Initial energy\nparticipant/agent', size = 26)
plt.ylabel('$\\mathit{p}$ cooperate', size = 26)
ax.tick_params(axis="x", labelsize=20)
ax.tick_params(axis="y", labelsize=20, labelbottom = False)
ax.set_title('Effect agent type and state\nday 1 (excluding day 2)', size = 26)
# ax_labels = [item.get_text() for item in ax.get_xticklabels()]
# ax_labels = [str(round(1-it, 2)) for it in dat["participant_state_start"].unique()]
# ax_labels[0] = '$\\mathit{p}$ defect: 0.25'
# ax_labels[1] = '$\\mathit{p}$ defect: 0.75'
# ax.set_xticklabels(ax_labels)
# Customize legend
handles, labels = ax.get_legend_handles_labels()
labels[0] = "all cooperate"
labels[1] = "all defect"
labels[2] = "cooperate when imbalance"
labels[3] = "cooperate when agent 1"
labels[4] = "cooperate when participant 1"
l = plt.legend(handles[0:5], labels[0:5], bbox_to_anchor=(1.05, 0.5), loc=2,
               borderaxespad=0., fontsize=20)
l.set_title('Agent type',prop={'size': 20})
plt.show()

print("====================")
print("Nr. of subjects:", len(dat.subj_nr.unique()))
print("mean trials/subject:", len(dat)/len(dat.subj_nr.unique()))
print("====================")
# import statsmodels.api as sa
# import statsmodels.formula.api as sfa
# import scikit_posthocs as sp

# lm = sfa.ols('participant_forages ~ C(agent_type) * C(participant_state_start)', data=dat_binned).fit()
# anova = sa.stats.anova_lm(lm)
# print(anova)
# # Post hoc tests one-way
# tukey=mc.MultiComparison(dat_binned['participant_forages'], dat_binned['agent_type'])
# tbl, a1, a2 = tukey.allpairtest(stats.ttest_ind, method= "bonf")
# a1[0] #pvalues
# a1[2] #pvalues corrected by Bonferroni in this case

# tukey_test=tukey.tukeyhsd()
# print(tukey)
# tukey = pairwise_tukeyhsd(endog=dat_binned['participant_forages'],
#                           groups=dat_binned['participant_state_start'],
#                           alpha=0.05)
# print(tukey)
# tukey = pairwise_tukeyhsd(endog=dat_binned['participant_forages'],
#                           groups=dat_binned['agent_type'],
#                           alpha=0.05)
# print(tukey)
