#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 21:35:32 2024

@author: sergej
"""

# =============================================================================
# Prerequisites
# =============================================================================
# import matplotlib.pyplot as plt
# import seaborn as sns
import pandas as pd
import numpy as np
import os
path = os.path.dirname(__file__)
os.chdir(path)
if not os.path.exists('resources'):
    os.makedirs('resources')
import strat_1_envs
payoffs = strat_1_envs.payoffs     # payoff tuples
outcomez = strat_1_envs.outcomez   # prisoner's dilemma outcome space
choices_n = strat_1_envs.choices_n # Nr. of choice options
weather_types = strat_1_envs.weather_types   # environments/weather types raw
weather_pairs = strat_1_envs.weather_pairs   # environments/weather combinations
envs_n = strat_1_envs.envs_n     # Nr. of weather combinations/envs
wtyp_n = strat_1_envs.wtyp_n     # Nr. of possible weathers in env
days_n = strat_1_envs.days_n      # Nr. of time-points
states_n = strat_1_envs.states_n  # 4 food point states

# =============================================================================
# Generate agent strategies
# =============================================================================
# Requirements
def split_list(a_list):
    half = len(a_list)//2
    return a_list[:half], a_list[half:]

# Strategy "raws"
d = [0, 1, 0.5, 0.7]
pls = [(d[0], d[0], d[0], d[0]),
       (d[1], d[1], d[1], d[1]),
       (d[2], d[2], d[2], d[2]),
       (d[3], d[3], d[3], d[3])]
pls = [np.array(split_list(pls[i])) for i in range(len(pls))]
pls = [np.append([[0.5, 0.5]], pls[i], 0) for i in range(len(pls))]
pls = [np.append([[0.5], [0.5], [0.5]], pls[i], 1)
       for i in range(len(pls))]
agents_fin = [pls[0], pls[1], pls[2], pls[3]]
# Expand strategies to fit game set-up
pi_first = np.array([[[agents_fin[0] for m in range(days_n)], [agents_fin[0] for m in range(days_n)]] for n in range(envs_n)])
pi_second = np.array([[[agents_fin[1] for m in range(days_n)], [agents_fin[1] for m in range(days_n)]] for n in range(envs_n)])
pi_third = np.array([[[agents_fin[2] for m in range(days_n)], [agents_fin[2] for m in range(days_n)]] for n in range(envs_n)])
pi_train = np.array([[[agents_fin[3] for m in range(days_n)], [agents_fin[3] for m in range(days_n)]] for n in range(envs_n)])
agents = [pi_first,pi_second,pi_third]

# =============================================================================
# Export policies as numpy and JSON
# =============================================================================
# Export numpy objects
np.save(path + '/agents/strat_pi_defect_poor', pi_first)
np.save(path + '/agents/strat_pi_defect_rich', pi_second)
np.save(path + '/agents/strat_pi_random', pi_third)
np.save(path + '/agents/strat_pi_trainer', pi_train)

# Export JSON via pandas DF with multiindexing
def nested_df(Q):
    iterables = [["env" + str(i+1) for i in range(envs_n)],
                 ["t-" + str(i+1) for i in range(days_n)],
                  ["agent e" + str(i) for i in range(states_n)]]
    columners = [["weather" + str(i+1) for i in range(wtyp_n)],
                  ["player e" + str(i) for i in range(states_n)]]
    l_env = []
    for env_i in range(envs_n):
        l_wea = []
        for wea_i in range(wtyp_n):
            l_days = []
            for day_i in range(days_n):
                globals()["time-point"+str(day_i)] = pd.DataFrame(Q[env_i, wea_i, day_i])
                l_days.append(globals()["time-point"+str(day_i)])
            globals()["weather"+str(wea_i)] = pd.concat(l_days).reset_index(drop=True)
            l_wea.append(globals()["weather"+str(wea_i)])
        globals()["environment"+str(env_i)] = pd.concat(l_wea, axis=1).reset_index(drop=True)
        l_env.append(globals()["environment"+str(env_i)])
        df_Q = pd.concat(l_env).reset_index(drop=True)
    df_Q.index = pd.MultiIndex.from_product(
        iterables, names=["envs", "days", "states_self"])
    df_Q.columns = pd.MultiIndex.from_product(
        columners, names=["weather_types", "states_other"])
    df_Q.index = ['_'.join(map(str, idx)) for idx in df_Q.index]
    df_Q.columns = ['_'.join(map(str, idx)) for idx in df_Q.columns]
    df_Q = df_Q.stack()
    df_Q.index = ['_'.join(map(str, idx)) for idx in df_Q.index]
    
    return df_Q


DP_pi_first, DP_pi_second, DP_pi_third, DP_pi_train = nested_df(pi_first), nested_df(
    pi_second), nested_df(pi_third), nested_df(pi_train)
# Export panda DFs as JSON
DP_pi_first.to_json(path + '/agents/strat_pi_defect_poor.json')
DP_pi_second.to_json(path + '/agents/strat_pi_defect_rich.json')
DP_pi_third.to_json(path + '/agents/strat_pi_random.json')
DP_pi_train.to_json(path + '/agents/strat_pi_trainer.json')

# # =============================================================================
# # Visualize policies with modified p attack
# # =============================================================================
# # Training agent
# pi_trainer = np.ones((wtyp_n, days_n, states_n, states_n))
# for j in range(states_n):
#     pi_trainer[:] = 0.5
# policies = [DP_pi_first, DP_pi_second, DP_pi_third, DP_pi_fourth, DP_pi_fifth]
# pi_names = ['DP_pi_first', 'DP_pi_second',
#             'DP_pi_third', 'DP_pi_fourth', 'DP_pi_fifth']
# fig, axn = plt.subplots(len(policies), figsize=(
#     15, 100), sharex=True, sharey=True)
# fig.suptitle('Four agents winning\ncustom Axelrod tournament\nplus an all cooperate agent\n\nplots show foraging probabilities', size = 80)
# for i, ax in enumerate(axn.flat):
#     plotted = sns.heatmap(policies[i], linewidths=0.5, annot=True, annot_kws={"fontsize": 40},
#                           ax=ax, cbar=False, vmin=-1, vmax=1)
#     ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
#                    labelrotation=75)
#     ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
#                    labelrotation=0)
#     ax.title.set_text(pi_names[i])
#     ax.title.set_size(65)
#     ax.set_ylabel('time-points (t)\n+ agent energy (e)', fontsize=50)
#     ax.set_xlabel(
#         'weather types (1: bad, 2: good)\n+ player energy (e)', fontsize=50)
#     b, t = plt.ylim()
#     ax.hlines(y=states_n, xmin=b, xmax=t, colors='black', lw=2)
#     ax.hlines(y=states_n*2, xmin=b, xmax=t, colors='black', lw=3)
#     ax.axhline(y=0, color='k', linewidth=10)
#     ax.axhline(y=states_n*days_n, color='k', linewidth=10)
#     ax.axvline(x=0, color='k', linewidth=10)
#     ax.axvline(x=states_n*wtyp_n, color='k', linewidth=10)
#     ax.axvline(x=states_n, color='k', linewidth=10)
#     ax.axvline(x=1, color='r', linewidth=10)
#     ax.axhline(y=1, color='r', linewidth=10)
#     ax.axhline(y=states_n + 1, color='r', linewidth=10)
#     ax.axvline(x=states_n + 1, color='r', linewidth=10)
