#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug 18 14:29:38 2023

@author: sergej

Expected Q-learning to compute optimal policy of comp01 when playeing agents
    - max(future Q-values) is scaled by the probability to end up in the this state.
    - Transition probabilities are taken from p & q values of the game scaled with
      the probability of the opponent choosing the current action. The latter was
      provided by the policy of the dynamic programming agent.

Decaying learning rate alpha was applied to assure convergence to true Q-values
    - By these means, the resulting policy does not oscillate in certain states.
    - This solution was suggested by opAI Gym's FrozenLake.
"""

# =============================================================================
# Prerequisites
# =============================================================================
# multiprocessing.cpu_count() # check number of cores
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
import sys
import os
path = os.path.dirname(os.path.realpath(sys.argv[0]))
os.chdir(path)
# Environment
import strat_1_envs
days_n = strat_1_envs.days_n       # Nr of time-points
payoffs = strat_1_envs.payoffs     # payoff tuples
outcomez = strat_1_envs.outcomez   # prisoner's dilemma outcome space
choices_n = strat_1_envs.choices_n # Nr. of choice options
weather_types = strat_1_envs.weather_types   # environments/weather types raw
weather_pairs = strat_1_envs.weather_pairs   # environments/weather combinations
envs_n = strat_1_envs.envs_n     # Nr. of weather combinations/envs
wtyp_n = strat_1_envs.wtyp_n     # Nr. of possible weathers in env
days_n = strat_1_envs.days_n      # Nr. of time-points
states_n = strat_1_envs.states_n  # 4 food point states
import strat_4_Q_learn_lib_test # agent library
import strat_1_game             # game rules

# =============================================================================
# Set up training pipe-line
# =============================================================================
# Hyperparameters: Nr of episodes, decaying learning rate schedule
episodes = 200_000
alpha_schedule = strat_4_Q_learn_lib_test.create_alpha_schedule(num_episodes = 200_000, \
                                                        alpha_decay = 0.99997)

# Training function
def Q_train(n, att):
    
    sys.stdout = open(os.devnull, 'w')  # block print

    while n + 1 > 0:
        # Instantiating Q-learner
        Q_player = strat_4_Q_learn_lib_test.Ql_agent()
        
        for epi in range(episodes):
            # Reset game
            game_env = strat_1_game.set_game()
            # Get current alpha
            learning_rate = alpha_schedule[epi]
            # Initialize opponent
            att_cur = att
            # Play the game for two time-points
            for day_i in range(days_n):
                # Update opponent
                opponent = strat_4_Q_learn_lib_test.agent(att_cur)
                # Get env state
                game_env.get_weather()
                # Get player states
                opponent.get_states(game_env.env_i, game_env.typ_i, day_i, 
                                    game_env.sta_i, game_env.sta_j)
                Q_player.get_states(game_env.env_i, game_env.typ_i, day_i, 
                                     game_env.sta_i, game_env.sta_j)
                # Get actions
                opponent.get_action()
                Q_player.get_action()
                # Evaluate outcome
                game_env.step(Q_player.action, opponent.action)
                # Update Q and transition tablese
                Q_player.Qv_scaling(opponent.action, opponent.p_atck,
                                    game_env.p_success, game_env.success)
                Q_player.Q_learning(game_env.next_sta_i, game_env.next_sta_j, learning_rate)
                # Update agents' states
                game_env.update_states()
                opponent_tit = ['fora', 'atck'][['friendly', 'egoistic'].index(att)] #Q_player.action     # Set tit-for-tat requirement
                att_cur = ['friendly', 'egoistic'][['fora', 'atck'].index(opponent_tit)]
        
        n -= 1
        return Q_player
        
# =============================================================================
# Train Q-learner with multicore parallel processing
# =============================================================================
N = 8  # Nr. of Q-learning runs
att = ["friendly" for i in range(N)]
Q_group = Parallel(n_jobs=8)(delayed(Q_train)(i, att[i]) for i in range(N))
sys.stdout = sys.__stdout__ # enable print

# =============================================================================
# Get Q-table average and policies (Nash and max)
# =============================================================================
# Get averages state-action values
Q_average = np.mean([Q_group[i].Q_table for i in range(N)], axis = 0)
Q_table_sa = (
    (Q_average[:,:,0:states_n-1,:,:,0,0] + Q_average[:,:,0:states_n-1,:,:,0,1]))/2 - (
        Q_average[:,:,0:states_n-1,:,:,1,0] + Q_average[:,:,0:states_n-1,:,:,1,1])/2
"""
Q_table_sa:
    Averaged binary state-action value D-C.
    If Q_table_sa > 0 --> defect
    If Q_table_sa < 0 --> cooperate
"""
# Optimal policy: Nash equilibrium
Q_group[0].get_piNash()
pi_Nash = Q_group[0].pi_Nash
# Optimal policy: max principle
Q_group[0].get_piMax()
pi_max = Q_group[0].pi_max

# Create DFs
def nested_df(Q):
    iterables = [["t-" + str(i+1) for i in range(days_n)],["\nplayer e" + str(i) for i in range(states_n)]]
    columners = [["weather" + str(i+1) for i in range(wtyp_n)],["\nagent e" + str(i) for i in range(states_n)]]
    l_wea = []
    for wea_i in range(wtyp_n):
        l_days = []
        for day_i in range(days_n):
            globals()["time-point"+str(day_i)] = pd.DataFrame(Q[wea_i, day_i])
            l_days.append(globals()["time-point"+str(day_i)])
        globals()["weather"+str(wea_i)] = pd.concat(l_days).reset_index(drop = True)
        l_wea.append(globals()["weather"+str(wea_i)])
    df_Q = pd.concat(l_wea, axis = 1).reset_index(drop = True)
    df_Q.index = pd.MultiIndex.from_product(iterables, names=["days", "states_self"])
    df_Q.columns = pd.MultiIndex.from_product(columners, names=["weather_types", "states_other"])
    return df_Q
pi_max_C = 1 - pi_max
Q_strategy = nested_df(pi_max_C[0])

# =============================================================================
# Visualize policies with modified p attack
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt
policies = [Q_strategy]
pi_names = ["$\\mathit{p}$ cooperate Q learner"]
# Set figure
fig,ax = plt.subplots(figsize =(8, 8))
# Create plot
plotted = sns.heatmap(policies[0], linewidths=0.5, annot=True, ax = ax,
            cbar= False,
            vmin=-1, vmax=1)
ax.tick_params(axis='x',which='major',direction='out',length=10,width=2,color='black',pad=15,labelsize=15,labelcolor='black',
               labelrotation=75)
ax.tick_params(axis='y',which='major',direction='out',length=10,width=2,color='black',pad=15,labelsize=15,labelcolor='black',
               labelrotation=0)
ax.title.set_text(pi_names[0])
ax.title.set_size(25)
ax.set_ylabel('time-points (t)\nplayer energy (e)', fontsize = 18)
ax.set_xlabel('weather types (1: bad, 2: good)\nagent energy (e)', fontsize = 18)
b, t = plt.ylim()
ax.hlines(y = states_n, xmin = b, xmax = t, colors = 'black', lw = 2)
ax.hlines(y = states_n*2, xmin = b, xmax = t, colors = 'black', lw = 3)
ax.axhline(y=0, color='k',linewidth=10)
ax.axhline(y=states_n*days_n, color='k',linewidth=10)
ax.axvline(x=0, color='k',linewidth=10)
ax.axvline(x=states_n*wtyp_n, color='k',linewidth=10)
ax.axvline(x=states_n, color='k',linewidth=10)
ax.axvline(x=1, color='r',linewidth=10)
ax.axvline(x=states_n +1, color='r',linewidth=10)
ax.axhline(y=1, color='r', linewidth=10)
ax.axhline(y=states_n + 1, color='r', linewidth=10)

# # Print out results
# print("========================")
# print("Q-player Nash equilibria")
# print("========================")
# print(pi_Nash)
# print("=======================")
# print("Q-player greedy optimum")
# print("=======================")
# print(pi_max)

# # =============================================================================
# # Evaluate mixed Nash equilibrium
# # =============================================================================
# def exists_better_strategy(player, cur_strategy, cur_payoff, other_strategy, payoffs_df, strategies):
#     other_player = 'p2' if player == 'p1' else 'p1'
#     sdf = payoffs_df[payoffs_df[other_player + '_strategy'] == other_strategy]
#     for i in sdf.index:
#         if sdf.loc[i, player + '_payoff'] > cur_payoff:
#             return True
#     return False

# # Pure equilibrium
# def get_pure_nash_equilibriums(payoffs_df, p1_strategies, p2_strategies):
#     nash_equlibriums = []
#     for i in range(len(payoffs_df)):
#         cur_state = payoffs_df.loc[i]
#         p1_payoff, p2_payoff = cur_state['p1_payoff'], cur_state['p2_payoff']
#         p1_strategy, p2_strategy = cur_state['p1_strategy'], cur_state['p2_strategy']
#         nash_equlibrium_found = True
#         if exists_better_strategy('p1', p1_strategy, p1_payoff, p2_strategy, payoffs_df, p1_strategies):
#             nash_equlibrium_found = False
#             continue
#         if exists_better_strategy('p2', p2_strategy, p2_payoff, p1_strategy, payoffs_df, p2_strategies):
#             nash_equlibrium_found = False
#             continue
#         if nash_equlibrium_found:
#             nash_equlibriums.append((p1_strategy, p2_strategy))
#     return None if len(nash_equlibriums) == 0 else nash_equlibriums

# # Mixed equilibrium
# def get_mixed_nash_equilibriums(payoffs_df, p1_strategies, p2_strategies):
#     global b
#     m, n = len(p1_strategies), len(p2_strategies)
#     assert(m == n) # assuming player1 and player2 have same number of strategies, for simplicity
#     A = np.zeros((m, m))
#     b = [1] + [0]*(m-1)
#     A[0] = [1]*m  # p_1 + p_2 + ... + p_m = 1
#     for j in range(n-1):
#         for i in range(m):
#             s, s1, s2 = p1_strategies[i], p2_strategies[j], p2_strategies[j+1]
#             A[j+1, i] = payoffs_df.loc[(payoffs_df['p1_strategy'] == s) & (payoffs_df['p2_strategy'] == s1), 'p2_payoff']
#             A[j+1, i] -= payoffs_df.loc[(payoffs_df['p1_strategy'] == s) & (payoffs_df['p2_strategy'] == s2), 'p2_payoff']
#     # print("player_1:", A, b)
#     det = np.linalg.det(A)
#     if det == 0:
#         ps = np.array([np.nan, np.nan])
#     else:
#         ps = np.linalg.solve(A, b)
#     A = np.zeros((n, n))
#     b = [1] + [0]*(n-1)
#     A[0] = [1]*n  # q_1 + q_2 + ... + q_n = 1
#     for j in range(m-1):
#         for i in range(n):
#             s, s1, s2 = p2_strategies[i], p1_strategies[j], p1_strategies[j+1]
#             A[j+1, i] = payoffs_df.loc[(payoffs_df['p2_strategy'] == s) & (payoffs_df['p1_strategy'] == s1), 'p1_payoff']
#             A[j+1, i] -= payoffs_df.loc[(payoffs_df['p2_strategy'] == s) & (payoffs_df['p1_strategy'] == s2), 'p1_payoff']
#     # print("player_2:", A, b)
#     det = np.linalg.det(A)
#     if det == 0:
#         qs = np.array([np.nan, np.nan])
#     else:
#         qs = np.linalg.solve(A, b)
#     return (ps, qs)

# # Loop through state pairs and find equilibria
# eq_table = np.empty((envs_n, wtyp_n, days_n,states_n, states_n), dtype=object)
# p1_strategies = ['F', 'A']
# p2_strategies = ['F', 'A']
# for i_env in range(envs_n):
#     for i_typ in range(wtyp_n):
#         for i_day in range(days_n):
#             for i_sta in range(states_n):
#                 for j_sta in range(states_n):
#                     # Expected payoffs plazer 1
#                     R1 = Q_average[i_env,i_typ,i_day,i_sta,j_sta,1,1]
#                     S1 = Q_average[i_env,i_typ,i_day,i_sta,j_sta,1,0]
#                     T1 = Q_average[i_env,i_typ,i_day,i_sta,j_sta,0,1]
#                     P1 = Q_average[i_env,i_typ,i_day,i_sta,j_sta,0,0]
#                     # Expected payoffs plazer 2                    
#                     R2 = Q_average[i_env,i_typ,i_day,j_sta,i_sta,1,1]
#                     S2 = Q_average[i_env,i_typ,i_day,j_sta,i_sta,1,0]
#                     T2 = Q_average[i_env,i_typ,i_day,j_sta,i_sta,0,1]
#                     P2 = Q_average[i_env,i_typ,i_day,j_sta,i_sta,0,0]
#                     payoffs_df = pd.DataFrame({'p1_strategy': ['F', 'F', 'A', 'A'],
#                                                'p2_strategy': ['F', 'A', 'F', 'A'],
#                                                'p1_payoff': [R1, S1, T1, P1],
#                                                'p2_payoff': [R2, T2, S2, P2]})
#                     # Evaluate pure and mixed equilibria
#                     ne = get_pure_nash_equilibriums(payoffs_df, p1_strategies, p2_strategies)
#                     ps, qs = get_mixed_nash_equilibriums(payoffs_df, p1_strategies, p2_strategies)
#                     if abs(ps[0]) > 1 or abs(ps[1]) > 1:
#                         ps = np.clip(ps, 0, 1)
#                     if abs(qs[0]) > 1 or abs(qs[1]) > 1:
#                         qs = np.clip(qs, 0, 1)
#                     eq_table[i_env,i_typ,i_day,i_sta,j_sta] = [ne, ps, qs]

# # Expected payoffs plazer 1
# R1 = Q_average[0,0,0,2,2,1,1]
# S1 = Q_average[0,0,0,2,2,1,0]
# T1 = Q_average[0,0,0,2,2,0,1]
# P1 = Q_average[0,0,0,2,2,0,0]
# # Expected payoffs plazer 2                    
# R2 = Q_average[0,0,0,2,2,1,1]
# S2 = Q_average[0,0,0,2,2,1,0]
# T2 = Q_average[0,0,0,2,2,0,1]
# P2 = Q_average[0,0,0,2,2,0,0]
# payoffs_df = pd.DataFrame({'p1_strategy': ['F', 'F', 'A', 'A'],
#                            'p2_strategy': ['F', 'A', 'F', 'A'],
#                            'p1_payoff': [R1, S1, T1, P1],
#                            'p2_payoff': [R2, T2, S2, P2]})
# # Evaluate pure and mixed equilibria
# ne = get_pure_nash_equilibriums(payoffs_df, p1_strategies, p2_strategies)
# ps, qs = get_mixed_nash_equilibriums(payoffs_df, p1_strategies, p2_strategies)
# if abs(ps[0]) > 1 or abs(ps[1]) > 1:
#     ps = np.clip(ps, 0, 1)
# if abs(qs[0]) > 1 or abs(qs[1]) > 1:
#     qs = np.clip(qs, 0, 1)

# import nashpy as nash
# eq_table = np.empty((envs_n, wtyp_n, days_n,
#                      states_n, states_n), dtype=object)
# for i_env in range(0, envs_n):
#     for i_typ in range(0, wtyp_n):
#         for i_day in range(days_n):
#             for i_sta in range(0, states_n):
#                 for j_sta in range(0, states_n):
#                     A = np.array([[
#                         Q_group[0].Q_table[
#                             i_env,i_typ,i_day,
#                             i_sta,j_sta,1,1],
#                         Q_group[0].Q_table[
#                             i_env,i_typ,i_day,
#                             i_sta,j_sta,0,1]], [
#                                 Q_group[0].Q_table[
#                                         i_env,i_typ,i_day,
#                                         i_sta,j_sta,1,0],
#                                 Q_group[0].Q_table[
#                                             i_env,i_typ,i_day,
#                                             i_sta,j_sta,0,0]]])
#                     game = nash.Game(A)
#                     a = [eq for eq in game.support_enumeration()]
#                     eq_table[
#                             i_env,i_typ,i_day,
#                             i_sta,j_sta] = a