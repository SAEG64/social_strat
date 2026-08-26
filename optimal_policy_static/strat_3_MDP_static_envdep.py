#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  3 11:19:43 2023

@author: sergej
"""

# %% # ========================================================================
# Run dynamic programming for MDP with static agents allD, allC, random
# =============================================================================
# Prerequisites
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# import nashpy as nash
# from copy import deepcopy
import os
path = os.path.dirname(__file__)+"/"
os.chdir(path)
# Environment
import strat_1_envs
gain = strat_1_envs.gain
cost = strat_1_envs.cost
payoffs = strat_1_envs.payoffs
states_n = strat_1_envs.states_n     # 0 life points, 1 life point, 2 life points
days_n = 3#strat_1_envs.days_n         # Nr. of timpe-points
players_n = strat_1_envs.players_n   # Nr. of players
choices_n = strat_1_envs.choices_n   # Nr. of randoms
outcome_n = strat_1_envs.outcome_n   # Nr. of possile outcomes
weather_types = strat_1_envs.weather_types # possible weather types
weather_pairs = strat_1_envs.weather_pairs # possible combis with 2 weathers
envs_n = strat_1_envs.envs_n     # Nr. of weather combinations/envs
wtyp_n = strat_1_envs.wtyp_n     # Nr. of possible weathers in env
R, S, T, P = 0, 1, 2, 3          # encode game-theory outcomes
X_enc = [R, S, T, P]
Y_enc = [R, T, S, P]
payoffs = ['R','S','T','P']
gains = [1,0,1,-1]
costs = [-1,-2,1,-1]
s = states_n

# MDP settings
l_tom = 5
ws_ls = [0]
beta = 100000

# Get agent strategies
from strat_2_agent_policies_envdep import agents
#path_agents = path + "agents"
env_paras = [#'0.2, 0.3', 
             '0.2, 0.4',
             #'0.3, 0.4'
             ]

# Softmax for max policy
def soft_max(q_diff, beta):
    return 1 / (1 + np.exp(-q_diff*beta))

# =============================================================================
# Design transition matrix
# =============================================================================
## Transition probabilities
def prob(i_env, i_typ, outcome):
    p_enc = "p" + outcome
    return weather_pairs[i_env][i_typ][p_enc]
## Matrix raw
trans_mat = np.zeros((days_n+1, envs_n, wtyp_n, choices_n*choices_n, states_n*states_n, states_n*states_n))
# Get transitions for both players "alive"
for i_day in range(days_n+1):
    
    for i_env in range(envs_n):
        
        for i_typ in range(wtyp_n):
            
            for i_sta in range(1, states_n):
                
                for j_sta in range(1, states_n):
                    
                    for i_out in range(outcome_n):
                        
                        # Encode outcome
                        x_enc = X_enc[i_out]
                        y_enc = Y_enc[i_out]
                        x_p = payoffs[x_enc]
                        if x_p == 'T':
                            x_p = 'S'
                        
                        # Encode gains and losses
                        x_gain = gains[x_enc]
                        y_gain = gains[y_enc]
                        x_cost = costs[x_enc]
                        y_cost = costs[y_enc]
                        
                        # Encode current state
                        ij_sta = s*i_sta+j_sta
                        print('===========')
                        print('payoff X:', payoffs[x_enc])
                        print('payoff Y:', payoffs[y_enc])
                        print('===========')
                        print('current states')
                        print('X player:', i_sta)
                        print('Y player:', j_sta)
                        print('encoded mutual state:', ij_sta)
                        print('===========')

                        # Encode transitions gain
                        x_sta = np.clip(i_sta+x_gain, 0, states_n-1)
                        y_sta = np.clip(j_sta+y_gain, 0, states_n-1)
                        xy_sta = s*x_sta + y_sta
                        trans_mat[i_day, i_env, i_typ, i_out, ij_sta, xy_sta] = prob(i_env, i_typ, x_p)
                        print('future states succ')
                        print('X player:', x_sta)
                        print('Y player:', y_sta)
                        print('encoded mutual state:', xy_sta)
                        print('transition probability:', prob(i_env, i_typ, x_p))
                        
                        # Encode transitions loss
                        x_sta = np.clip(i_sta+x_cost, 0, states_n-1)
                        y_sta = np.clip(j_sta+y_cost, 0, states_n-1)
                        xy_sta = s*x_sta + y_sta
                        trans_mat[i_day, i_env, i_typ, i_out, ij_sta, xy_sta] = 1-prob(i_env, i_typ, x_p)
                        print()
                        print('future states loss')
                        print('X player:', x_sta)
                        print('Y player:', y_sta)
                        print('encoded mutual state:', xy_sta)
                        print('transition probability:', 1-prob(i_env, i_typ, x_p))
                        print()
                        print('transition vector:', trans_mat[i_day, i_env, i_typ, i_out, ij_sta, :])
                        print()
                        
# =============================================================================
#               Transitions if one player "dead"
# =============================================================================
                # Encode current state Y "dead"
                j_sta = 0
                ij_sta = s*i_sta+j_sta
                y_sta = j_sta
                print('==================')
                print(' player Y is "dead"')
                print('==================')
                print('current states')
                print('X player:', i_sta)
                print('Y player:', j_sta)
                print('encoded mutual state:', ij_sta)
                print('==================')
                
                # Encode transitions gain X
                x_sta = np.clip(i_sta+gain, 0, states_n-1)
                xy_sta = s*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, R, ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, S, ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                print('future states succ')
                print('X player:', x_sta)
                print('Y player:', y_sta)
                print('encoded mutual state:', xy_sta)
                print('transition probability:', prob(i_env, i_typ, x_p))
                
                # Encode transitions loss X
                x_sta = np.clip(i_sta+cost, 0, states_n-1)
                xy_sta = s*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, R, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, S, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, T, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                trans_mat[i_day, i_env, i_typ, P, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                print()
                print('future states loss')
                print('X player:', x_sta)
                print('Y player:', y_sta)
                print('encoded mutual state:', xy_sta)
                print('transition probability:', 1-prob(i_env, i_typ, x_p))
                print()
                print('transition vectors fora:\n', trans_mat[i_day, i_env, i_typ, R, ij_sta, :])
                print(trans_mat[i_day, i_env, i_typ, S, ij_sta, :])
                print('transition vectors atck:\n', trans_mat[i_day, i_env, i_typ, T, ij_sta, :])
                print(trans_mat[i_day, i_env, i_typ, P, ij_sta, :])
                print()
                
                # Encode current state X "dead"
                ij_sta = s*j_sta+i_sta
                x_sta = j_sta
                print('==================')
                print(' player X is "dead"')
                print('==================')
                print('current states')
                print('X player:', j_sta)
                print('Y player:', i_sta)
                print('encoded mutual state:', ij_sta)
                print('==================')
                
                # Encode transitions gain Y
                y_sta = np.clip(i_sta+gain, 0, states_n-1)
                xy_sta = s*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, Y_enc[R], ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, Y_enc[S], ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                print('future states succ')
                print('X player:', x_sta)
                print('Y player:', y_sta)
                print('encoded mutual state:', xy_sta)
                print('transition probability:', prob(i_env, i_typ, x_p))
                
                # Encode transitions loss Y
                y_sta = np.clip(i_sta+cost, 0, states_n-1)
                xy_sta = s*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, Y_enc[R], ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, Y_enc[S], ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, Y_enc[T], ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                trans_mat[i_day, i_env, i_typ, Y_enc[P], ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                print()
                print('future states loss')
                print('X player:', x_sta)
                print('Y player:', y_sta)
                print('encoded mutual state:', xy_sta)
                print('transition probability:', 1-prob(i_env, i_typ, x_p))
                print()
                print('transition vectors fora:\n', trans_mat[i_day, i_env, i_typ, R, ij_sta, :])
                print(trans_mat[i_day, i_env, i_typ, S, ij_sta, :])
                print('transition vectors atck:\n', trans_mat[i_day, i_env, i_typ, T, ij_sta, :])
                print(trans_mat[i_day, i_env, i_typ, P, ij_sta, :])
                print()
                
# =============================================================================
#           Transitions if both players dead
# =============================================================================
            trans_mat[i_day, i_env, i_typ, :, 0, 0] = 1
            print('======================')
            print('both players are "dead"')
            print('======================')
            print('transition vectors', trans_mat[i_day, i_env, i_typ, :, 0, :])
            print()

# =============================================================================
# Backwards induction function
# =============================================================================
def runDynamo(ws, r_table_X, r_table_Y, agent, v_table):
    
    for i_day in range(days_n)[::-1]: # loop backwards for time-points
    
        for i_env in range(envs_n):
            
            for i_typ in range(wtyp_n):
                
                for j_sta in range(states_n):
            
                    for i_sta in range(states_n):
                        
                        for i_out in range(choices_n*choices_n):
                            
                            # Encode current states
                            ij_sta = 3*i_sta+j_sta
                            
                            # Encode outcome
                            x_enc = X_enc[i_out]
                            y_enc = Y_enc[i_out]
                            
                            # Transition vectorX
                            trans_vec_X = (
                                trans_mat[i_day, i_env, i_typ, x_enc, ij_sta, :])
                            trans_vec_Y = (
                                trans_mat[i_day, i_env, i_typ, x_enc, ij_sta, :])
                            
                            # State value vectors ('rewards')
                            rew_vec_X = r_table_X[i_env,i_day+1,ij_sta,:]
                            rew_vec_Y = r_table_Y[i_env,i_day+1,ij_sta,:]
                            
                            # Choice probability player Y
                            y = agent[i_env][i_typ][i_day][j_sta][i_sta]
                            p_y = y
                            if x_enc == S or x_enc == P:
                                p_y = 1-y
                            
                            # Update state-action value
                            V = ((
                                (1-ws) * np.dot(trans_vec_X, rew_vec_X)) + (
                                    (ws) * np.dot(trans_vec_Y, rew_vec_Y)))*p_y
                            if i_sta != 0:  # Assure prosoc indifferent when dead
                                v_table[i_env,i_typ,x_enc,i_day,ij_sta,:] += V
                            
                            # v_table_opp[i_env, i_typ,Y_enc[c],i_day,j_sta,i_sta] += np.dot(trans_vec_Y, rew_vec_Y)
                            
                            print("=================================================================")
                            print("Player X transition vector:", trans_vec_X)
                            print('Player X reward vector t+1:', r_table_X[i_env,i_day+1,ij_sta,:])
                            print("Player Y transition vector:", trans_vec_Y)
                            print('Player Y reward vector t+1:', r_table_Y[i_env,i_day+1,ij_sta,:])
                            print()
                            print("Player X RSTP:", ['R','S','T','P'][x_enc])
                            print("Player Y RSTP:", ['R','S','T','P'][y_enc])
                            print('Choice player Y:', 'C' if y_enc == 0 or y_enc == 1 else 'D')
                            print('Probab choice Y:', p_y)
                            print('State-action value:', V)
                            print()
                        foraR, foraS = v_table[i_env,i_typ,R,i_day,ij_sta,ij_sta], v_table[i_env,i_typ,S,i_day,ij_sta,ij_sta]
                        atckT, atckP = v_table[i_env,i_typ,T,i_day,ij_sta,ij_sta], v_table[i_env,i_typ,P,i_day,ij_sta,ij_sta]
                        # Action values
                        coop = sum([foraR,foraS])
                        comp = sum([atckT,atckP])
                        
                        
                        # Rewward update
                        rew = np.max([coop,comp])
                        r_table_X[i_env,i_day,:,ij_sta] += rew/wtyp_n
                        r_table_X[i_env,i_day,:,ij_sta] = np.clip(r_table_X[i_env,i_day,:,ij_sta],-1,0)
                        print("===============================")
                        print("Player X value_coop:", coop)
                        print("Player X value_comp:", comp)
                        print("Argmax of choice options:", ['C', 'D'][np.argmax([coop,comp])] if coop != comp else "indif")
                        print("Updated state value curr:", rew/wtyp_n)
                        # print('action diff C-D:', coop-comp)
                        print()
                        print("Day Nr.:", i_day)
                        print("Weather:", i_typ)
                        print("Player X energy:", i_sta)
                        print("Player Y energy:", j_sta)
                        print('Mutual state XY:', ij_sta)
                        print()
                        print('reward table t+0:\n', r_table_X[i_env,i_day,:,:])
                        print("============================================================")
                        print("============================================================")
                        print()
                        
                        # ## Nash equilibrias
                        # # Evaluate equilibria
                        # A = np.array([[foraR, foraS], [atckT, atckP]])
                        # B = np.array([[fora21, atck21], [fora22, atck22]])
                        # pd = nash.Game(A,B)
                        # print("=================================================================")
                        # print(pd)
                        # print("\n")
                        # equilibria = pd.support_enumeration()
                        # eqs = [eq for eq in equilibria]
                        # eq_table[
                        #         i_env, i_typ,i_day,
                        #         i_sta,j_sta] = eqs
                        # print(eqs[:])
                        # # Update reward table Player X
                        # coop = sum([foraR,foraS])*y
                        # comp = sum([atckT,atckT])*(1-y)
                        # rew = [coop, comp][np.argmax(eqs[0][0])]
                        # r_table[i_env, i_typ,i_day,i_sta,j_sta] += rew
                        # r_table[i_env, i_typ,i_day,i_sta,j_sta] = np.clip(r_table[i_env, i_typ,i_day,i_sta,j_sta],-1,0)
                        # # Update reward table Player Y
                        # coop = sum([fora21,fora22])*y
                        # comp = sum([atck21,atck21])*(1-y)
                        # rew = [coop, comp][np.argmax(eqs[0][1])]
                        # r_table_opp[i_env, i_typ,i_day,j_sta,i_sta] += rew
                        # r_table_opp[i_env, i_typ,i_day,j_sta,i_sta] = np.clip(r_table_opp[i_env, i_typ,i_day,j_sta,i_sta],-1,0)
                        # print("=================================================================")
                        print()
                    
    # Crop R-tables
    # r_table = r_table[:,:-1,:,:]
    # Binarized MDP values
    v_Table_mark = (v_table[:,:,S,:,:,:]+v_table[:,:,R,:,:,:]) - (v_table[:,:,T,:,:,:]+v_table[:,:,P,:,:,:])
    v_Table_mark = v_Table_mark[:,:,:days_n].reshape(envs_n,wtyp_n,days_n,states_n,states_n,states_n,states_n)[:,:,:,:,:,0,0]
    # print("==========================================")
    # print("VALUE TABLE")
    # print(v_table[:,T,:,:,:]+v_table[:,P,:,:,:]-v_table[:,S,:,:,:]-v_table[:,R,:,:,:])
    piTable_mark = np.vectorize(soft_max)(v_Table_mark[:,:,0:days_n,:,:,], beta)
    # piTable_mark = piTable_mark[:,:,:days_n].reshape(envs_n,wtyp_n,days_n,states_n,states_n,states_n,states_n)[:,:,:,:,:,0,0]
    print()
    # piTable_mark = v_Table_mark
    return piTable_mark, v_Table_mark

# =============================================================================
# Run dynamic programming
# =============================================================================
all_values = []
all_polies = []
all_policies = []
for i in range(len(ws_ls)):
    valis = []
    polis = []
    policies = []
    for j in range(len(agents)):
        ws = ws_ls[i]
        ## Prosocial agent
        agent = agents[j]
        # Initialize R-tables | "death" state reward -1
        r_table_X = np.zeros((envs_n, days_n+1, states_n*states_n, states_n*states_n))
        r_table_X[:,:,:,:3] = -1
        r_table_Y = np.zeros((envs_n, days_n+1, states_n*states_n, states_n*states_n))
        r_table_Y[:,:,:,0::3] = -1
        # Initialize state-action values
        v_table = np.zeros((envs_n, wtyp_n, outcome_n, days_n, states_n*states_n, states_n*states_n))
        # Run MDP
        pi, vi = runDynamo(ws, r_table_X, r_table_Y, agent, v_table)
        valis.append(vi)
        polis.append(pi)
        
        # =============================================================================
# Run dynamic programming
# =============================================================================

all_values = []
all_polies = []
all_policies = []

for i in range(len(ws_ls)):

    valis = []
    polis = []
    policies = []

    for j in range(len(agents)):

        ws = ws_ls[i]
        agent = agents[j]

        # Initialize R-tables | "death" state reward -1
        r_table_X = np.zeros(
            (envs_n, days_n+1,
             states_n*states_n,
             states_n*states_n)
        )
        r_table_X[:, :, :, :3] = -1

        r_table_Y = np.zeros(
            (envs_n, days_n+1,
             states_n*states_n,
             states_n*states_n)
        )
        r_table_Y[:, :, :, 0::3] = -1

        # Initialize state-action values
        v_table = np.zeros(
            (
                envs_n,
                wtyp_n,
                outcome_n,
                days_n,
                states_n*states_n,
                states_n*states_n
            )
        )

        # Run MDP
        pi, vi = runDynamo(
            ws,
            r_table_X,
            r_table_Y,
            agent,
            v_table
        )

        valis.append(vi)
        polis.append(pi)

        # =====================================================================
        # Convert multidimensional numpy array to pandas
        # =====================================================================

        # Row MultiIndex:
        # Day × Player energy
        iterables = [
            ["day " + str(i+1) for i in range(days_n)],
            ["energy " + str(i) for i in range(states_n)]
        ]

        # Column MultiIndex:
        # Weather × Agent energy
        columners = [
            ["bad weather", "good weather"],
            ["energy " + str(i) for i in range(states_n)]
        ]

        weather_names = [
            "bad weather",
            "good weather"
        ]

        env_pi = []

        for i_env in range(envs_n):

            l_wea = []

            for wea_i in range(wtyp_n):

                l_days = []

                for day_i in range(days_n):

                    globals()[
                        "time-point" + str(day_i)
                    ] = pd.DataFrame(
                        pi[i_env, wea_i, day_i]
                    )

                    l_days.append(
                        globals()[
                            "time-point" + str(day_i)
                        ]
                    )

                # Create the corresponding weather dataframe
                globals()[
                    weather_names[wea_i]
                ] = pd.concat(
                    l_days
                ).reset_index(drop=True)

                # Append exactly the object just created
                l_wea.append(
                    globals()[
                        weather_names[wea_i]
                    ]
                )

            # Bad-weather and good-weather matrices side-by-side
            df_pi = pd.concat(
                l_wea,
                axis=1
            ).reset_index(drop=True)

            # Add row MultiIndex
            df_pi.index = pd.MultiIndex.from_product(
                iterables,
                names=[
                    "Day",
                    "Player energy"
                ]
            )

            # Add column MultiIndex
            df_pi.columns = pd.MultiIndex.from_product(
                columners,
                names=[
                    "Weather",
                    "Agent energy"
                ]
            )

            env_pi.append(df_pi)

        # Store this agent's environment(s)
        policies.append(env_pi)

    # Store all three agents for this attitude
    all_values.append(valis)
    all_polies.append(polis)
    all_policies.append(policies)

# %% ==========================================================================
# Plot optimal policies: one subplot per agent
# =============================================================================

agent_names = ['All Defect', 'All Cooperate', 'Random']

for i_att in range(len(ws_ls)):

    fig, axn = plt.subplots(
        1,
        len(agents),
        figsize=(27, 13),
        sharex=True,
        sharey=True
    )

    fig.suptitle(
        'Optimal Policy Against Different Agents\n'
        'Foraging = 1, Looting = 0',
        fontsize=34,
        fontweight='bold',
        y=1.03
    )

    for i_opp, ax in enumerate(axn.flat):

        # One environment only
        policy = all_policies[i_att][i_opp][0]

        sns.heatmap(
            policy,
            linewidths=1.0,
            linecolor='white',
            annot=True,
            fmt='.2f',
            annot_kws={
                "fontsize": 18,
                "fontweight": "bold"
            },
            ax=ax,
            cbar=False,
            vmin=0,
            vmax=1,
            square=True
        )

        ax.set_title(
            agent_names[i_opp],
            fontsize=28,
            fontweight='bold',
            pad=20
        )

        ax.tick_params(
            axis='x',
            which='major',
            direction='out',
            length=7,
            width=1.5,
            pad=10,
            labelsize=16,
            labelrotation=75
        )

        ax.tick_params(
            axis='y',
            which='major',
            direction='out',
            length=7,
            width=1.5,
            pad=10,
            labelsize=16,
            labelrotation=0
        )

        ax.set_ylabel(
            'Day × Player Energy',
            fontsize=21,
            fontweight='bold',
            labelpad=15
        )

        ax.set_xlabel(
            'Weather Type × Agent Energy',
            fontsize=21,
            fontweight='bold',
            labelpad=15
        )

    plt.tight_layout()
    plt.show()
    
# # =============================================================================
# # Get divergence between optimal policies with different ws
# # =============================================================================
# diff_policies = []
# for i in range(len(all_policies[0])):
#     att_diff = []
#     for i_env in range(wtyp_n):
#         strat_diff = abs(all_policies[0][i][i_env]-all_policies[1][i][i_env])
#         att_diff.append(strat_diff)
#     diff_policies.append(att_diff)
        
# ## Plot policy divergences
# for i_env in range(wtyp_n):
#     fig, axn = plt.subplots(len(diff_policies), figsize=(15, 100), sharex=True, sharey=True)
#     fig.suptitle('Absolute difference between egoistic\nand prosocial optimal policies\nagainst different agents\nfor ' + ['bad', 'good'][i_env] + ' environment', size = 80)
#     policies = [diff_policies[x][i_env] for x in range(len(diff_policies[i_env]))]
#     for i, ax in enumerate(axn.flat):
#         plotted = sns.heatmap(diff_policies[i][i_env], linewidths=0.5, annot=True, annot_kws={"fontsize":40},
#                               ax=ax, cbar=False, vmin=-1, vmax=1)
#         ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
#                         labelrotation=75)
#         ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
#                         labelrotation=0)
#         ax.title.set_text(pi_names[i])
#         ax.title.set_size(65)
#         ax.set_ylabel('time-points (t)\n+ player energy (e)', fontsize=50)
#         ax.set_xlabel(
#             'weather types (1: bad, 2: good)\n+ agent energy (e)', fontsize=50)
#         b, t = plt.ylim()
#         ax.hlines(y=states_n, xmin=b, xmax=t, colors='black', lw=2)
#         ax.hlines(y=states_n*2, xmin=b, xmax=t, colors='black', lw=3)
#         ax.axhline(y=0, color='k', linewidth=10)
#         ax.axhline(y=states_n*days_n, color='k', linewidth=10)
#         ax.axvline(x=0, color='k', linewidth=10)
#         ax.axvline(x=states_n*wtyp_n, color='k', linewidth=10)
#         ax.axvline(x=states_n, color='k', linewidth=10)
#         ax.axvline(x=1, color='r', linewidth=10)
#         ax.axhline(y=1, color='r', linewidth=10)
#         ax.axhline(y=states_n + 1, color='r', linewidth=10)
#         ax.axvline(x=states_n + 1, color='r', linewidth=10)
