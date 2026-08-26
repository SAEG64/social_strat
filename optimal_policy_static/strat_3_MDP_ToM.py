#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  3 11:19:43 2023

@author: sergej
"""

# %%
# =============================================================================
# Requirements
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
states_n = 3#strat_1_envs.states_n     # 0 life points, 1 life point, 2 life points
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
l_tom = 1
ws_ls = [0]
beta = 100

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
def runDynamo(ws, r_table_X, r_table_Y, v_table_X, v_table_Y, l_tom):
    
    pi_table_X = np.zeros((envs_n,wtyp_n,days_n,states_n,states_n))
    pi_table_Y = np.zeros((envs_n,wtyp_n,days_n,states_n,states_n))
    
    for i_day in range(days_n)[::-1]: # loop backwards for time-points
    
        for i_env in range(envs_n):
            
            for i_typ in range(wtyp_n):
                
                for j_sta in range(states_n):
            
                    for i_sta in range(states_n):
                        
                        for i_out in range(choices_n*choices_n):
                            
                            # Encode current states
                            ij_sta = s*i_sta+j_sta
                            
                            # Encode outcome
                            x_enc = X_enc[i_out]
                            y_enc = Y_enc[i_out]
                            
                            # Transition vector
                            trans_vec_X = (
                                trans_mat[i_day, i_env, i_typ, i_out, ij_sta, :])
                            trans_vec_Y = (
                                trans_mat[i_day, i_env, i_typ, i_out, ij_sta, :])
                            
                            # State value vectors ('rewards')
                            rew_vec_X = r_table_X[i_env,i_day+1,ij_sta,:]
                            rew_vec_Y = r_table_Y[i_env,i_day+1,ij_sta,:]
                            
                            # Get action values
                            V_x = (
                                np.dot(trans_vec_X, rew_vec_X))
                            V_y = ((
                                (1-ws) * np.dot(trans_vec_Y, rew_vec_Y)) + (
                                    (ws) * np.dot(trans_vec_X, rew_vec_X)))
                            
                            # Update state-action values
                            if i_sta != 0:  # Assure prosoc indifferent when dead
                                v_table_X[i_env,i_typ,i_out,i_day,ij_sta,:] = V_x
                            if j_sta != 0:  # Assure prosoc indifferent when dead
                                v_table_Y[i_env,i_typ,i_out,i_day,ij_sta,:] = V_y
                            
                            print('state X:', i_sta)
                            print('state Y:', j_sta)
                            print('Outcome X:', payoffs[i_out])
                            print('Outcome Y:', payoffs[y_enc])
                            print('Choice player X:', 'C' if x_enc == 0 or x_enc == 1 else 'D')
                            print('Choice player Y:', 'C' if y_enc == 0 or y_enc == 1 else 'D')
                            print("Transition vector for X:   ", trans_vec_X)
                            print('Player X reward vector t+1:', r_table_X[i_env,i_day+1,ij_sta,:])
                            print("Transition vector for Y:   ", trans_vec_Y)
                            print('Player Y reward vector t+1:', r_table_Y[i_env,i_day+1,ij_sta,:])
                            print()
                            print('Value X:', V_x)
                            print('Value Y:', V_y)
                            print()
                            print("=================================================================")
                        
                        # ToM level state-action value
                        y = 0.5 # p cooperation Y player
                        for i_tom in range(l_tom+1):
                            
                            foraR_X, foraS_X = v_table_X[i_env,i_typ,X_enc[R],i_day,ij_sta,ij_sta]*y, v_table_X[i_env,i_typ,X_enc[S],i_day,ij_sta,ij_sta]*(1-y)
                            atckT_X, atckP_X = v_table_X[i_env,i_typ,X_enc[T],i_day,ij_sta,ij_sta]*y, v_table_X[i_env,i_typ,X_enc[P],i_day,ij_sta,ij_sta]*(1-y)
                            coop_X = np.sum([foraR_X,foraS_X])
                            comp_X = np.sum([atckT_X,atckP_X])
                            
                            x = np.round(soft_max(coop_X-comp_X, beta),1) # p cooperate X player
                            foraR_Y, foraS_Y = v_table_Y[i_env,i_typ,Y_enc[R],i_day,ij_sta,ij_sta]*x, v_table_Y[i_env,i_typ,Y_enc[S],i_day,ij_sta,ij_sta]*(1-x)
                            atckT_Y, atckP_Y = v_table_Y[i_env,i_typ,Y_enc[T],i_day,ij_sta,ij_sta]*x, v_table_Y[i_env,i_typ,Y_enc[P],i_day,ij_sta,ij_sta]*(1-x)
                            coop_Y = np.sum([foraR_Y,foraS_Y])
                            comp_Y = np.sum([atckT_Y,atckP_Y])

                            y = round(soft_max(coop_Y-comp_Y, beta), 1) # p cooperate Y player
                        
                        # Override state-action values
                        if i_sta != 0:  # Assure prosoc indifferent when dead
                            v_table_X[i_env,i_typ,X_enc[R],i_day,ij_sta,:] = foraR_X
                            v_table_X[i_env,i_typ,X_enc[S],i_day,ij_sta,:] = foraS_X
                            v_table_X[i_env,i_typ,X_enc[T],i_day,ij_sta,:] = atckT_X
                            v_table_X[i_env,i_typ,X_enc[P],i_day,ij_sta,:] = atckP_X
                        if j_sta != 0:  # Assure prosoc indifferent when dead
                            v_table_Y[i_env,i_typ,Y_enc[R],i_day,ij_sta,:] = foraR_Y
                            v_table_Y[i_env,i_typ,Y_enc[S],i_day,ij_sta,:] = foraS_Y
                            v_table_Y[i_env,i_typ,Y_enc[T],i_day,ij_sta,:] = atckT_Y
                            v_table_Y[i_env,i_typ,Y_enc[P],i_day,ij_sta,:] = atckP_Y
                        
                        # Rewward update
                        rew_X = np.max([coop_X,comp_X])
                        r_table_X[i_env,i_day,:,ij_sta] += rew_X/wtyp_n
                        r_table_X[i_env,i_day,:,ij_sta] = np.clip(r_table_X[i_env,i_day,:,ij_sta],-1,0)
                        
                        rew_Y = np.max([coop_Y,comp_Y])
                        r_table_Y[i_env,i_day,:,ij_sta] += rew_Y/wtyp_n
                        r_table_Y[i_env,i_day,:,ij_sta] = np.clip(r_table_Y[i_env,i_day,:,ij_sta],-1,0)
                        
                        # Get policy
                        pi_table_X[i_env,i_typ,i_day,i_sta,j_sta] = np.argmax([comp_X, coop_X])
                        if coop_X == comp_X:
                            pi_table_X[i_env,i_typ,i_day,i_sta,j_sta] = 0.5
                        
                        pi_table_Y[i_env,i_typ,i_day,j_sta,i_sta] = np.argmax([comp_Y, coop_Y])
                        if coop_Y == comp_Y:
                            pi_table_Y[i_env,i_typ,i_day,j_sta,i_sta] = 0.5
                        print()
                        print("Player X value_coop:", coop_X)
                        print("Player X value_comp:", comp_X)
                        print("Argmax of choice options:", ['C', 'D'][np.argmax([coop_X,comp_X])] if coop_X != comp_X else "indif")
                        print("Updated state value curr:", rew_X/wtyp_n)
                        print()
                        print("Player Y value_coop:", coop_Y)
                        print("Player Y value_comp:", comp_Y)
                        print("Argmax of choice options:", ['C', 'D'][np.argmax([coop_Y,comp_Y])] if coop_Y != comp_Y else "indif")
                        print("Updated state value curr:", rew_Y/wtyp_n)
                        # print('action diff C-D:', coop-comp)
                        print()
                        print("Day Nr.:", i_day)
                        print("Env Nr.:", i_env)
                        print("Weather:", i_typ)
                        print("Player X energy:", i_sta)
                        print("Player Y energy:", j_sta)
                        print('Mutual state XY:', ij_sta)
                        print()
                        print('reward table X t+0:\n', r_table_X[i_env,i_day,:,:])
                        print()
                        print('reward table Y t+0:\n', r_table_Y[i_env,i_day,:,:])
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
    
    # Binarized MDP values
    # v_table_X = (v_table_X[:,:,X_enc[R],:,:,:]+v_table_X[:,:,X_enc[S],:,:,:]) - (v_table_X[:,:,X_enc[T],:,:,:]+v_table_X[:,:,X_enc[P],:,:,:])
    print('First order optimal policy')
    print(pi_table_X)
    print()
    # v_table_Y = (v_table_Y[:,:,Y_enc[R],:,:,:]+v_table_Y[:,:,Y_enc[S],:,:,:]) - (v_table_Y[:,:,Y_enc[T],:,:,:]+v_table_Y[:,:,Y_enc[P],:,:,:])
    print('Second order optimal policy')
    print(pi_table_Y)
    print()
    return pi_table_X, pi_table_Y, v_table_X, v_table_Y

# =============================================================================
# Run dynamic programming
# =============================================================================
valis_X = []
polis_X = []
valis_Y = []
polis_Y = []
policies_X = []
policies_Y = []
for i in range(len(ws_ls)):
    ws = ws_ls[i]
    ## Prosocial agent
    # Initialize R-tables | "death" state reward -1
    r_table_X = np.zeros((envs_n, days_n+1, states_n*states_n, states_n*states_n))
    r_table_X[:,:,:,:states_n] = -1
    r_table_Y = np.zeros((envs_n, days_n+1, states_n*states_n, states_n*states_n))
    r_table_Y[:,:,:,0::states_n] = -1
    # Initialize state-action values
    v_table_X = np.zeros((envs_n, wtyp_n, outcome_n, days_n, states_n*states_n, states_n*states_n))
    v_table_Y = np.zeros((envs_n, wtyp_n, outcome_n, days_n, states_n*states_n, states_n*states_n))
    # Run MDP
    pi_X, pi_Y, vi_X, vi_Y = runDynamo(ws, r_table_X, r_table_Y, v_table_X, v_table_Y, l_tom)
    valis_X.append(vi_X)
    polis_X.append(pi_X)
    valis_Y.append(vi_Y)
    polis_Y.append(pi_Y)
    
    # Policy tables to plot
    target_X = pi_X
    target_Y = pi_Y
    
    # Plot value functions of first two days
    fig, ax = plt.subplots(1, figsize=(12, 12))
    sns.set(font_scale=3)
    sns.heatmap(((vi_X[:,:,X_enc[R],:,:,:]+vi_X[:,:,X_enc[S],:,:,:]) - (vi_X[:,:,X_enc[T],:,:,:]+vi_X[:,:,X_enc[P],:,:,:]))[0,0,0,:,:])
    ax.tick_params(axis='x', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                    labelrotation=0)
    ax.tick_params(axis='y', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                    labelrotation=0)
    fig, axn = plt.subplots(1, figsize=(12, 12))
    sns.heatmap(((vi_X[:,:,X_enc[R],:,:,:]+vi_X[:,:,X_enc[S],:,:,:]) - (vi_X[:,:,X_enc[T],:,:,:]+vi_X[:,:,X_enc[P],:,:,:]))[0,0,1,:,:])
    ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                    labelrotation=0)
    ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                labelrotation=0)
    fig, axn = plt.subplots(1, figsize=(12, 12))
    sns.heatmap(((vi_Y[:,:,Y_enc[R],:,:,:]+vi_Y[:,:,Y_enc[S],:,:,:]) - (vi_Y[:,:,Y_enc[T],:,:,:]+vi_Y[:,:,Y_enc[P],:,:,:]))[0,0,0,:,:])
    ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                    labelrotation=0)
    ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                labelrotation=0)
    fig, axn = plt.subplots(1, figsize=(12, 12))
    sns.heatmap(((vi_Y[:,:,Y_enc[R],:,:,:]+vi_Y[:,:,Y_enc[S],:,:,:]) - (vi_Y[:,:,Y_enc[T],:,:,:]+vi_Y[:,:,Y_enc[P],:,:,:]))[0,0,1,:,:])
    ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                    labelrotation=0)
    ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                    labelrotation=0)
    
    # =============================================================================
    # convert multi dimensional numpy to pandas
    # =============================================================================
    # Multiindexing to plot policies
    iterables = [["t-" + str(i+1) for i in range(days_n)],
                 ["\nplayer e" + str(i) for i in range(states_n)]]
    columners = [["weather" + str(i+1) for i in range(wtyp_n)],
                 ["\nagent e" + str(i) for i in range(states_n)]]
    # First order policies
    env_pi = []
    for i_env in range(envs_n):
        l_wea = []
        for wea_i in range(wtyp_n):
            l_days = []
            for day_i in range(days_n):
                globals()["time-point"+str(day_i)] = pd.DataFrame(target_X[i_env, wea_i, day_i])
                l_days.append(globals()["time-point"+str(day_i)])
            globals()["weather"+str(wea_i)] = pd.concat(l_days).reset_index(drop = True)
            l_wea.append(globals()["weather"+str(wea_i)])
        df_pi = pd.concat(l_wea, axis = 1).reset_index(drop = True)
        df_pi.index = pd.MultiIndex.from_product(iterables, names=["days", "states_self"])
        df_pi.columns = pd.MultiIndex.from_product(columners, names=["weather_types", "states_other"])
        env_pi.append(df_pi)
    policies_X.append(env_pi)
    # Second order policies
    env_pi = []
    for i_env in range(envs_n):
        l_wea = []
        for wea_i in range(wtyp_n):
            l_days = []
            for day_i in range(days_n):
                globals()["time-point"+str(day_i)] = pd.DataFrame(target_Y[i_env, wea_i, day_i])
                l_days.append(globals()["time-point"+str(day_i)])
            globals()["weather"+str(wea_i)] = pd.concat(l_days).reset_index(drop = True)
            l_wea.append(globals()["weather"+str(wea_i)])
        df_pi = pd.concat(l_wea, axis = 1).reset_index(drop = True)
        df_pi.index = pd.MultiIndex.from_product(iterables, names=["days", "states_self"])
        df_pi.columns = pd.MultiIndex.from_product(columners, names=["weather_types", "states_other"])
        env_pi.append(df_pi)
    policies_Y.append(env_pi)

# =============================================================================
# Plot policies
# =============================================================================
from copy import deepcopy
# Lower order policies
all_policies = deepcopy(policies_X)
for i_att in range(len(ws_ls)):
    policitas = [all_policies[i_att][x] for x in range(len(all_policies[i_att]))]
    fig, axn = plt.subplots(len(policitas), figsize=(
        15, 50), sharex=True, sharey=True)
    for i_tom in range(l_tom+1):
        fig.suptitle('Optimal policies\n'+str(l_tom+1+i_tom)+'. order\n' + ['egoistic', 'prosocial'][i_att], size = 80)
    for i, ax in enumerate(axn.flat):
        plotted = sns.heatmap(policitas[i], linewidths=0.5, annot=True, annot_kws={"fontsize":40},
                              ax=ax, cbar=False, vmin=-1, vmax=1)
        ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                        labelrotation=75)
        ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                        labelrotation=0)
        ax.title.set_text(['1.', '2.', '3.'][i] + ' environment')
        ax.title.set_size(65)
        ax.set_ylabel('time-points (t)\n+ player energy (e)', fontsize=50)
        ax.set_xlabel(
            'weather types (1: bad, 2: good)\n+ agent energy (e)', fontsize=50)
        b, t = plt.ylim()
        ax.hlines(y=states_n, xmin=b, xmax=t, colors='black', lw=2)
        ax.hlines(y=states_n*2, xmin=b, xmax=t, colors='black', lw=3)
        ax.axhline(y=0, color='k', linewidth=10)
        ax.axvline(x=0, color='k', linewidth=10)
        for i in range(wtyp_n):
            ax.axvline(x=states_n+states_n*i, color='k', linewidth=10)
            ax.axvline(x=i*states_n+1, color='r', linewidth=10)
        
        for i in range(days_n):
            ax.axhline(y=i*states_n, color='k', linewidth=10)
            ax.axhline(y=i*states_n+1, color='r', linewidth=10)
# Higher order policies
all_policies = deepcopy(policies_Y)
for i_att in range(len(ws_ls)):
    policitas = [all_policies[i_att][x] for x in range(len(all_policies[i_att]))]
    fig, axn = plt.subplots(len(policitas), figsize=(
        15, 50), sharex=True, sharey=True)
    for i_tom in range(l_tom+2):
        fig.suptitle('Optimal policies\n'+str(l_tom+1+i_tom)+'. order\n' + ['egoistic', 'prosocial'][i_att], size = 80)
    for i, ax in enumerate(axn.flat):
        plotted = sns.heatmap(policitas[i], linewidths=0.5, annot=True, annot_kws={"fontsize":40},
                              ax=ax, cbar=False, vmin=-1, vmax=1)
        ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                        labelrotation=75)
        ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
                        labelrotation=0)
        ax.title.set_text(['1.', '2.', '3.'][i] + ' environment')
        ax.title.set_size(65)
        ax.set_ylabel('time-points (t)\n+ player energy (e)', fontsize=50)
        ax.set_xlabel(
            'weather types (1: bad, 2: good)\n+ agent energy (e)', fontsize=50)
        b, t = plt.ylim()
        ax.hlines(y=states_n, xmin=b, xmax=t, colors='black', lw=2)
        ax.hlines(y=states_n*2, xmin=b, xmax=t, colors='black', lw=3)
        ax.axhline(y=0, color='k', linewidth=10)
        ax.axvline(x=0, color='k', linewidth=10)
        for i in range(wtyp_n):
            ax.axvline(x=states_n+states_n*i, color='k', linewidth=10)
            ax.axvline(x=i*states_n+1, color='r', linewidth=10)
        
        for i in range(days_n):
            ax.axhline(y=i*states_n, color='k', linewidth=10)
            ax.axhline(y=i*states_n+1, color='r', linewidth=10)
        
    
# # =============================================================================
# # Get divergence between optimal policies with different ws
# # =============================================================================
# diff_policies = []
# for i_env in range(len(all_policies[0])):
#     strat_diff = abs(all_policies[0][i_env]-all_policies[1][i_env])
#     diff_policies.append(strat_diff)
        
# ## Plot policy divergences
# fig, axn = plt.subplots(len(diff_policies), figsize=(15, 50), sharex=True, sharey=True)
# fig.suptitle('Absolute difference between\negoist and prosocial agent', size = 80)
# policies = [diff_policies[x] for x in range(len(diff_policies))]
# for i, ax in enumerate(axn.flat):
#     plotted = sns.heatmap(diff_policies[i], linewidths=0.5, annot=True, annot_kws={"fontsize":40},
#                           ax=ax, cbar=False, vmin=-1, vmax=1)
#     ax.tick_params(axis='x', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
#                     labelrotation=75)
#     ax.tick_params(axis='y', which='major', direction='out', length=10, width=2, color='black', pad=15, labelsize=40, labelcolor='black',
#                     labelrotation=0)
#     ax.title.set_text(['1.', '2.'][i] + ' environment')
#     ax.title.set_size(65)
#     ax.set_ylabel('time-points (t)\n+ player energy (e)', fontsize=50)
#     ax.set_xlabel(
#         'weather types (1: bad, 2: good)\n+ agent energy (e)', fontsize=50)
#     b, t = plt.ylim()
#     ax.hlines(y=states_n, xmin=b, xmax=t, colors='black', lw=2)
#     ax.hlines(y=states_n*2, xmin=b, xmax=t, colors='black', lw=3)
#     ax.axhline(y=0, color='k', linewidth=10)
#     ax.axhline(y=states_n*days_n, color='k', linewidth=10)
#     ax.axvline(x=0, color='k', linewidth=10)
#     for i in range(wtyp_n):
#         ax.axvline(x=states_n+states_n*i, color='k', linewidth=10)
#         ax.axvline(x=i*states_n+1, color='r', linewidth=10)
    
#     for i in range(days_n):
#         ax.axhline(y=i*states_n, color='k', linewidth=10)
#         ax.axhline(y=i*states_n+1, color='r', linewidth=10)