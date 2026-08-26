#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 18 19:51:41 2024

@author: sergej
"""

import numpy as np
import random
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
outcome_n = strat_1_envs.outcome_n   # Nr. of possile outcomes
R, S, T, P = 0, 1, 2, 3          # encode game-theory outcomes
X_enc = [R, S, T, P]
Y_enc = [R, T, S, P]
payoffs = ['R','S','T','P']
gains = [1,0,1,-1]
costs = [-1,-2,1,-1]
gain = strat_1_envs.gain
cost = strat_1_envs.cost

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
                        ij_sta = 3*i_sta+j_sta
                        # print('===========')
                        # print('payoff X:', payoffs[x_enc])
                        # print('payoff Y:', payoffs[y_enc])
                        # print('===========')
                        # print('current states')
                        # print('X player:', i_sta)
                        # print('Y player:', j_sta)
                        # print('encoded mutual state:', ij_sta)
                        # print('===========')

                        # Encode transitions gain
                        x_sta = np.clip(i_sta+x_gain, 0, states_n-1)
                        y_sta = np.clip(j_sta+y_gain, 0, states_n-1)
                        xy_sta = 3*x_sta + y_sta
                        trans_mat[i_day, i_env, i_typ, i_out, ij_sta, xy_sta] = prob(i_env, i_typ, x_p)
                        # print('future states succ')
                        # print('X player:', x_sta)
                        # print('Y player:', y_sta)
                        # print('encoded mutual state:', xy_sta)
                        # print('transition probability:', prob(i_env, i_typ, x_p))
                        
                        # Encode transitions loss
                        x_sta = np.clip(i_sta+x_cost, 0, states_n-1)
                        y_sta = np.clip(j_sta+y_cost, 0, states_n-1)
                        xy_sta = 3*x_sta + y_sta
                        trans_mat[i_day, i_env, i_typ, i_out, ij_sta, xy_sta] = 1-prob(i_env, i_typ, x_p)
                        # print()
                        # print('future states loss')
                        # print('X player:', x_sta)
                        # print('Y player:', y_sta)
                        # print('encoded mutual state:', xy_sta)
                        # print('transition probability:', 1-prob(i_env, i_typ, x_p))
                        # print()
                        # print('transition vector:', trans_mat[i_day, i_env, i_typ, i_out, ij_sta, :])
                        # print()
                        
# =============================================================================
#               Transitions if one player "dead"
# =============================================================================
                # Encode current state Y "dead"
                j_sta = 0
                ij_sta = 3*i_sta+j_sta
                y_sta = j_sta
                # print('==================')
                # print(' player Y is "dead"')
                # print('==================')
                # print('current states')
                # print('X player:', i_sta)
                # print('Y player:', j_sta)
                # print('encoded mutual state:', ij_sta)
                # print('==================')
                
                # Encode transitions gain X
                x_sta = np.clip(i_sta+gain, 0, states_n-1)
                xy_sta = 3*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, R, ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, S, ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                # print('future states succ')
                # print('X player:', x_sta)
                # print('Y player:', y_sta)
                # print('encoded mutual state:', xy_sta)
                # print('transition probability:', prob(i_env, i_typ, x_p))
                
                # Encode transitions loss X
                x_sta = np.clip(i_sta+cost, 0, states_n-1)
                xy_sta = 3*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, R, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, S, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, T, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                trans_mat[i_day, i_env, i_typ, P, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                # print()
                # print('future states loss')
                # print('X player:', x_sta)
                # print('Y player:', y_sta)
                # print('encoded mutual state:', xy_sta)
                # print('transition probability:', 1-prob(i_env, i_typ, x_p))
                # print()
                # print('transition vectors fora:\n', trans_mat[i_day, i_env, i_typ, R, ij_sta, :])
                # print(trans_mat[i_day, i_env, i_typ, S, ij_sta, :])
                # print('transition vectors atck:\n', trans_mat[i_day, i_env, i_typ, T, ij_sta, :])
                # print(trans_mat[i_day, i_env, i_typ, P, ij_sta, :])
                # print()
                
                # Encode current state X "dead"
                ij_sta = 3*j_sta+i_sta
                x_sta = j_sta
                # print('==================')
                # print(' player X is "dead"')
                # print('==================')
                # print('current states')
                # print('X player:', j_sta)
                # print('Y player:', i_sta)
                # print('encoded mutual state:', ij_sta)
                # print('==================')
                
                # Encode transitions gain Y
                y_sta = np.clip(i_sta+gain, 0, states_n-1)
                xy_sta = 3*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, R, ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, S, ij_sta, xy_sta] = prob(i_env, i_typ, 'S')
                # print('future states succ')
                # print('X player:', x_sta)
                # print('Y player:', y_sta)
                # print('encoded mutual state:', xy_sta)
                # print('transition probability:', prob(i_env, i_typ, x_p))
                
                # Encode transitions loss Y
                y_sta = np.clip(i_sta+cost, 0, states_n-1)
                xy_sta = 3*x_sta + y_sta
                trans_mat[i_day, i_env, i_typ, R, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, S, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'S')
                trans_mat[i_day, i_env, i_typ, T, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                trans_mat[i_day, i_env, i_typ, P, ij_sta, xy_sta] = 1-prob(i_env, i_typ, 'P')
                # print()
                # print('future states loss')
                # print('X player:', x_sta)
                # print('Y player:', y_sta)
                # print('encoded mutual state:', xy_sta)
                # print('transition probability:', 1-prob(i_env, i_typ, x_p))
                # print()
                # print('transition vectors fora:\n', trans_mat[i_day, i_env, i_typ, R, ij_sta, :])
                # print(trans_mat[i_day, i_env, i_typ, S, ij_sta, :])
                # print('transition vectors atck:\n', trans_mat[i_day, i_env, i_typ, T, ij_sta, :])
                # print(trans_mat[i_day, i_env, i_typ, P, ij_sta, :])
                # print()
                
# =============================================================================
#           Transitions if both players dead
# =============================================================================
            trans_mat[i_day, i_env, i_typ, :, 0, 0] = 1
            # print('======================')
            # print('both players are "dead"')
            # print('======================')
            # print('transition vectors', trans_mat[i_day, i_env, i_typ, :, 0, :])
            # print()

class set_game():
    
    # Instantiate environment
    def __init__(self):
        # Get forest (weather pair)
        self.env_i = random.choice(range(2))
        # Set players' initial states
        self.sta_i = int(np.random.randint(0, states_n))
        self.sta_j = int(np.random.randint(0, states_n))
    
    def get_weather(self):
        self.typ_i = random.choice(range(2))
        self.weather = weather_pairs[self.env_i][self.typ_i]
        
    # Get current weather
    def step(self, i_day, act_i, act_j):
        self.trans_vec_i = trans_mat[i_day, self.env_i, self.typ_i, act_i*2+act_j, 3*self.sta_i+self.sta_j, :]
        self.trans_vec_j = trans_mat[i_day, self.env_i, self.typ_i, act_j*2+act_i, 3*self.sta_i+self.sta_j, :]
        self.trans_ii = np.nonzero(self.trans_vec)[0]
        self.p = 1-self.trans_vec[self.trans_ii[0]]
        if np.random.uniform(0, 1) <= self.trans_vec[self.trans_ii[0]]:
            self.sta_i = self.trans_ii[0]
            self.p = 1-self.trans_vec[self.trans_ii[0]]
        