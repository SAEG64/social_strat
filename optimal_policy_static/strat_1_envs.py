#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug 18 13:46:17 2023

@author: sergej
"""

# Requirement
import numpy as np
import os
path = os.path.dirname(__file__)+"/"
os.chdir(path)

# Set game parameters
gain = 1
cost = -1
payoffs = [(-1,-1), (0,1), (-1,1), (-2,1), (1,1)]
pSuccess_range = np.arange(0.1, 0.5, 0.1)
# Define state matrix size and action matrix size
days_n = 5      # Nr. of time-points
states_n = 3    # 0 life points, 1 life point, 2 life points, 3 life points
outcome_n = 4   # 0: atck forest, 1: fora forest
choices_n = 2   # Nr. of choices
players_n = 2   # Nr. of players
# Encode game-theory payooffs
R, S, T, P = 0, 1, 2, 3
outcomez = ("Reward", "Succer's payoff", "Temptation", "Punishment")
# Encode opponent action
oC, oD = 0, 1
# Define softmax function for p_defect
beta = 100000000
def soft_max(q_diff, beta):
    return 1 / (1 + np.exp(-q_diff*beta))

# =============================================================================
#  Get environments fulfilling prisoner's dilemma for each state
# =============================================================================
def pd_items():
    weather_types = []
    for i in range(0, len(pSuccess_range)):
        pS = pSuccess_range[i]
        pT = 1
        pP = 0
        pR = pS*2
        R = pR*gain+(1-pR)*cost
        S = pS*gain+(1-pS)*cost+cost
        T = pT*gain+(1-pT)*cost
        P = pP*gain+(1-pP)*cost
        if T > R > P > S and 2*R > T+S or R >= T > P >= S:
            weather_types.append({
                "env": i,
                "pR":pR, "pS":pS, "pT":pT, "pP":pP,
                "pB": pS, "pW": 0, "dead": 0,
                "R":R, "S":S, "T":T, "P":P})
    return weather_types
weather_types = pd_items()  # Environments
# Permute environments
weather_pairs = []
for i in range(0, len(weather_types)):
    for j in range(i+1, len(weather_types)):
        # print(i, j)
        weather_pairs.append([weather_types[i], weather_types[j]])
        
# Filter weather pairs to contrast extreme weather types (best and worst)
weather_pairs = [#[weather_pairs[0][0], 
                 # weather_pairs[0][1]], 
                 [weather_pairs[1][0], 
                  weather_pairs[1][1]], 
                 #[weather_pairs[2][0], 
                 # weather_pairs[2][1]]
                ]
# weather_pairs[0][0]["env"] = 1  # override env Nr
# weather_pairs[0][1]["env"] = 2  # override env Nr
# weather_pairs[1][0]["env"] = 3  # override env Nr
# weather_pairs[1][1]["env"] = 4  # override env Nr
# weather_pairs[2][0]["env"] = 5  # override env Nr
# weather_pairs[2][1]["env"] = 6  # override env Nr
# weather_pairs = [[weather_pairs[0][1]]]
envs_n = len(weather_pairs) # Nr. of weather permutations
wtyp_n = len(weather_pairs[0])      # Nr. of weather types in the game


# Export foraging environments
import json
with open('resources/strat_envs.json', 'w') as fout:
    json.dump(weather_pairs, fout)