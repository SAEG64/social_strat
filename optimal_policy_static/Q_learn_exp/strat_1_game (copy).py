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

class set_game():
    
    # Instantiate environment
    def __init__(self):
        # Get forest (weather pair)
        self.env_i = random.choice(range(2))
        # Set players' initial states
        self.sta_i = int(np.random.randint(0, states_n))
        self.sta_j = int(np.random.randint(0, states_n))
        # print()
        # print("================")
        # print("================")
        # print("NEW GAME STARTED")
        # print("================")
        # print("current  forest:", weather_pairs[self.env_i])
        # print("==============")
        # print("forest number:", self.env_i)
        
    # Get current weather
    def get_weather(self):
        self.typ_i = random.choice(range(2))
        self.weather = weather_pairs[self.env_i][self.typ_i]
        # print()
        # print("==================")
        # print("current weather:", self.weather)
    
    # Step function
    def step(self, action_i, action_j):
        ## Get transition probabilities 
        # Save players' actions
        self.action_i = action_i
        self.action_j = action_j
        # Code p_succRaw
        if self.action_i == "fora" and self.action_j == "fora":
            p_succRAW =  self.weather["pS"], self.weather["pS"]
        elif self.action_i == "fora" and self.action_j == "atck":
            p_succRAW = self.weather["pS"], self.weather["pT"]
        elif self.action_i == "atck" and self.action_j == "fora":
            p_succRAW = self.weather["pT"], self.weather["pS"]
        else:
            p_succRAW = self.weather["pP"], self.weather["pP"]
        self.p_success = p_succRAW
        # Override p_success if players "starve"
        if self.sta_i == 0:
            self.p_success = 0, p_succRAW[1]
            if self.action_j == "atck":
                self.p_success = 0, 0
        if self.sta_j == 0:
            self.p_success = p_succRAW[0], 0
            if self.action_i == "atck":
                self.p_success = 0, 0
        if self.sta_i == 0 and self.sta_j == 0:
            self.p_success = 0, 0
        ## Get probabilistic outcomes
        #  success:      True/False
        #  outcome:      RTPS/RSTP
        #  earning:      gains/losses
        #  outcm_enc:    RTPS indexes
        #  next states
        self.success = [np.random.uniform(0, 1) <= self.p_success[0], 
                        np.random.uniform(0, 1) <= self.p_success[1]]
        # Payoff  R
        if self.action_i == self.action_j == "fora":
            self.outcome = [outcomez[0], outcomez[0]]
            if self.success[0] == True or self.success[1] == True:
                self.earning = list(payoffs[-1])
            else:
                self.earning = list(payoffs[0])
            # Alert for joint action outcome
            if self.sta_i != 0 and self.sta_j != 0:
                self.p_success = [1-(1-self.p_success[0])**2, 1-(1-self.p_success[1])**2]
                # print()
                # print("=====================")
                # print("SIMULTANEOUS FORAGING")
        # Payoff S, T
        elif self.action_i == "fora" and self.action_j == "atck":
            self.outcome = [outcomez[1], outcomez[2]]
            if self.success[0] == True and self.success[1] == True:
                self.earning = list(payoffs[1])
            elif self.success[0] == True and self.success[1] == False:
                self.earning = list(payoffs[2][::-1])
            elif self.success[0] == False and self.success[1] == True:
                self.earning = list(payoffs[3])
            elif self.success[0] == False and self.success[1] == False:
                self.earning = list(payoffs[0])
        # Payoff T, S
        elif self.action_i == "atck" and self.action_j == "fora":
            self.outcome = [outcomez[2], outcomez[1]]
            if self.success[0] == True and self.success[1] == True:
                self.earning = list(payoffs[1][::-1])
            elif self.success[0] == True and self.success[1] == False:
                self.earning = list(payoffs[3][::-1])
            elif self.success[0] == False and self.success[1] == True:
                self.earning = list(payoffs[2])
            elif self.success[0] == False and self.success[1] == False:
                self.earning = list(payoffs[0])
        # Payoff P
        else:
            self.outcome = [outcomez[3], outcomez[3]]
            self.earning = list(payoffs[0])
        # Correct earning for one player == dead
        if self.sta_i == 0:
            self.earning = [0, self.earning[1]]
        if self.sta_j == 0:
            self.earning = [self.earning[0], 0]
        self.outcm_enc = [
            outcomez.index(self.outcome[0]), 
            outcomez.index(self.outcome[1])]
        # Get next state of players
        self.next_sta_i = np.clip(self.sta_i+self.earning[0], 0, states_n-1)
        self.next_sta_j = np.clip(self.sta_j+self.earning[1], 0, states_n-1)
        # print()
        # print("=================")
        # print("Q-learner action:", self.action_i)
        # print("Q-learner p_success:", self.p_success[0])
        # print("Q-learner success:", self.success[0])
        # print("=================")
        # print("opponent  action:", self.action_j)
        # print("opponent  p_success:", self.p_success[1])
        # print("opponent  success:", self.success[1])
        # print("=====================")
        # print("gains/losses:", self.earning)
        # print("Q-learner state:", self.sta_i)
        # print("opponent  state:", self.sta_j)
        # print("Q-learner next state:", self.next_sta_i)
        # print("opponent  next state:", self.next_sta_j)
    
    # Update states
    def update_states(self):
        self.sta_i = self.next_sta_i
        self.sta_j = self.next_sta_j