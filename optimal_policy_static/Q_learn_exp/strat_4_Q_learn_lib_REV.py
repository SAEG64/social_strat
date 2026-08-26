#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr 17 12:08:43 2023

@author: sergej
Todo:
    define reward function as part of the game, not the player
    define learning and Q-table update as part of the Q-learner class
    make script executable by calling Q-learner class and assign it to variable
"""

# =============================================================================
# Set prequisites
# =============================================================================
import numpy as np
import sys
import os
path = os.path.dirname(os.path.realpath(sys.argv[0]))
os.chdir(path)
# Get environment interface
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
# Q-learning hyperparameters
exploration_rate = 0.2
discount_fact = 0.95
# Define decaying learning rate
def create_alpha_schedule(num_episodes,  \
                       alpha_start=1.0, alpha_decay=.999, alpha_min=1e-3):
    exi = np.arange(num_episodes)+1
    epsi = np.full(num_episodes, alpha_start)
    epsi = np.maximum((alpha_decay**exi)*alpha_start, alpha_min)
    return epsi

# =============================================================================
# Q-learning action - epsilon greedy decision rule
# =============================================================================
class Ql_agent():
    
    name = "Q-learning agent"
    
    
    
    
    def _soft_max(self, x, beta):
        return 1 / (1 + np.exp(-x*beta))
    
    
    
    
    def __init__(self):
        # Initialize Q-table for 2 players
        self.Q_table_i = np.zeros((envs_n, wtyp_n, days_n+1, choices_n*choices_n, states_n*states_n, states_n*states_n))
        self.Q_table_i[:,:,:,:,:,:3] = -1
        self.Q_table_j = np.zeros((envs_n, wtyp_n, days_n+1, choices_n*choices_n, states_n*states_n, states_n*states_n))
        self.Q_table_j[:,:,:,:,:,0::3] = -1
    
    
    
    
    def get_curr(self, 
                 env_i, typ_i, day_i, 
                 sta_i, sta_j):
        # Get current state parameters
        self.env_i, self.typ_i, self.day_i = env_i, typ_i, day_i
        self.sta_i, self.sta_j = sta_i, sta_j
        self.sta_ij = 3*self.sta_i+self.sta_j
    
    
    
    
    def get_ToM(self, sta_x, sta_y, 
                Q_table_X, Q_table_Y):
        
        R, S, T, P = 0, 1, 2, 3
        sta_xy = 3*sta_x+sta_y
        
        # Get Q_value other
        Q_C = Q_table_Y[
            self.env_i, self.typ_i, self.day_i, R,
            sta_xy, sta_xy] + Q_table_Y[
                self.env_i, self.typ_i, self.day_i, S,
                sta_xy, sta_xy]
        Q_D = Q_table_Y[
            self.env_i, self.typ_i, self.day_i, T,
            sta_xy, sta_xy] + Q_table_Y[
                self.env_i, self.typ_i, self.day_i, P,
                sta_xy, sta_xy]
                
        # Anticipate opponent's p cooperate
        y = self._soft_max(self, Q_C-Q_D, beta=4)
        
        # Get Q_values self
        Q_C = (
            Q_table_X[
                self.env_i, self.typ_i, self.day_i, R,
                sta_xy, sta_xy]) * y + (
                    Q_table_X[
                        self.env_i, self.typ_i, self.day_i, S,
                        sta_xy, sta_xy] * (1-y))
        Q_D = (
            Q_table_X[
                self.env_i, self.typ_i, self.day_i, T,
                sta_xy, sta_xy] * y) + (
                    Q_table_X[
                        self.env_i, self.typ_i, self.day_i, P,
                        sta_xy, sta_xy] * (1-y))
        
        return y, Q_C, Q_D
    
    
    
    
    def get_action(self, y):

        C, D = 0, 1
        
        # Apply epsylon greedy
        act_i = [np.random.choice([C,D])]
        if np.random.uniform(0, 1) > exploration_rate:
            # Else get max choice
            y, Q_C, Q_D = self.get_ToM(self.sta_i, self.sta_j,
                                       self.Q_table_i, self.Q_table_j)
            act_i = [np.argmax([Q_C, Q_D])]
            
        return act_i
    
    
    
    
    def get_rew(self, next_sta_i, next_sta_j, 
                Q_table_X, Q_table_Y):
        
        # Get reward
        reward = 0
        if next_sta_i == 0:
            reward = -1
        
        # Get Q_next
        y_next, Q_C, Q_D = self.get_ToM(self, next_sta_i, next_sta_j, 
                                        Q_table_X, Q_table_Y)
        Q_next = np.max([Q_C, Q_D])
        
        return reward, Q_next
    
    
    
    
    def Q_learning(self, 
                   learning_rate, 
                   p_X, p_Y, 
                   act_i, act_j, 
                   next_sta_i, next_sta_j):
        
        # Get current Q value
        Q_curr = self.Q_table_i[
            self.env_i, self.typ_i, self.day_i, act_i*2+act_j,
            self.sta_ij, self.sta_ij]
        # Get future values
        reward, Q_next = self.get_rew(next_sta_i, next_sta_j,
                                      self.Q_table_i, self.Q_table_j)
        # Update Q value
        Q_new = (1-learning_rate) * Q_curr + learning_rate * (
            reward + discount_fact * Q_next * p_X - Q_curr)
        self.Q_table_i[
            self.env_i, self.typ_i, self.day_i, act_i*2+act_j,
            :, self.sta_ij] = Q_new
        
        # Update other player if he is alive
        if self.sta_j != 0:
            # Get current Q value
            Q_curr = self.Q_table_j[
                self.env_i, self.typ_i, self.day_i, act_j*2+act_i,
                self.sta_ij, self.sta_ij]
            # Get future values
            reward, Q_next = self.get_rew(next_sta_i, next_sta_j,
                                          self.Q_table_j, self.Q_table_i)
            # Update Q value
            Q_new = (1-learning_rate) * Q_curr + learning_rate * (
                reward + discount_fact * Q_next * p_Y - Q_curr)
            self.Q_table_j[
                self.env_i, self.typ_i, self.day_i, act_j*2+act_i,
                :, self.sta_ij] = Q_new
    
    
    
    
    def get_piMax(self):
        
        R, S, T, P = 0, 1, 2, 3
        
        # Get action-value differences
        self.pi_max = (
            (self.Q_table_i[:,:,:,R,:,:] + self.Q_table_i[:,:,:,S,:,:])) - (
                self.Q_table_i[:,:,:,T,:,:] + self.Q_table_i[:,:,:,P,:,:])
        # Convert to readout table
        self.pi_max = self.pi_max[:,:,:days_n].reshape(envs_n,wtyp_n,days_n,states_n,states_n,states_n,states_n)[:,:,:,:,:,0,0]
        # Apply softmax
        self.pi_max = np.vectorize(self._soft_max)(self.pi_max[:,:,0:days_n,:,:], beta=100).round(1)