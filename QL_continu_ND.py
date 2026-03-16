#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 13 11:12:50 2026

@author: victordebanne
"""

import random as r
import math as m
    
class Gaussiennes():
    def __init__(self, nb_dim_states, nb_dim_actions, states_ranges, actions_ranges, nb_g, sig_s, sig_a):
        self.actions_ranges = actions_ranges
        self.nb_dim_states = nb_dim_states
        self.nb_dim_actions = nb_dim_actions
        self.dim = nb_dim_states + nb_dim_actions
        self.nb_g = nb_g  #nombre de gaussiennes par dimensions
        self.G_mu = [[r.uniform(states_ranges[i][0], states_ranges[i][1]) for i in range(nb_dim_states)] + [r.uniform(actions_ranges[j][0], actions_ranges[j][1]) for j in range(nb_dim_actions)] for k in range(nb_g)]
        self.G_sigma = [[sig_s[i] for i in range(nb_dim_states)] + [sig_a[j] for j in range(nb_dim_actions)] for k in range(nb_g)]
        self.W = [r.uniform(-0.1, 0.1) for i in range(nb_g)]
        
    def Q(self, x): #avec dim x = nb_dim_states + nb_dim_actions
        total = 0
        for i in range(self.nb_g):
            total_g_i = 0
            for j in range(self.dim):
                total_g_i -= ((x[j] - self.G_mu[i][j])**2 ) / (2 * self.G_sigma[i][j] ** 2)
                
            total += self.W[i] * m.exp(total_g_i)
        return total
            
    def likelihood(self, x, i):
        total = 0
        for j in range(self.dim):
            total -= ((x[j] - self.G_mu[i][j])**2 ) / (2 * self.G_sigma[i][j] ** 2)
            
        total = m.exp(total)
        return total
    
    def WMAJ(self, x, delta):
        for i in range(self.nb_g):
            self.W[i] += self.likelihood(x, i) * delta
            
    def max_Q(self, s):
        best_Q = - float("inf")
        for k in range(100):
            a = [r.uniform(self.actions_ranges[i][0], self.actions_ranges[i][1]) for i in range(self.nb_dim_actions)]
            X = s + a
            new_Q = self.Q(X)
            if new_Q > best_Q:
                best_Q = new_Q
        return best_Q
    
    def max_A(self, s):
        best_a = None
        best_Q = - float("inf")
        for k in range(100):
            a = [r.uniform(self.actions_ranges[i][0], self.actions_ranges[i][1]) for i in range(self.nb_dim_actions)]
            X = s + a
            new_Q = self.Q(X)
            if new_Q > best_Q:
                best_Q = new_Q
                best_a = a
        return best_a
            
    def delta(self, max_Q, old_Q, reward, alpha = 0.1, gamma = 0.9):
        return alpha * (reward + gamma * max_Q - old_Q)
        
    
def dist(u, v):
    return (((v[0] - u[0]) ** 2) + ((v[1] - u[1])**2)) ** 0.5
    
            
#_____PARAMETRES_____
    
nb_dim_states = 2
nb_dim_actions = 2
states_ranges = [(-1, 10), (-1, 10)]
actions_ranges = [(-1, 1), (-1, 1)]
nb_g = 200
sigma_s = [0.5, 0.5]
sigma_a = [0.3, 0.3]

G = Gaussiennes(nb_dim_states, nb_dim_actions, states_ranges, actions_ranges, nb_g, sigma_s, sigma_a)           
    
state = [1, 1]
action = [- 0.5, 0.7]
X = state + action


#_____BOUCLE D'APPRENTISSAGE_____
import matplotlib.pyplot as plt
goal = [1, 1]

for i in range(100):
    print("epoch", i)
    old_state = [5, 5]
    
    for j in range(100):
        action = []
        if r.random() > (0.9) :  
            action = [r.uniform(-0.5, 0.5), r.uniform(-0.5, 0.5)]
        else : 
            action = G.max_A(old_state)
        
        new_state = [max(0, min(10, old_state[0] + action[0])), max(0, min(10, old_state[1] + action[1]))]
        X_old = old_state + action
        
        old_Q = G.Q(X_old)
        max_Q = G.max_Q(new_state)
        
        reward = - dist(new_state, goal) - 1
        if dist(new_state, goal) < 1 : 
            reward += 100
            delta = G.delta(max_Q, old_Q, reward)
            
            G.WMAJ(X_old, delta)
            print("trouvé")
            break
            
            
        delta = G.delta(max_Q, old_Q, reward)
        
        G.WMAJ(X_old, delta)
        
        old_state = new_state
    
        
    if i % 1 == 0 : 
        

        state = [5, 5]
        for k in range(30) :  
            old_state = state.copy()
            action = G.max_A(state)
            state[0] += action[0]
            state[1] += action[1]
            state = [max(0, min(10, state[0])), max(0, min(10, state[1]))]
            plt.plot([old_state[0], state[0]], [old_state[1], state[1]])
            
            print(state)
        plt.xlim(0, 10)
        plt.ylim(0, 10)
        plt.show()

        
        


