#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 13 09:44:04 2026

@author: victordebanne
"""

import math as m

PI = m.pi

def gaussienne(x, mu, sigma):
    return m.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

class Gaussiennes():
    def __init__(self, mu, sigma): #mu : liste, sigma = liste
        self.mu = mu
        self.sigma = sigma
        
import random as r

g_states_actions = [[Gaussiennes([r.uniform(0, 10), r.uniform(-10, 10)], [1, 1]) for j in range(10)] for i in range(10)]

W = [[r.uniform(-0.5, 0.5) for j in range(10)] for i in range(10)]

def Q(x, y):
    total = 0
    for i in range(len(W)):
        for j in range(len(W[0])):
            s_mu = g_states_actions[i][j].mu[0]
            s_sigma = g_states_actions[i][j].sigma[0]
            a_mu = g_states_actions[i][j].mu[1]
            a_sigma = g_states_actions[i][j].sigma[1]
            total += W[i][j] * gaussienne(x, s_mu, s_sigma) * gaussienne(y, a_mu, a_sigma)
    return total

def max_Q(x):
    #pour un état donné, je recherche l'esperance de la meilleure ation
    best_Q = -1000
    for i in range(30):
        y = r.uniform(-x, 10 - x)
        new_Q = Q(x, y)
        if new_Q > best_Q:
            best_Q = new_Q
    
    return best_Q

def max_A(x):
    #pour un état donné, je recherche la meilleur action
    best_Q = -1000
    best_y = 0
    for i in range(30):
        y = r.uniform(-x, 10 - x)
        new_Q = Q(x, y)
        if new_Q > best_Q:
            best_Q = new_Q
            best_y = y
    
    return best_y

def récompense(action, old_position, new_position, arrivée):
    re = abs(arrivée - old_position) - abs(arrivée - new_position) - 0.1
    
    #si on arrive a l'objectif :
    if abs(arrivée - new_position) < 0.1 : 
        re += 10
    return re

def learning(action, old_position, new_position, arrivée, alpha = 0.001, gamma = 0.9):
    
    re = récompense(action, old_position, new_position, arrivée)
    old_Q = Q(old_position, action)
    delta = alpha * (re - old_Q + gamma * max_Q(new_position))
    
    #mise à jour des poids
    for i in range(len(W)):
        for j in range(len(W[0])):
            s_mu = g_states_actions[i][j].mu[0]
            s_sigma = g_states_actions[i][j].sigma[0]
            a_mu = g_states_actions[i][j].mu[1]
            a_sigma = g_states_actions[i][j].sigma[1]
            #calcul de la vraissemblance pour chaque gaussienne 
            likelihood = gaussienne(old_position, s_mu, s_sigma) * gaussienne(action, a_mu, a_sigma)
            W[i][j] += likelihood * delta

import matplotlib.pyplot as plt

def visualizeQ():
    M = [[0 for i in range(10)] for i in range(10)]
    for i in range(0, 10):
        for j in range(0, 10):
            M[j][i] = Q(i, 5 - j) 
    
    plt.imshow(M)
    plt.show()

#---BOUCLE D'APPRENTISSAGE---

arrivée = 5

for i in range(1000):
    old_position = r.uniform(1, 8)
    
    for j in range(2):
        action = r.uniform(- old_position , 10 - old_position)
        
        new_position = old_position + action
        
        alpha = 0.01
        
        learning(action, old_position, new_position, arrivée, alpha)
        
        old_position = new_position
        
    if i % 100 == 0 : 
        visualizeQ()
        
for i in range(10):
    print(max_A(i))