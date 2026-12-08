from QLC import Gaussiennes, dist, add_state_action, cross, pick_action
import random as r
    
#_____PARAMETRES_____
    
nb_dim_states = 2
nb_dim_actions = 2
states_range = [(-1, 10), (-1, 10)]
actions_range = [(-1, 1), (-1, 1)]
nb_g = 500
sigma_s = [1, 1]
sigma_a = [0.5, 0.5]
alpha = 0.2
epsilon = 0.1
gamma = 0.9

model = Gaussiennes(nb_dim_states, nb_dim_actions, states_range, actions_range, nb_g, sigma_s, sigma_a)   

#_____BOUCLES D'ENTRAINEMENT_____(fonction learning explicite)

nb = 10
max_iteration = 50

success_radius = 1
goal = [1, 1]

for i in range(nb):
    print("epoch : ", i, "...")
    state = [r.uniform(states_range[k][0], states_range[k][1]) for k in range(len(states_range))]
    for j in range(max_iteration):
        
        
        #epsilon est le taux d'exploration compris entre 0 et 1. 
        #epsilon = 0: aucune exploration
        #epsilon = 1 : action completement aléatoire
        #action prend la meilleure action selon la fonction Q pour un état donné
        action = pick_action(model, state, actions_range, epsilon)
        
        #Le nouvel état se trouve en additionnant l'action et l'ancien état
        #cette opération ets possible car nous nous situons dans une configuration
        #ou es actions et les états partagent les mêmes unité. 
        #les positions sont des emplacement absolus, et les actions des déplacement en distances
        new_state = add_state_action(state, action, states_range, actions_range)
        
        #X sont les paramêtres donnés à la fonction Q : état et action
        X_old = state + action
        
        #moyenne à incrémenter, cf README
        old_Q = model.Q(X_old)
        
        #donne la plus haute valeur d'action pour un état donné
        max_Q = model.max_Q(new_state)
        
        #calcul de la récompense
        fini = False
        if dist(new_state, goal) < success_radius : fini = True
        reward = - dist(new_state, goal) - 1 + (100 if fini else 0)
        #calcul du délta
        delta = model.delta(max_Q, old_Q, reward, alpha, gamma)
        model.WMAJ(X_old, delta)
        #mise a jour des poids
        state = new_state
        if fini : break
    
#_____VISUALISATION ET TESTS_____  

import matplotlib.pyplot as plt
for j in range(10):
    state = [r.uniform(states_range[k][0], states_range[k][1]) for k in range(len(states_range))]
    steps = cross(model, [1, 1], state, states_range, actions_range, 1)
    for i in range(len(steps) - 1):
        X = [steps[i][0] for i in range(len(steps))]
        Y = [steps[i][1] for i in range(len(steps))]
        plt.plot(X, Y)
    
plt.show()