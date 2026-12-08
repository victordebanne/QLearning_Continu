from QLC import Gaussiennes, learning, cross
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
gamma = 0.9

#_____CREATION DU MODEL_____

G = Gaussiennes(nb_dim_states, nb_dim_actions, states_range, actions_range, nb_g, sigma_s, sigma_a)   

#_____ENTRAINEMENT DU MODEL_____  

learning(G, [1, 1], 10, 50, states_range, actions_range, 1, alpha, gamma)

#_____VISUALISATION ET TESTS_____  

import matplotlib.pyplot as plt
for j in range(10):
    state = [r.uniform(states_range[k][0], states_range[k][1]) for k in range(len(states_range))]
    steps = cross(G, [1, 1], state, states_range, actions_range, 1)
    for i in range(len(steps) - 1):
        X = [steps[i][0] for i in range(len(steps))]
        Y = [steps[i][1] for i in range(len(steps))]
        plt.plot(X, Y)
    
plt.show()