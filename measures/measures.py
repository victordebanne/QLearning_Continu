from QLC import Gaussiennes, learning
from util import cross_test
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
epsilon = 0.1

#_____CREATION DU MODEL_____

G = Gaussiennes(nb_dim_states, nb_dim_actions, states_range, actions_range, nb_g, sigma_s, sigma_a)   

#_____ENTRAINEMENT DU MODEL_____  

nb_epoch = 0
success_radius = 1
nb_tests = 50
nb_per_epoch = 10

X = []
Y = []

for i in range(10):
    learning(G, [1, 1], nb_per_epoch, 50, states_range, actions_range, 1, alpha, gamma, epsilon, log = False)
    nb_epoch += nb_per_epoch
    print("nb epoch = ", nb_epoch)
    success = 0
    for j in range(nb_tests):
        state = [r.uniform(states_range[k][0], states_range[k][1]) for k in range(len(states_range))]
        success += cross_test(G, [1, 1], state, states_range, actions_range, success_radius)
    X.append(nb_epoch)
    Y.append(success/nb_tests)
    print("success ratio = ", success / nb_tests)
    
import matplotlib.pyplot as plt 
plt.plot(X, Y)
plt.xlabel("nb epoch")
plt.ylabel("success ratio")
plt.show()
    
    



    
