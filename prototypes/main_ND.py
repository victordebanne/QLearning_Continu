from QL_continu_ND import Gaussiennes
import random as r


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

        
