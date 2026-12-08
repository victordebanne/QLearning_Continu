import random as r

#fonctions pour déplacement dans un espace à n-dimensions. 
#autant de dimensions d'espace que de dimensions de déplacement 
#un nouvel état se calcul comme l'addition d'un ancien état et d'une action 

def dist(u, v):
    total = 0
    for i in range(len(u)):
        total += (u[i] - v[i]) ** 2
    return total ** 0.5
           
def add_state_action(state, action, states_range, actions_range):
    out = [0 for i in range(len(state))]
    for i in range(len(state)):
        out[i] = min(states_range[i][1], max(states_range[i][0], state[i] + action[i]))
    return out
        
def cross(model, goal, departure, states_range, actions_range, success_radius):
    #parcours sans exploration, à l'aide de la fonction Q
    state = departure
    steps = [state]
    pas = 0
    while True:
        if dist(state, goal) < success_radius or pas > 50:
            if pas > 50 : print("echec")
            break
        else : 
            action = model.max_A(state)
            state = add_state_action(state, action, states_range, actions_range)
            steps.append(state)
            pas += 1
    return steps
            
def pick_action(model, state, actions_range,epsilon = 0.1): 
    #epsilon est le taux d'exploration compris entre 0 et 1. 
    #epsilon = 0: aucune exploration
    #epsilon = 1 : action completement aléatoire
    if r.random() > (1 - epsilon) :  
        #action choisie au hasard
        action = [r.uniform(actions_range[i][0], actions_range[i][1]) for i in range(len(actions_range))]
    else : 
        #meilleure action selon Q
        action = model.max_A(state)
    return action

def learning(model, goal, nb, max_iteration, states_range, actions_range, success_radius, alpha, gamma, epsilon = 0.1, log = True):
    for i in range(nb):
        if log : print("epoch : ", i, "...")
        state = [r.uniform(states_range[k][0], states_range[k][1]) for k in range(len(states_range))]
        for j in range(max_iteration):
            action = pick_action(model, state, actions_range, epsilon)
            new_state = add_state_action(state, action, states_range, actions_range)
            X_old = state + action
            old_Q = model.Q(X_old)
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
        
if __name__ == "__main__":
    from QL_continu_ND import Gaussiennes
        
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
    
    G = Gaussiennes(nb_dim_states, nb_dim_actions, states_range, actions_range, nb_g, sigma_s, sigma_a)     
    
    learning(G, [1, 1], 200, 50, states_range, actions_range, 1, alpha, gamma)
    
    
    
    import matplotlib.pyplot as plt
    for j in range(100):
        state = [r.uniform(states_range[k][0], states_range[k][1]) for k in range(len(states_range))]
        steps = cross(G, [1, 1], state, states_range, actions_range, 1)
        for i in range(len(steps) - 1):
            X = [steps[i][0] for i in range(len(steps))]
            Y = [steps[i][1] for i in range(len(steps))]
            plt.plot(X, Y)
        
    plt.show()
    


                