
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
            
    def delta(self, max_Q, old_Q, reward, alpha = 0.01, gamma = 0.9):
        return alpha * (reward + gamma * max_Q - old_Q)
        
    
def dist(u, v):
    return (((v[0] - u[0]) ** 2) + ((v[1] - u[1])**2)) ** 0.5
    
            
#_____PARAMETRES_____
    
nb_dim_states = 1
nb_dim_actions = 1
states_ranges = [(0, 10)]
actions_ranges = [(-1, 1)]
nb_g = 300
sigma_s = [0.5]
sigma_a = [0.2]

G = Gaussiennes(nb_dim_states, nb_dim_actions, states_ranges, actions_ranges, nb_g, sigma_s, sigma_a)           
    
#_____BOUCLE D'APPRENTISSAGE_____
import matplotlib.pyplot as plt

goal = [5]

for i in range(1000):
    if i % 100 == 0 : 
        print("epoch", i)
        # créer la grille s x a
        s_vals = [i/10 for i in range(101)]       # 0, 0.1, ..., 10
        a_vals = [-1 + 2*i/100 for i in range(101)]  # -1, -0.98, ..., 1
        
        # matrice M[a_index][s_index]
        M = [[0 for _ in s_vals] for _ in a_vals]
        
        for i, s in enumerate(s_vals):
            for j, a in enumerate(a_vals):
                M[i][j] = G.Q([s, a])
        
        # afficher
        plt.imshow(M, extent=[0, 10, -1, 1], origin='lower', aspect='auto', cmap='viridis')
        plt.colorbar(label='Q(s,a)')
        plt.xlabel('state s')
        plt.ylabel('action a')
        plt.title('Q-function')
        plt.show()
                
        plt.imshow(M)
        plt.show()
        
    old_state = [r.uniform(1, 9)]
    for i in range(10):
        action = [r.uniform(-1, 1)]
        new_state = [old_state[0] + action[0]]
        reward = - abs(goal[0] - new_state[0]) - 0.1
        old_X = old_state + action
        old_Q = G.Q(old_X)
        max_Q = G.max_Q(new_state)
        delta = G.delta(max_Q, old_Q, reward)
        G.WMAJ(old_X, delta)
        old_state = new_state
        
#_____TESTS_____

for k in range(10):
    old_state = [k]
    for i in range(10):
        print(old_state)
        action = G.max_A(old_state)
        new_state = [old_state[0] + action[0]]
        old_state = new_state
        
    print("")

        


