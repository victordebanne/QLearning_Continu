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
        #vraisemblance de la gaussienne non normalisée
        total = 0
        for j in range(self.dim):
            total -= ((x[j] - self.G_mu[i][j])**2 ) / (2 * self.G_sigma[i][j] ** 2)
            
        total = m.exp(total)
        return total
    
    def WMAJ(self, x, delta):
        #mise a jour des poids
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
        #pour un état donné, donne la meilleure action 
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
        #moyenne incrémentale, expliquée dans le README
        return alpha * (reward + gamma * max_Q - old_Q)
    

        
    

        


