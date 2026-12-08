#---Q learning continu---

#les actions sont continues, les états sont continus 
#au lieu de créer une table,  créer une fonction comme somme de gaussiennes
#permettant de représenter l'esperance de gain d'une action a pour un état s
#cette fonction est une somme de gaussiennes. 
#les gaussiennes étant strictement > 0 et ayant pour integral 1 et une esperance 
#pouvant être négative, il est nécessaire d'unclure un facteur W. on fixera 
#dès le départ le nombe de gaussienne mais aussi les moyennes de ces gaussiennes
#cela pouvant changer en fonction de l'algorithme, evidemment

#------Fonction utilisée : gaussienne ------

import math as m

PI = m.pi

def gaussienne(x, mu, sigma):
    return m.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

#le problème simple que l'on peut essayer de reseoudre serait d'apprendre à aller 
#d'un point à l'autre en une dimsension. l'agent commence en xA et doit arriver en xB
#la taille de ses pas est limitée et il doit y aller en le moins de pas possibles. 
#donc il est dans un environnement a états continus (position en x) en une dimension
#et il est doté d'actions continues en une dimension (taille du pas entre k et -k) 
#on peut initialiser 10 gaussiennes sur l'axe des états et 10 gaussiennes sur l'axe des actions 

#------création de la surface d'apprentissage par sommes de gaussiennes 2D ------

class Gaussiennes():
    def __init__(self, mu, sigma):
        self.mu = mu
        self.sigma = sigma
        
#on va essayer de faire des états entre 0 et 10 le départ est à 5 et l'arrivée est à 10

#on créé les parametres de gaussiennes par état
g_states = [Gaussiennes(i, 1) for i in range(10)]


#on créé les paramtres de gaussiennes par action
g_actions = [Gaussiennes(i, 1) for i in range(10)]

#------création de la matrice de poids pour chaque gaussienne------

#il faut rajouter un poid pour chaque bosse
import random as r
W = [[r.uniform(-0.5, 0.5) for j in range(10)] for i in range(10)]

#------Qfunction------
                
#on créé la fonction Q selon x et y : pour l'état et l'action

def Q(x, y, W, g_states, g_actions):
    total = 0
    for i in range(len(W)):
        for j in range(len(W[0])):
            s_mu = g_states[i].mu
            s_sigma = g_states[i].sigma
            a_mu = g_actions[j].mu
            a_sigma = g_actions[j].sigma
            total += W[i][j] * gaussienne(x, s_mu, s_sigma) * gaussienne(y, a_mu, a_sigma)
    return total


#le Qlearning ajuste une moyenne de façon incrémentale avec un facteur d'oubli alpha. 
#c'est a dire que l'on ne connait pas le cardinal de l'ensemble X ayant donné la moyenne empirique Xbarre
#pour pallier à ce problème on va donner un grand poid à l'esperance connue et un petit poid à la nouvelle valeur 
#ce petit poid est alpha. donc E_new = (1 - alpha) * E_old + alpha * x_new
#on traduit ça pour notre fonction Q. 
#Q(s, a) = (1 - alpha) * Qold + alpha * (récompense de Q(s,a))

#je souhaite mettre a jour les poids des gaussiennes. d'abord je fais une action y c'est a dire un déplacement selon x
#et j'estime la qualité de cette action (rapprochement ou eloignement de l'arrivée)
#on peut determiner r comme distance(etat1, arrivée) - distance(etat2, arrivée)
#si la distance empire, r < 0 si la distance s'améliore r > 0

def récompense(action, old_position, new_position, arrivée):
    re = abs(arrivée - old_position) - abs(arrivée - new_position) - 0.1
    
    #si on arrive a l'objectif :
    if abs(arrivée - new_position) < 0.1 : 
        re += 10
    return re
    

import matplotlib.pyplot as plt

arrivée = 5
for l in range(10000):
    old_position = r.uniform(0, 10)
    
    for k in range(10):
    
        action = r.gauss(0, 0.5)
        
        new_position = old_position + action
        
        re = récompense(action, old_position, new_position, arrivée)
            
        
        
        new_Q = Q(new_position, action, W, g_states, g_actions) 
        
        #ce nouveau Q doit être égal à Q + alpha * (r - Q) 
        #pour modifier Q, on doit modifier les poids correspondants 
        #c'est a dire trouver les poids qui permettent de modifier la valeur des W 
        
        #alpha est la vitesse d'apprentissage/facteur d'oubli
        alpha = 0.001
        
        delta = alpha * (re - new_Q)
        
        for i in range(len(W)):
            for j in range(len(W[0])):
                s_mu = g_states[i].mu
                s_sigma = g_states[i].sigma
                a_mu = g_actions[j].mu
                a_sigma = g_actions[j].sigma
                #calcul de la vraissemblance pour chaque gaussienne 
                likelihood = gaussienne(new_position, s_mu, s_sigma) * gaussienne(action, a_mu, a_sigma)
                W[i][j] += likelihood * delta
            
        old_position = new_position
    
    

    if l % 1000 == 0 : 
        M = [[0 for i in range(10)] for i in range(10)]
        for i in range(0, 10):
            for j in range(0, 10):
                M[j][i] = Q(i, j, W, g_states, g_actions) 
        
        plt.imshow(M)
        plt.show()


print(Q(3, 0.5, W, g_states, g_actions) )
print(Q(3, 0.1, W, g_states, g_actions) )
print(Q(3, 0.2, W, g_states, g_actions) )
print(Q(3, 0.3, W, g_states, g_actions) )

print(Q(5, 0.4, W, g_states, g_actions) )


print(Q(8, -0.5, W, g_states, g_actions) )
print(Q(8, -0.1, W, g_states, g_actions) )
print(Q(8, -0.2, W, g_states, g_actions) )
print(Q(8, -0.3, W, g_states, g_actions) )

print(Q(8, -0.4, W, g_states, g_actions) )  
    



