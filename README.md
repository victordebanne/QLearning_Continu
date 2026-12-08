# Q-Learning Continu

## Aperçu

Cette recherche vise à généraliser à des états et actions continus l'algorithme classique du Q-Learning. J'ai pu produire plusieurs codes, en dimension 2 : une dimension d'état et une dimension d'action, puis en dimension $n$ avec autant d'états et d'actions continus possibles. 

![chemins](docs/chemins_avent_apres.png)

*Figure 1 - 10 chemins avant entrainement (success ratio = 0.02)* $\quad$ *Figure 2 - 50 chemins après entrainement (success ratio = 1)* 

![fonction](docs/Q_function.png)

*Figure 3 - Exemple d'une Q-fonction, à une dimension d'états, une dimension d'actions et composée de 4 gaussiennes*


## Installation


```bash
git clone https://github.com/victordebanne/QLearning_Continu.git
cd QLearning_Continu
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Utilisation
### Exemples 

```Python
from QLC import Gaussiennes, learning, cross
import random as r
    
#_____PARAMÈTRES_____
    
nb_dim_states = 2
nb_dim_actions = 2
states_range = [(-1, 10), (-1, 10)]
actions_range = [(-1, 1), (-1, 1)]
nb_g = 500
sigma_s = [1, 1]
sigma_a = [0.5, 0.5]
alpha = 0.2
gamma = 0.9

#_____CRÉATION DU MODÈLE_____

G = Gaussiennes(nb_dim_states, nb_dim_actions, states_range, actions_range, nb_g, sigma_s, sigma_a)   

#_____ENTRAINEMENT DU MODÈLE_____  

learning(G, [1, 1], 200, 50, states_range, actions_range, 1, alpha, gamma)
```

### Comme bibliothèque 

#### Le Modèle
##### `Gaussiennes(nb_dim_states, nb_dim_actions, states_ranges, actions_ranges, nb_g, sig_s, sig_a)`

La fonction Q est une mixture de gaussiennes à $n$ dimensions (dimensions d'états + dimensions d'actions). Ces gaussiennes ont des sigmas fixés, que ce soit pour les actions et pour les états. Il est nécessaire de bien calculer le nombre de ces gaussiennes ainsi que l'étalement de ces gaussiennes en fonction du type de problème que doit résoudre le modèle. 

Il faut spécifier les dimensions des états et les dimensions des actions. Par exemple, pour un déplacement dans un canevas bidimensionnel, il y a deux dimensions d'états (position en x et position en y) ainsi que deux dimensions d'actions (déplacement relatif en x et déplacement relatif en y). 

##### Les méthodes 

`Q(X)` est la méthode principale de la bibliothèque, bien que l'utilisateur n'ait pas réellement besoin de l'appeler directement. `X`, l'argument de cette fonction, est une concaténation des états et des actions. Elle associe à un couple $\text{état-action}$ une valeur.

`max_Q(s)` renvoie, pour un état donné, $$\max_a Q(s)$$

`max_A(s)` renvoie, pour un état donné, $$\arg\max_a Q(s)$$

`delta(self, max_Q, old_Q, reward, alpha, gamma)`

$$
\delta = \alpha\left(r - Q(s, a) + \gamma \max_a\left(Q(s')\right)\right)
$$



#### L'Entrainement

`dist(u, v)` renvoie la distance entre deux points d'un espace à $n$ dimensions (même fonction que `math.dist()`).

`add_state_action(state, action, states_range, actions_range)` renvoie un état, par addition d'un ancien état et d'une action.

`cross(model, goal, departure, states_range, actions_range, success_radius)` choisit le meilleur état depuis une position jusqu'à l'arrivée. Renvoie une liste de positions. Le parcours s'arrête lorsque la distance entre la position et l'arrivée est inférieure au `success_radius`. 

`pick_action(model, state, actions_range, epsilon = 0.1)` choisit une action depuis une position. Selon un tirage aléatoire, la fonction renverra avec une probabilité de $(1 - \epsilon)$ la meilleure action selon la fonction $Q$ depuis l'état courant, et avec une probabilité $\epsilon$ une action aléatoire choisie uniformément selon les paramètres d'`actions_range`.

`learning(model, goal, nb, max_iteration, states_range, actions_range, success_radius, alpha, gamma, epsilon)`

est l'abstraction utilisant toutes ces fonctions. Pour un modèle donné et un but donné, la fonction parcourra `nb` tours d'apprentissage. Les différents paramètres sont détaillés dans le fonctionnement.

## Fonctionnement

### La fonction Q

Plutôt que de créer une table de l'espérance des actions selon les états, on approxime une fonction $Q(s,a)$ par : 

$$
Q(x) = 
\sum_{i=1}^{n} W_i 
\exp \left(
\sum_{j=1}^{\mathrm{DIM}} 
\frac{-(x_j - \mu_{ij})^2}{2\sigma_{ij}^2}
\right)
$$

avec 

$$
x = (s, a) 
$$

Cette fonction $Q$ est une somme de $n$ gaussiennes de dimension $k + l$
avec $k$ dimensions d'état $s$ et $l$ dimensions d'action $a$. 

On cherche les poids $W$ pour approximer le gain futur espéré pour une action $a$ et pour un état $s$.

### La formule du Q-Learning 

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\left(r - Q(s, a) + \gamma \max_a\left(Q(s')\right)\right)
$$

Cette formule est une moyenne incrémentale : 

On pose un $\alpha$ petit et on met à jour la moyenne selon le poids $\alpha$ de la nouvelle valeur. 

$$
\overline x \leftarrow (1 - \alpha) \overline x + \alpha x
$$

Ici, la nouvelle valeur est la récompense $r$ et l'espérance de gain de la meilleure action future $\max_a\left(Q(s')\right)$ pondérée par $\gamma$.


### Mise à jour de Q :

On pose : 

$$
\delta = \alpha\left(r - Q(s, a) + \gamma \max_a\left(Q(s')\right)\right)
$$

On calcule la vraisemblance pour chaque gaussienne de $(s, a)$ afin de mettre à jour les poids. 

$$
W_i \leftarrow W_i + \text{likelihood}_i(s, a) \delta
$$

avec :

$$
\text{likelihood}_i(x) = 
\exp \left( 
\sum_{j=1}^{\mathrm{DIM}} 
\frac{- (x_j - \mu_{ij})^2}{2\sigma_{ij}^2}
\right)
$$

Cette approche correspond mathématiquement au "Radial Basis Function approximation" de la fonction $Q$.

## Mesures 

![graph](docs/Mean_success.png)

## Défauts identifiés et améliorations futures

Le principal défaut de l'algorithme se situe dans l'optimisation des différents algorithmes de recherche de maximum. Pour l'instant, l'optimisation se fait par méthode de Monte-Carlo, très coûteuse. 

Aussi, le nombre de gaussiennes explose avec la dimension. On peut ajuster le tir en augmentant la largeur des gaussiennes, mais cela diminue l'expressivité du modèle. Pour un même coût calculatoire, la dimension diminue l'expressivité. 




