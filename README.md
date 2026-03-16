# QLearning_Continu

On approxime la fonction $Q(s,a)$ par : 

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

cette fonction $Q$ est une somme de $n$ gaussiennes de dimention $k + l$
avec $k$ dimensions d'état $s$ et $l$ dimensions d'action $a$

On cherche les poids $W$ pour maximiser la meilleure action $a$ pour un état $s$

la formule du QLearning : 

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\left(r - Q(s, a) + \gamma \max_a\left(Q(s')\right)\right)
$$

on pose : 

$$
\delta = \alpha\left(r - Q(s, a) + \gamma \max_a\left(Q(s')\right)\right)
$$

on calcule la vraissemblance pour chaque gaussienne de $(s, a)$ afin de mettre à jour les poids. 

$$
W_i \leftarrow W_i + likelihood_i(s, a) \delta
$$

avec :

$$
likelihood_i(x) = 
\exp \left( 
\sum_{j=1}^{\mathrm{DIM}} 
\frac{- (x_j - \mu_{ij})^2}{2\sigma_{ij}^2}
\right)
$$


Cette approche correspond mathématiquement au "Radial Basis Function approximation" de la fonction $Q$


