# Introduction

## Neurone
**Partie 1 : les idées simples**

Un neurone artificiel fonctionne comme ta décision d'aller à la fac : il regarde plusieurs informations, donne à chacune une importance, additionne le tout, et sort un résultat.

- **Les informations reçues** : ce sont des nombres qui décrivent quelque chose. Pour un morceau de musique, par exemple sa vitesse (0,8) et son énergie (0,5).
- **L'importance de chaque information** : chaque information est multipliée par un nombre qui dit à quel point elle compte. Ici, la vitesse compte à 0,4 et l'énergie à 0,6.
- **Le coup de pouce de départ** : un petit nombre ajouté à la fin, qui existe avant même de regarder les informations. Il permet de décaler le résultat vers le haut ou vers le bas.
- **Le résultat** : on additionne tout.

Le calcul complet : 0,8 × 0,4 + 0,5 × 0,6 + 0,1 = 0,72

Plus tard, le réseau apprendra tout seul les bonnes valeurs d'importance et de coup de pouce.

**Partie 2 : les notations techniques**

| Idée simple | Nom officiel | Notation |
|---|---|---|
| Les informations reçues | entrées | **x** |
| L'importance de chaque information | poids | **w** |
| Le coup de pouce de départ | biais | **b** |
| Le résultat | somme pondérée | **z** |

Et toute la phrase « informations × importances, additionnées, plus le coup de pouce » s'écrit :

**z = w·x + b**

Voilà ce que tu dois retenir pour aujourd'hui : un neurone calcule une somme pondérée, et tout ce qu'il y a à apprendre se trouve dans ses poids et son biais.

La prochaine étape sera de coder ce calcul en NumPy (quelques lignes seulement). Veux-tu le faire maintenant, ou préfères-tu d'abord refaire le calcul à la main avec d'autres valeurs pour être sûr de bien l'avoir en tête ?

## Fonction d'activation

**Partie 1 : l'idée simple**

Jusqu'ici, ton neurone a calculé 0,72. Mais ce résultat peut être n'importe quel nombre : 0,72, 50, −300... Difficile de s'en servir pour dire « je suis plutôt sûr » ou « je ne suis pas sûr du tout ».

On ajoute donc une dernière étape : on **écrase** ce résultat pour le faire entrer dans une échelle claire, par exemple entre 0 et 1. Pense à une note brute sur un barème quelconque que tu convertis en pourcentage : le nombre de départ peut être énorme ou minuscule, le pourcentage reste lisible.

Cette étape suit trois règles simples :

- un résultat très grand donne une réponse proche de 1 (« oui, très fort »)
- un résultat très négatif donne une réponse proche de 0 (« non, très fort »)
- un résultat proche de 0 donne une réponse autour de 0,5 (« je ne sais pas trop »)

C'est le rôle de la **fonction d'activation** : elle prend le résultat du neurone et le transforme en une réponse bien rangée.

Pour ton projet, cette réponse entre 0 et 1 servira à dire à quel point le neurone pense qu'un morceau appartient à un genre.

**Partie 2 : les notations techniques**

La fonction d'activation que l'on utilise ici s'appelle la **sigmoïde**. On note sa réponse **a** (pour « activation ») :

**a = σ(z)** avec **σ(z) = 1 / (1 + e^(−z))**

Rien à retenir par cœur pour l'instant. Seulement ceci : `e` est un nombre fixe (environ 2,718), et la formule fait exactement ce que je viens de décrire.

Avec ton résultat : σ(0,72) ≈ **0,67**. Le neurone répond donc « plutôt oui », à environ 67 %.

Pour sentir l'effet d'écrasement :

| z | a |
|---|---|
| −5 | ≈ 0,007 (presque 0) |
| 0 | 0,5 |
| 0,72 | ≈ 0,67 |
| 5 | ≈ 0,993 (presque 1) |

**Pour coder**

Ajoute simplement une deuxième méthode dans ta classe, qui prend le résultat de `calcul()` :

```python
import math

def activation(self, z):
    return 1 / (1 + math.exp(-z))
```

Puis appelle-la sur ton `r` et vérifie que tu obtiens environ 0,67.

Est-ce que l'idée d'« écraser » le résultat est claire ? Dis-moi ensuite ce que tu obtiens avec ton code

## Erreur

**Partie 1 : l'idée simple**

Pour corriger un apprenti, il faut d'abord mesurer à quel point il s'est trompé. Un prof ne dit pas seulement « faux » : il dit si c'était presque bon ou complètement à côté, et ça change la correction.

Prenons ton projet, en simplifiant. Pour l'instant, ton neurone répond à une seule question : « ce morceau est-il de la musique classique ? »

- La data de la membre A dit que le morceau est bien classique. La bonne réponse est donc **1** (oui).
- Ton neurone répond **0,67** : « plutôt oui ».

Il ne s'est pas trompé de camp, mais il n'est pas sûr. L'erreur est l'**écart** entre sa réponse et la bonne réponse : 1 − 0,67 = 0,33.

Comparons trois cas, toujours pour un morceau classique (bonne réponse = 1) :

| Réponse du neurone | Écart | Lecture |
|---|---|---|
| 0,99 | très petit | presque parfait |
| 0,67 | moyen | à améliorer |
| 0,10 | très grand | complètement à côté |

Plus l'écart est grand, plus la correction devra être forte.

**Un détail à connaître : on met l'écart « au carré »**

Pour deux raisons simples :

1. Si le neurone répond 1,2 au lieu de 1, l'écart serait −0,2 (négatif) alors qu'une erreur reste une erreur. Le carré rend tout positif.
2. Le carré punit davantage les grosses erreurs : un écart de 0,9 devient 0,81, alors qu'un écart de 0,1 devient seulement 0,01.

Pour ton exemple : 0,33 au carré = **0,1089**. Plus ce nombre est petit, mieux le neurone se débrouille. Idéalement, on veut qu'il tende vers 0.

**Partie 2 : les notations**

- la bonne réponse, tirée de la data (l'étiquette), se note **y**
- la réponse du neurone se note **a** (on l'a déjà vue)
- l'erreur se note **E** :

**E = (a − y)²**

Avec ton exemple : E = (0,67 − 1)² = (−0,33)² = **0,1089**.

**Pour coder**

```python
def erreur(a, y):
    return (a - y) ** 2
```

Essaie avec `y = 1` et trois valeurs de `a` : 0,99, 0,67 et 0,10. Tu devrais obtenir environ 0,0001, 0,1089 et 0,81. Vérifie que plus la réponse s'éloigne de 1, plus l'erreur grandit.

Un dernier point, pour que tu ne sois pas surpris plus tard : ce qui nous intéressera ensuite, c'est de savoir **comment changer les poids pour faire baisser cette erreur**. C'est tout le but de l'entraînement, et c'est là que ton cours d'optimisation différentiable entre en jeu.

**Partie 1 : les idées simples**

**1. L'erreur.** Elle mesure à quel point le neurone se trompe : l'écart entre sa réponse et la bonne réponse, mis au carré pour que tout soit positif et que les grosses erreurs comptent davantage. Plus elle est petite, mieux le neurone répond.

**2. L'erreur dépend des poids.** Si je change un poids, la réponse du neurone change, donc l'erreur change. Dans notre tableau, quand w₁ augmentait de 0,4 à 0,6, l'erreur baissait de 0,107 à 0,086.

**3. La pente.** C'est un nombre qui résume l'effet d'un poids sur l'erreur : de combien l'erreur change, divisé par de combien j'ai changé le poids. Son **signe** donne le sens (négatif : augmenter le poids fait baisser l'erreur ; positif : l'erreur monte), et sa **taille** dit à quel point ce poids compte. Pour w₁, on a trouvé environ −0,115.

**4. La correction.** Je bouge le poids dans le sens qui fait baisser l'erreur, d'un petit pas. Je multiplie la pente par le pas, puis je **soustrait** ce résultat au poids. Le signe « moins » retourne le sens : pente négative, le poids augmente ; pente positive, le poids diminue.

**5. Le pas doit rester petit.** Un trop grand pas risque de dépasser le bas de la colline et de faire remonter l'erreur. C'est un réglage que tu choisis.

**Partie 2 : les notations**

| Idée simple | Notation |
|---|---|
| l'erreur | **E = (a − y)²** |
| la bonne réponse (étiquette) | **y** |
| la réponse du neurone | **a** |
| l'erreur selon un poids | **E(w₁)** |
| la pente d'un poids (dérivée partielle) | **∂E/∂w₁** |
| la pente approchée avec un petit changement h | **(E(w₁ + h) − E(w₁)) / h** |
| le pas (taux d'apprentissage) | **η** |
| la liste de toutes les pentes | **gradient** |
| la correction (descente de gradient) | **w₁ ← w₁ − η × ∂E/∂w₁** |

**Tes deux exemples chiffrés**

- pente **−0,115**, pas 0,5, poids 0,4 : 0,4 − 0,5 × (−0,115) = **0,4575** (le poids augmente, l'erreur passe de 0,1072 à 0,1007)
- pente **+0,2**, pas 0,5, poids 0,4 : 0,4 − 0,5 × 0,2 = **0,3** (le poids diminue)

**Ce qu'il faut retenir**

L'apprentissage consiste à répéter : mesurer l'erreur, calculer la pente de chaque poids, corriger chaque poids d'un petit pas. C'est la **descente de gradient**.

Il reste à voir comment calculer la pente exactement, sans passer par le petit test avec `h`, grâce à la règle de la chaîne. On pourra le faire quand tu voudras.

**Partie 1 : les idées simples**

Quand on change w₁, l'effet sur l'erreur passe par trois liens, comme trois engrenages : **w₁ → z → a → E**. Pour chaque lien, on se pose la même question : si la valeur de départ change un tout petit peu, de combien change la suivante ? Ce nombre est une pente.

**Lien 1 : de w₁ vers z.**
z est calculé avec w₁ × (première entrée) + (le reste, qui ne dépend pas de w₁). C'est une droite, donc la pente est la même partout : c'est simplement le nombre qui multiplie w₁, soit l'entrée x₁ (0,8 dans ton exemple).

**Lien 2 : de z vers a.**
C'est l'effet de σ. Comme σ est une courbe, la pente **dépend de l'endroit** : forte au milieu (z proche de 0), presque plate aux extrémités, quand le neurone est déjà très sûr. Une formule la donne à partir de la réponse a. Pour ton neurone, elle vaut environ 0,22.

**Lien 3 : de a vers E.**
L'erreur est un carré, donc aussi une courbe. La pente est négative quand a est en dessous de la bonne réponse (monter fait baisser l'erreur), forte quand le neurone est loin de la bonne réponse et presque nulle quand il en est proche. Pour ton neurone, elle vaut environ −0,655.

**Partie 2 : les notations**

| Lien | Pente | Formule | Valeur pour ton neurone |
|---|---|---|---|
| w₁ → z | ∂z/∂w₁ | **x₁** | 0,8 |
| z → a | ∂a/∂z | **a × (1 − a)** | ≈ 0,22 |
| a → E | ∂E/∂a | **2 × (a − y)** | ≈ −0,655 |

Les trois vérifications que tu pouvais faire :

- si a = 0,5, la pente de σ vaut 0,5 × 0,5 = 0,25
- si a = 0,9 et y = 1, la pente de E vaut 2 × (0,9 − 1) = −0,2
- si w₁ passe de 0,4 à 0,5, z passe de 0,72 à 0,80 (+0,08)

**Ce qu'il faut retenir**

Chaque lien est un petit calcul simple, avec sa propre formule. Ce qui reste à faire, c'est de **multiplier les trois pentes** pour obtenir la pente de w₁ vers l'erreur, ce qui donnera environ −0,115.

Est-ce que tu veux qu'on les assemble maintenant ?