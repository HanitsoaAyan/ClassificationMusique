# Bloc C : optimisation et expériences

Ce document décrit le travail du membre C : la boucle d'apprentissage, la
comparaison des taux d'apprentissage, du momentum et de la taille du réseau,
l'étude de la limite de stabilité, l'effet de la graine et l'étude de la
convergence. Il complète le `README.md` du membre B (réseau et
rétropropagation). Le réseau lui-même (`src/network.py`) n'est pas modifié.

## Ce que fait ce bloc

Le réseau de B calcule le coût et les gradients. Mon code utilise ces
gradients pour mettre à jour les poids et les biais, puis compare plusieurs
façons d'apprendre dans des conditions identiques.

## Fichiers ajoutés

```text
src/optimisation.py          # boucle d'apprentissage (descente simple + momentum)
src/experiences.py           # expériences 1 à 3, CSV et courbes
src/experiences_suite.py     # expériences 4 (grands taux) et 5 (plusieurs graines)
test_validite.py             # vérifie que ma boucle reproduit les résultats de B
test_optimisation.py         # tests automatiques de ma boucle
resultats/experiences/       # CSV et images produits par les expériences
rapport/partie_C.tex         # ma partie du rapport
README_C.md                  # ce fichier
```

## Ce que j'utilise du code de B

| Élément de `src/network.py`               | Usage dans mon code                            |
| ----------------------------------------- | ---------------------------------------------- |
| `ReseauNeurones(57, n_cache, 10, graine)` | réseau avec des poids de départ reproductibles |
| `W1`, `b1`, `W2`, `b2`                    | paramètres modifiés en place                   |
| `retropropagation(X, Y)`                  | renvoie `(gradients, perte)`                   |
| `propagation_avant(X)[3]`                 | sorties `a2`, pour mesurer coût et précision   |
| `predire(X)`                              | prédictions pour la précision de test          |
| `cout(a, y)`                              | fonction de coût                               |

Je n'utilise pas la méthode `entrainer` de B : j'ai écrit ma propre boucle
pour pouvoir la réutiliser et la comparer dans les expériences.

## Boucle d'apprentissage

Mise à jour utilisée (`src/optimisation.py`) :

```text
v     <- momentum * v + gradient
theta <- theta - eta * v
```

Avec `momentum = 0`, c'est la descente de gradient simple. La vitesse `v` est
créée une seule fois avant l'entraînement et remise à zéro au début de chaque
nouvelle expérience.

Cette formule est équivalente à celle de B (`v <- mu*v - eta*g`, `w <- w + v`)
en posant `v_B = -eta * v`.

À chaque époque :

1. les 787 morceaux sont mélangés ;
2. on les découpe en mini-lots de 64 (13 mises à jour par époque) ;
3. le coût et la précision sont mesurés à la fin de l'époque, sur tout le
   jeu d'apprentissage.

Si le coût n'est plus fini (`NaN` ou `inf`), l'entraînement s'arrête : on
considère que l'essai a divergé.

## Installation et exécution

Python 3.10+ et NumPy, comme pour B. Matplotlib est nécessaire pour tracer
les courbes (outil de visualisation, pas de machine learning). Il est dans
`requirements.txt`. Lancer depuis la racine du projet :

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python test_validite.py
.venv/bin/python test_optimisation.py
.venv/bin/python -m src.experiences
.venv/bin/python -m src.experiences_suite
```

## Protocole expérimental

- mêmes données (celles de A) ;
- 800 époques et mini-lots de 64 ;
- même graine (42) : mêmes poids de départ et même ordre des mini-lots, sauf
  pour l'expérience 5 où la graine change volontairement ;
- un seul paramètre change d'une expérience à l'autre ;
- le coût est toujours mesuré de la même façon (fin d'époque, jeu complet).

| Expérience              | Paramètre qui varie        | Valeurs                        | Sortie                             |
| ----------------------- | -------------------------- | ------------------------------ | ---------------------------------- |
| 1. Taux d'apprentissage | `eta` (momentum = 0)       | 0,001 ; 0,01 ; 0,1 ; 0,5 ; 1,0 | `exp1_taux_apprentissage.csv/.png` |
| 2. Momentum             | `momentum` (eta = 0,1)     | 0 ; 0,5 ; 0,9                  | `exp2_momentum.csv/.png`           |
| 3. Taille du réseau     | `n_cache` (eta = 0,5)      | 8 ; 16 ; 32 ; 64 ; 128         | `exp3_taille_reseau.csv/.png`      |
| 4. Grands taux          | `eta` (momentum = 0)       | 2 ; 5 ; 10 ; 20                | `exp4_grands_taux.csv/.png`        |
| 5. Plusieurs graines    | graine (0 à 4)             | 3 réglages (voir plus bas)     | `exp5_graines.csv`                 |

La précision de test est indicative : l'évaluation officielle (précision,
matrice de confusion) est la partie du membre A. Le jeu de test contient 198
morceaux, donc un morceau vaut environ 0,5 point.

## Tests

`test_validite.py` : avec `eta = 0.5`, `momentum = 0`, 800 époques et graine
42, je retrouve les résultats de B (coût final 0,0308, précision
d'apprentissage 84,75 %, précision de test 72,22 %).

`test_optimisation.py` vérifie, sur les vraies données :

- les formes de `X_train` et `y_train` (787 x 57 et 787) ;
- que le coût diminue sur 20 époques ;
- que les poids sont bien modifiés ;
- qu'une même graine donne exactement les mêmes résultats ;
- que ma boucle donne le même coût que `entrainer` de B, avec et sans
  momentum (30 époques).

- [x] `test_validite.py` : résultats proches de ceux de B.
- [ ] `test_optimisation.py` : à lancer et à cocher une fois « Tous les tests
      sont passés » affiché.

## Résultats

### Expérience 1 : taux d'apprentissage (descente simple)

| eta   | Coût final | Préc. train (%) | Préc. test (%) | Temps (s) |
| ----: | ---------: | --------------: | -------------: | --------: |
| 0,001 | 0,1118     | 13,98           | 14,65          | 4,0       |
| 0,01  | 0,0834     | 33,80           | 33,84          | 3,7       |
| 0,1   | 0,0599     | 58,58           | 57,58          | 3,7       |
| 0,5   | 0,0308     | 84,75           | 72,22          | 4,0       |
| 1,0   | 0,0199     | 91,87           | 72,73          | 3,8       |

### Expérience 2 : momentum (eta = 0,1)

| momentum | Pas effectif | Coût final | Préc. train (%) | Préc. test (%) | Temps (s) |
| -------: | -----------: | ---------: | --------------: | -------------: | --------: |
| 0        | 0,1          | 0,0599     | 58,58           | 57,58          | 4,0       |
| 0,5      | 0,2          | 0,0481     | 72,68           | 62,63          | 4,0       |
| 0,9      | 1,0          | 0,0200     | 92,25           | 73,23          | 4,3       |

Le pas effectif vaut `eta / (1 - momentum)` quand le gradient est à peu près
constant.

### Expérience 3 : taille du réseau (eta = 0,5)

| Neurones cachés | Paramètres | Coût final | Préc. train (%) | Préc. test (%) | Temps (s) |
| --------------: | ---------: | ---------: | --------------: | -------------: | --------: |
| 8               | 554        | 0,0438     | 74,08           | 63,13          | 2,0       |
| 16              | 1098       | 0,0353     | 83,35           | 70,20          | 2,9       |
| 32              | 2186       | 0,0308     | 84,75           | 72,22          | 3,9       |
| 64              | 4362       | 0,0288     | 86,79           | 71,21          | 8,8       |
| 128             | 8714       | 0,0282     | 86,66           | 72,73          | 16,1      |

Les temps dépendent de l'ordinateur utilisé.

### Expérience 4 : grands taux d'apprentissage (descente simple)

| eta | Coût final | Préc. train (%) | Préc. test (%) | Temps (s) |
| --: | ---------: | --------------: | -------------: | --------: |
| 2   | 0,0107     | 95,81           | 70,71          | 5,4       |
| 5   | 0,0039     | 97,59           | 70,20          | 5,9       |
| 10  | 0,0028     | 97,71           | 70,71          | 5,8       |
| 20  | 0,0023     | 97,84           | 72,22          | 5,5       |

### Expérience 5 : 5 graines (0 à 4)

Les poids de départ et l'ordre des mini-lots changent avec la graine.
Écart-type corrigé (ddof = 1), calculé sur 5 valeurs : indicatif.

| Réglage                 | Coût moyen | Écart-type coût | Test moyen (%) | Écart-type test (points) |
| ----------------------- | ---------: | --------------: | -------------: | -----------------------: |
| simple eta = 0,1        | 0,0594     | 0,0006          | 57,98          | 1,15                     |
| simple eta = 1,0        | 0,0199     | 0,0006          | 72,22          | 1,07                     |
| momentum 0,9, eta = 0,1 | 0,0199     | 0,0006          | 72,53          | 1,05                     |

Précision d'apprentissage moyenne : 59,52 % pour `eta = 0,1` simple, 91,33 %
pour les deux autres réglages.

## Observations

- **Taux d'apprentissage** : plus `eta` est grand, plus le coût baisse vite.
  Avec `eta = 0,001`, la précision d'apprentissage reste à 14 % (environ 10 %
  au hasard).
- **Grands taux** : aucune divergence jusqu'à `eta = 20`. Les sorties étant des
  sigmoïdes, le coût reste borné entre 0 et 1. Les courbes de `eta = 10` et
  `eta = 20` montrent seulement de petites irrégularités au début. La limite de
  stabilité n'a pas été trouvée.
- **Coût et test** : le coût continue de baisser (0,0308 pour `eta = 0,5`,
  0,0023 pour `eta = 20`) et la précision d'apprentissage monte jusqu'à 97,84 %,
  mais la précision de test reste entre 70,20 % et 72,73 %. L'écart entre
  apprentissage et test atteint environ 25 points : surapprentissage.
- **Momentum** : avec `eta = 0,1`, `momentum = 0,9` donne presque le même
  résultat que la descente simple avec `eta = 1,0`, sur la graine 42 (coûts
  0,01997 et 0,01995) et sur 5 graines (0,01992 et 0,01990). Dans ces essais, il
  agit surtout comme un pas plus grand ; aucun avantage de stabilité n'a été mis
  en évidence.
- **Graines** : la graine change la précision de test d'environ 1 point
  (2 morceaux). La différence entre `eta = 0,1` et `eta = 1,0` (environ 14
  points) est bien plus grande, donc réelle. Les écarts de un ou deux morceaux
  entre deux réglages proches, avec une seule graine, sont du bruit.
- **Taille du réseau** : de 8 à 32 neurones, le coût et la précision de test
  s'améliorent nettement. Au-delà de 32, le gain sur le coût est faible, le
  temps augmente fortement et la précision de test ne change pas de façon
  nette (1 à 3 morceaux d'écart).
- **Convergence** : à 800 époques, la plupart des courbes baissent encore.
  Seules celles de `eta = 10` et `eta = 20` deviennent presque plates après
  environ 300 époques.

## Lien avec l'évaluation de A (`resultats/evaluation.txt`)

La précision de test de A (0,7222, soit 143 morceaux sur 198) est la même que
celle de mon essai `eta = 0,5` avec 32 neurones (expériences 1 et 3).

Morceaux bien classés par genre :

| Genre     | Bien classés | Total |
| --------- | -----------: | ----: |
| blues     | 11           | 20    |
| classique | 19           | 20    |
| country   | 14           | 20    |
| disco     | 15           | 20    |
| hiphop    | 11           | 20    |
| jazz      | 17           | 20    |
| métal     | 15           | 18    |
| pop       | 17           | 20    |
| reggae    | 17           | 20    |
| rock      | 7            | 20    |

Le classique est le mieux reconnu (19 sur 20) et le rock le moins bien (7 sur
20, dont 5 classés disco). Confusions citées par A : rock vers disco (5),
hiphop vers disco (3), blues vers jazz (2), blues vers métal (2), country vers
blues (2).

Même avec un coût d'apprentissage très faible (expérience 4), la précision de
test reste autour de 70 à 72 %. Cela suggère que la limite vient moins de la
méthode d'optimisation que du modèle, des caractéristiques ou de la quantité de
données, ce que mes expériences ne permettent pas de trancher. À discuter avec
A.

## Limites

- Les expériences 1 à 4 utilisent une seule graine ; l'expérience 5 en utilise
  cinq, pour trois réglages seulement.
- Jeu de test de 198 morceaux : un écart de quelques morceaux n'est pas
  significatif.
- 800 époques ne suffisent pas pour voir une stabilisation du coût dans la
  plupart des cas.
- Aucune limite de stabilité trouvée jusqu'à `eta = 20`.
- Les mini-lots ajoutent du bruit au gradient.
- Sigmoïdes avec erreur quadratique (choix de B) ; softmax et entropie
  croisée seraient une extension possible.
- Méthodes d'ordre deux (Newton) discutées dans le rapport, mais non testées :
  la hessienne ferait 2186 x 2186 entrées.


## Lien avec le rapport

Ma partie est dans `rapport/partie_C.tex`. Les figures sont lues dans
`resultats/experiences/`.
