"""
Lasso: el freno que APAGA las perillas que no sirven (las deja en 0).

30 gusanos con 4 datos cada uno. El largo depende SOLO de los dias y la comida.
Los otros dos (color de la placa y numero de estante) no tienen nada que ver.
El modelo no lo sabe. Vemos si Ridge y Lasso se dan cuenta.
"""
import numpy as np

# ---------------- 1. Los datos ----------------
rng = np.random.default_rng(3)
n = 30
dias    = rng.uniform(0, 1, n)      # los 4 datos ya estan entre 0 y 1
comida  = rng.uniform(0, 1, n)
color   = rng.uniform(0, 1, n)      # no influye
estante = rng.uniform(0, 1, n)      # no influye

largo = 0.8 * dias + 0.4 * comida + 0.1 + rng.normal(0, 0.08, n)

X = np.column_stack([dias, comida, color, estante])      # 4 columnas = 4 perillas


# ---------------- 2. Ridge: el for de siempre ----------------
def entrenar_ridge(X, y, lam):
    w = np.zeros(4)
    b = 0.0
    eta = 0.1
    for epoca in range(20000):
        error = y - (X @ w + b)
        brujula_error = -2 * X.T @ error / n
        freno = 2 * lam * w                       # perilla chica -> freno chico
        w = w - eta * (brujula_error + freno)
        b = b - eta * (-2 * np.mean(error))
    return w


# ---------------- 3. Lasso: cambia SOLO el freno ----------------
def entrenar_lasso(X, y, lam):
    w = np.zeros(4)
    b = 0.0
    eta = 0.1
    for epoca in range(20000):
        error = y - (X @ w + b)
        brujula_error = -2 * X.T @ error / n
        w = w - eta * brujula_error               # primero el paso normal, sin freno
        b = b - eta * (-2 * np.mean(error))

        # el freno: a cada perilla se le resta SIEMPRE lo mismo, sea grande o chica
        resta = eta * lam
        for j in range(4):
            if w[j] > resta:
                w[j] = w[j] - resta               # positiva: baja hacia el 0
            elif w[j] < -resta:
                w[j] = w[j] + resta               # negativa: sube hacia el 0
            else:
                w[j] = 0                          # era mas chica que la resta: se APAGA
    return w


# ---------------- 4. Comparar ----------------
print("              dias   comida   color   estante")
print("la verdad    0.800    0.400   0.000    0.000")
for nombre, w in [("sin freno", entrenar_ridge(X, largo, 0)),
                  ("Ridge    ", entrenar_ridge(X, largo, 0.02)),
                  ("Lasso    ", entrenar_lasso(X, largo, 0.02))]:
    print(f"{nombre}   {w[0]:6.3f}   {w[1]:6.3f}  {w[2]:6.3f}   {w[3]:6.3f}")