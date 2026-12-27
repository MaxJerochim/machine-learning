"""
Regularizacion 2: elegir el freno (lam) JUSTO con validacion.

Es regularizacion_1b.py con 9 perillas, mas gusanos y separados en 3 grupos.
El entrenamiento es el MISMO for de siempre, metido adentro de una funcion.
"""
import numpy as np

# ---------------- 1. Los datos ----------------
# 20 gusanos inventados: crecen en linea recta, con ruido
rng = np.random.default_rng(54)
dias = rng.uniform(0.5, 8, 20)
largo = 0.18 * dias + 0.13 + rng.normal(0, 0.08, 20)

# 3 grupos. Hay 9 perillas y solo 8 gusanos para entrenar: el modelo tiende a memorizar
orden = rng.permutation(20)
ent = orden[:8]          # entrenamiento (8)
val = orden[8:14]        # validacion (6)
pru = orden[14:]         # prueba (6)

# ---------------- 2. La tabla X: 9 columnas, una por perilla ----------------
z = dias / 8                            # achico los dias para que queden entre 0 y 1
X = np.column_stack([z, z**2, z**3, z**4, z**5, z**6, z**7, z**8, z**9])


# ---------------- 3. Funcion que ENTRENA ----------------
def entrenar(X, y, lam):
    """El for de regularizacion_1.py. Devuelve las perillas w y la b."""
    n = len(y)                                    # cuantos gusanos hay
    w = np.zeros(9)                               # 9 perillas, arrancan en 0
    b = 0.0
    eta = 0.1

    for epoca in range(200000):
        prediccion = X @ w + b
        error = y - prediccion                    # real - prediccion

        brujula_error = -2 * X.T @ error / n      # para donde mover cada perilla
        freno = 2 * lam * w                       # empuja las perillas hacia el 0

        w = w - eta * (brujula_error + freno)
        b = b - eta * (-2 * np.mean(error))       # a la b no se la frena

    return w, b


# ---------------- 4. Funcion que MIDE el error ----------------
def mse(X, y, w, b):
    """Cuanto le erra el modelo a estos gusanos, en promedio."""
    prediccion = X @ w + b
    error = y - prediccion
    return np.mean(error ** 2)


# ---------------- 5. Probar frenos y quedarse con el mejor ----------------
mejor_lam = None
mejor_error = None

print("freno    | error entrenamiento | error validacion")
for lam in [0, 0.0001, 0.001, 0.01, 0.1, 1]:
    w, b = entrenar(X[ent], largo[ent], lam)          # entreno SOLO con entrenamiento
    error_ent = mse(X[ent], largo[ent], w, b)
    error_val = mse(X[val], largo[val], w, b)         # mido con los que NO vio
    print(f"{lam:<8} |      {error_ent:.4f}         |     {error_val:.4f}")

    if mejor_error is None or error_val < mejor_error:
        mejor_lam = lam
        mejor_error = error_val

print("\nEl mejor freno es:", mejor_lam)

# ---------------- 6. Nota final: PRUEBA, una sola vez ----------------
w, b = entrenar(X[ent], largo[ent], mejor_lam)
print("Error en PRUEBA:", round(mse(X[pru], largo[pru], w, b), 4))