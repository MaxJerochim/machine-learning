"""
Practica final de la unidad 2: predecir el largo de un gusano a partir de sus dias.
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------------- PARTE 1. Los datos ----------------
# 24 gusanos inventados: crecen 0.18 por dia, arrancan en 0.13, y hay ruido
rng = np.random.default_rng(46)
dias = rng.uniform(0.5, 8, 24)
largo = 0.18 * dias + 0.13 + rng.normal(0, 0.08, 24)

# mezclar los numeros del 0 al 23
orden = rng.permutation(24)

# separar en 3 grupos
ent = orden[:12]         # los primeros 12     -> entrenamiento
val = orden[12:18]       # los 6 que siguen    -> validacion
pru = orden[18:]         # los ultimos 6       -> prueba

# cuantos gusanos hay en cada grupo (len = cantidad de elementos)
print("entrenamiento:", len(ent), "| validacion:", len(val), "| prueba:", len(pru))

# los primeros 3 gusanos de entrenamiento ([:3] = los primeros 3, round = 2 decimales)
print("dias: ", dias[ent][:3].round(2))
print("largo:", largo[ent][:3].round(2))

# ---------------- PARTE 2. Entrenar desde cero ----------------
x = dias[ent]            # los dias de los 12 de entrenamiento
y = largo[ent]           # sus largos reales

w = 0.0                  # cuanto crece por dia (arranca sin saber nada)
b = 0.0                  # largo al dia 0
eta = 0.01               # tamaño del paso
errores = []             # aca guardo el error de cada vuelta, para graficarlo

for epoca in range(5000):
    prediccion = w * x + b                   # lo que dice la recta para cada gusano
    error = y - prediccion                   # real - prediccion
    errores.append(np.mean(error ** 2))      # el MSE de esta vuelta

    deriv_w = np.mean(-2 * x * error)        # para donde mover w
    deriv_b = np.mean(-2 * error)            # para donde mover b (igual, pero sin la x)

    w = w - eta * deriv_w
    b = b - eta * deriv_b

 # mostrar solo algunas vueltas (si no, imprime 5000 lineas)
    if epoca in [0, 1, 2, 100, 1000, 4999]:
        print(f"vuelta {epoca:<5} error: {errores[-1]:.4f}   w: {w:.4f}   b: {b:.4f}")

print("\nw:", round(w, 4), "| b:", round(b, 4))
print("error al empezar:", round(errores[0], 4), "| error al final:", round(errores[-1], 4))

# grafico: como baja el error en las primeras 50 vueltas
plt.plot(errores[:50])
plt.xlabel("vuelta")
plt.ylabel("error (MSE)")
plt.title("El error baja mientras entrena")
plt.show()

# ---------------- PARTE 3. Comprobar con polyfit ----------------
# polyfit busca la mejor recta (grado 1) y devuelve 2 perillas: primero w, despues b
w_poly, b_poly = np.polyfit(x, y, 1)

print("\n           w        b")
print(f"mi for   {w:.4f}   {b:.4f}")
print(f"polyfit  {w_poly:.4f}   {b_poly:.4f}")

# la diferencia tiene que ser casi 0
print("diferencia en w:", round(abs(w - w_poly), 4), "| en b:", round(abs(b - b_poly), 4))

# ---------------- PARTE 4. Sobreajuste: que grado conviene ----------------
mejor_grado = None
mejor_error = None

print("\ngrado | perillas | error entrenamiento | error validacion")
for grado in [1, 2, 4, 9]:
    perillas = np.polyfit(x, y, grado)                                          # entreno SOLO con entrenamiento

    error_ent = np.mean((y - np.polyval(perillas, x)) ** 2)                     # con los que VIO
    error_val = np.mean((largo[val] - np.polyval(perillas, dias[val])) ** 2)    # con los que NO vio

    print(f"  {grado}   |    {len(perillas):<2}    |       {error_ent:.4f}        |     {error_val:.4f}")

    if mejor_error is None or error_val < mejor_error:                          # me quedo con el de menor validacion
        mejor_grado = grado
        mejor_error = error_val

print("El mejor grado es:", mejor_grado)

# grafico: la recta contra la curva de grado 9
linea = np.linspace(0.5, 7.5, 200)                       # 200 dias seguidos, para dibujar las curvas
plt.scatter(x, y, color="black", label="entrenamiento")
plt.scatter(dias[val], largo[val], color="red", label="validacion")
plt.plot(linea, np.polyval(np.polyfit(x, y, 1), linea), label="grado 1")
plt.plot(linea, np.polyval(np.polyfit(x, y, 9), linea), label="grado 9")
plt.xlabel("dias")
plt.ylabel("largo")
plt.legend()
plt.show()

# ---------------- PARTE 5. Ridge: 9 perillas, pero con freno ----------------
z = dias / 8                            # achico los dias para que queden entre 0 y 1
X = np.column_stack([z, z**2, z**3, z**4, z**5, z**6, z**7, z**8, z**9])


def entrenar(X, y, lam):
    """El mismo for de la parte 2, con 9 perillas y freno."""
    n = len(y)
    w = np.zeros(9)                               # 9 perillas, arrancan en 0
    b = 0.0
    eta = 0.1

    for epoca in range(200000):
        prediccion = X @ w + b
        error = y - prediccion
        brujula_error = -2 * X.T @ error / n      # para donde mover cada perilla
        freno = 2 * lam * w                       # empuja las perillas hacia el 0
        w = w - eta * (brujula_error + freno)
        b = b - eta * (-2 * np.mean(error))       # a la b no se la frena

    return w, b


mejor_lam = None
mejor_error_ridge = None

print("\nfreno    | error entrenamiento | error validacion")
for lam in [0, 0.0001, 0.001, 0.01, 0.1, 1]:
    w_ridge, b_ridge = entrenar(X[ent], largo[ent], lam)
    error_ent = np.mean((largo[ent] - (X[ent] @ w_ridge + b_ridge)) ** 2)
    error_val = np.mean((largo[val] - (X[val] @ w_ridge + b_ridge)) ** 2)
    print(f"{lam:<8} |       {error_ent:.4f}        |     {error_val:.4f}")

    if mejor_error_ridge is None or error_val < mejor_error_ridge:
        mejor_lam = lam
        mejor_error_ridge = error_val

print("El mejor freno es:", mejor_lam)

# ---------------- NOTA FINAL: la prueba, UNA sola vez ----------------
# la recta y Ridge empatan en validacion: elijo la recta, que es mas simple.
# w y b son las que encontro mi for en la parte 2
error_prueba = np.mean((largo[pru] - (w * dias[pru] + b)) ** 2)
print("\nError en PRUEBA de la recta:", round(error_prueba, 4))
print("Le erra por mas o menos:", round(np.sqrt(error_prueba), 2))