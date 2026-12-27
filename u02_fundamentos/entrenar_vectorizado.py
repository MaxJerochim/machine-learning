"""
Unidad 2 - Sesion 5 (parte 1): el MISMO entrenamiento de la sesion 4, pero con matrices.

Antes:  w1 * dias + w2 * comida + b   (una linea por variable)
Ahora:  X @ w + b                      (sirve para 2, 10 o 1000 variables)
"""
import numpy as np
import matplotlib.pyplot as plt

# Datos: cada FILA es un gusano, cada COLUMNA una variable (dias, comida)
X = np.array([
    [1, 0.5],
    [1, 1.5],
    [2, 0.5],
    [2, 1.5],
    [3, 1.0],
    [3, 2.0],
    [4, 0.5],
    [4, 1.5],
])
y = np.array([0.27, 0.48, 0.44, 0.66, 0.73, 0.95, 0.80, 1.03])

n, d = X.shape            # n = 8 gusanos, d = 2 variables
print(f"X tiene forma {X.shape}: {n} gusanos y {d} variables")

# Punto de partida: un w por variable, todos juntos en un vector
w = np.zeros(d)           # [0., 0.]
b = 0.0
eta = 0.05
epocas = 3000

historial_mse = []

for epoca in range(epocas):
    # 1. prediccion de los 8 gusanos de una: cada fila de X por w (producto punto)
    pred = X @ w + b

    # 2. error de cada gusano
    error = y - pred
    mse = np.mean(error ** 2)
    historial_mse.append(mse)

    # 3. derivadas: TODAS las w en una sola linea
    #    X.T @ error hace, para cada columna, la suma de (x * error) de los 8 gusanos
    deriv_w = -2 * X.T @ error / n
    deriv_b = -2 * np.mean(error)

    if epoca % 500 == 0:
        print(f"epoca {epoca:4d} | w = {np.round(w, 4)} | b = {b:.4f} | MSE = {mse:.5f}")

    # 4. mover
    w = w - eta * deriv_w
    b = b - eta * deriv_b

print(f"\nFinal: w = {np.round(w, 4)} | b = {b:.4f} | MSE = {np.mean((y - (X @ w + b)) ** 2):.5f}")
print("(tiene que dar lo mismo que entrenar_multiple.py: w1 = 0.1801, w2 = 0.2189, b = -0.0264)")

# Predecir gusanos nuevos: tambien de a varios
nuevos = np.array([[5, 1.0],
                   [2, 2.0]])
print("\nPredicciones de gusanos nuevos:", np.round(nuevos @ w + b, 3))

plt.plot(historial_mse)
plt.yscale("log")
plt.xlabel("epoca")
plt.ylabel("MSE (escala log)")
plt.title("Entrenamiento vectorizado (mismo resultado que la sesion 4)")
plt.show()