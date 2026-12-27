"""
Unidad 2 - Sesion 4: regresion con DOS variables.

largo = w1 * dias + w2 * comida + b

La receta es la misma de la sesion 3, con una derivada mas:
  1. error:              y - (w1*x1 + w2*x2 + b)
  2. derivada de w1:     2 * error * (-x1)
  3. derivada de w2:     2 * error * (-x2)
  4. derivada de b:      2 * error * (-1)
  5. mover:              nueva = vieja - eta * derivada
"""
import numpy as np
import matplotlib.pyplot as plt

# Datos
dias   = np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=float)
comida = np.array([0.5, 1.5, 0.5, 1.5, 1.0, 2.0, 0.5, 1.5])   # NUEVO
largo  = np.array([0.27, 0.48, 0.44, 0.66, 0.73, 0.95, 0.80, 1.03])

# Punto de partida
w1 = 0.0
w2 = 0.0   # NUEVO
b = 0.0
eta = 0.05
epocas = 3000

historial_mse = []

for epoca in range(epocas):
    # 1. error de cada gusano
    error = largo - (w1 * dias + w2 * comida + b)

    mse = np.mean(error ** 2)
    historial_mse.append(mse)

    # 2, 3, 4. derivadas (promedio de los 8 gusanos)
    deriv_w1 = np.mean(2 * error * (-dias))
    deriv_w2 = np.mean(2 * error * (-comida))   # NUEVO
    deriv_b  = np.mean(2 * error * (-1))

    if epoca % 500 == 0:
        print(f"epoca {epoca:4d} | w1 = {w1:.4f} | w2 = {w2:.4f} | b = {b:.4f} | MSE = {mse:.5f}")

    # 5. mover las tres
    w1 = w1 - eta * deriv_w1
    w2 = w2 - eta * deriv_w2   # NUEVO
    b  = b  - eta * deriv_b

mse_final = np.mean((largo - (w1 * dias + w2 * comida + b)) ** 2)
print(f"\nFinal:   w1 = {w1:.4f} | w2 = {w2:.4f} | b = {b:.4f} | MSE = {mse_final:.5f}")

# Comparacion con la respuesta exacta (como polyfit, pero para varias variables)
X = np.column_stack([dias, comida, np.ones(len(dias))])
exacta, *_ = np.linalg.lstsq(X, largo, rcond=None)
print(f"Exacta:  w1 = {exacta[0]:.4f} | w2 = {exacta[1]:.4f} | b = {exacta[2]:.4f}")

# Usar el modelo: predecir un gusano nuevo
pred = w1 * 5 + w2 * 1.0 + b
print(f"\nPrediccion: gusano de 5 dias que comio 1.0 mg -> {pred:.3f}")

# Grafico del error
plt.plot(historial_mse)
plt.yscale("log")
plt.xlabel("epoca")
plt.ylabel("MSE (escala log)")
plt.title("Entrenamiento con 2 variables")
plt.show()