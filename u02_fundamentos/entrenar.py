"""
Unidad 2 - Sesion 3: entrenar la recta con descenso por gradiente.

Cada vuelta (epoca) hace la misma receta que hicimos a mano:
  1. error de cada gusano:      y - (w*x + b)
  2. derivada de w (promedio):  2 * error * (-x)
  3. derivada de b (promedio):  2 * error * (-1)
  4. mover w y b:               nueva = vieja - eta * derivada
"""
import numpy as np
import matplotlib.pyplot as plt

# Datos: dias y largo de los gusanos
dias = np.array([1, 2, 3, 4], dtype=float)
largo = np.array([0.35, 0.45, 0.75, 0.88])

# Punto de partida
w = 0.0
b = 0.0
eta = 0.05       # tamano del paso
epocas = 2000    # cuantas vueltas

historial_mse = []

for epoca in range(epocas):
    # 1. error de cada gusano (los 4 de una, numpy hace la cuenta para cada uno)
    error = largo - (w * dias + b)

    # MSE actual (para ver si baja)
    mse = np.mean(error ** 2)
    historial_mse.append(mse)

    # 2. derivada de w de cada gusano, y promedio
    deriv_w = np.mean(2 * error * (-dias))

    # 3. derivada de b de cada gusano, y promedio
    deriv_b = np.mean(2 * error * (-1))

    if epoca % 200 == 0:
        print(f"epoca {epoca:4d} | w = {w:.4f} | b = {b:.4f} | MSE = {mse:.5f}")

    # 4. mover w y b al reves de su derivada
    w = w - eta * deriv_w
    b = b - eta * deriv_b

mse_final = np.mean((largo - (w * dias + b)) ** 2)
print(f"\nFinal:      w = {w:.4f} | b = {b:.4f} | MSE = {mse_final:.5f}")

# Comparacion con la respuesta exacta de numpy
w_exacta, b_exacta = np.polyfit(dias, largo, 1)
print(f"np.polyfit: w = {w_exacta:.4f} | b = {b_exacta:.4f}")

# Graficos
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(historial_mse)
ax1.set_yscale("log")
ax1.set_xlabel("epoca")
ax1.set_ylabel("MSE (escala log)")
ax1.set_title("El error baja en cada vuelta")

xs = np.linspace(0, 5, 50)
ax2.scatter(dias, largo, color="red", label="gusanos")
ax2.plot(xs, w * xs + b, label=f"recta aprendida: {w:.3f}x + {b:.3f}")
ax2.set_xlabel("dias")
ax2.set_ylabel("largo")
ax2.set_title("Recta final")
ax2.legend()

plt.tight_layout()
plt.show()