import numpy as np
import matplotlib.pyplot as plt

# --- Datos: días y largo de los gusanos (los "reales", con variación) ---
dias  = np.array([1, 2, 3, 4])
largo = np.array([0.35, 0.45, 0.75, 0.88])


# --- El modelo: una recta ---
def predecir(x, w, b):
    """Devuelve la predicción de la recta y = w*x + b. x puede ser un número o un array."""
    return w * x + b


# --- Predecir un caso nuevo ---
w, b = 0.2, 0.1
print(f"Gusano de 6 días → {predecir(6, w, b):.2f} mm")

# --- Errores (residuos) de cada punto ---
predicho = predecir(dias, w, b)          # numpy: calcula los 4 de una (broadcasting)
residuos = largo - predicho
print("predicho:", predicho.round(2))
print("residuos:", residuos.round(2))

# --- Dibujar: los puntos y tres rectas distintas ---
x_linea = np.linspace(0, 5, 50)          # 50 puntos entre 0 y 5, para dibujar la recta lisa

plt.scatter(dias, largo, color="black", zorder=3, label="mediciones")
plt.plot(x_linea, predecir(x_linea, 0.2, 0.1), label="w=0.2, b=0.1 (buena)")
plt.plot(x_linea, predecir(x_linea, 0.18, 0.1), label="w=0.18, b=0.1 (buena -)")
plt.plot(x_linea, predecir(x_linea, 0.4, 0.0), label="w=0.4, b=0.0 (muy empinada)")
plt.plot(x_linea, predecir(x_linea, 0.0, 0.6), label="w=0.0, b=0.6 (plana)")

# líneas verticales punteadas: el error de cada punto respecto de la recta buena
for x, y_real, y_pred in zip(dias, largo, predicho):
    plt.plot([x, x], [y_real, y_pred], "r--", linewidth=1)

plt.xlabel("días")
plt.ylabel("largo (mm)")
plt.title("Regresión lineal: ¿qué recta describe mejor los datos?")
plt.legend()
plt.grid(alpha=0.3)
plt.show()