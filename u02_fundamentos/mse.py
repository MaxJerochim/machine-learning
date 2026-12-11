import numpy as np
import matplotlib.pyplot as plt

dias  = np.array([1, 2, 3, 4])
largo = np.array([0.35, 0.45, 0.75, 0.88])


def predecir(x, w, b):
    return w * x + b


def mse(w, b):
    """Error cuadrático medio de la recta (w, b) sobre los datos."""
    predicho = predecir(dias, w, b)
    errores = largo - predicho          # paso 1: error de cada punto
    cuadrados = errores ** 2            # paso 2: al cuadrado
    return cuadrados.mean()             # paso 3: promedio


# --- Comparar las cuatro rectas ---
rectas = [(0.2, 0.1), (0.18, 0.1), (0.0, 0.6), (0.4, 0.0)]
for w, b in rectas:
    print(f"w={w:<5} b={b:<4} → MSE = {mse(w, b):.4f}")

# --- La forma del error: probar muchos w con b fijo ---
b_fijo = 0.1
ws = np.linspace(-0.1, 0.5, 100)                   # 100 valores de w para probar
errores = [mse(w, b_fijo) for w in ws]             # el MSE de cada uno

mejor = ws[np.argmin(errores)]                     # argmin: la posición del valor más chico
print(f"\nCon b={b_fijo}, el w con menos error es ≈ {mejor:.3f}")

plt.plot(ws, errores)
plt.axvline(mejor, color="red", linestyle="--", label=f"mínimo en w ≈ {mejor:.3f}")
plt.xlabel("w (pendiente de la recta)")
plt.ylabel("MSE (error)")
plt.title("El error en función de w: una U con un fondo")
plt.legend()
plt.grid(alpha=0.3)
plt.show()