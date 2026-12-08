import numpy as np

# ---------- 1. Una perilla: f(x) = x² ----------
def f(x):
    return x ** 2

def derivada(x):
    return 2 * x                 # regla de la potencia

x = 3.0                          # punto de partida
eta = 0.1                        # tasa de aprendizaje (tamaño del paso)

print("Una perilla:")
for paso in range(1, 6):
    x = x - eta * derivada(x)    # un paso cuesta abajo
    print(f"  paso {paso}: x = {x:.4f}   error = {f(x):.4f}")


# ---------- 2. Chequear la derivada con la definición (el límite) ----------
def derivada_numerica(funcion, x, h=0.0001):
    return (funcion(x + h) - funcion(x)) / h     # "subí ÷ avancé" con h chiquito

print("\nDerivada en x = 1.5:")
print("  con la regla 2x:  ", derivada(1.5))
print("  con el límite:    ", round(derivada_numerica(f, 1.5), 4))


# ---------- 3. Dos perillas: f(x, y) = x² + y² ----------
def gradiente(p):
    x, y = p
    return np.array([2 * x, 2 * y])   # (parcial respecto de x, parcial respecto de y)

p = np.array([3.0, 1.0])
print("\nDos perillas, gradiente en (3, 1):", gradiente(p))

for paso in range(1, 6):
    p = p - eta * gradiente(p)        # las dos perillas se mueven a la vez
    print(f"  paso {paso}: p = {np.round(p, 4)}   error = {np.sum(p ** 2):.4f}")