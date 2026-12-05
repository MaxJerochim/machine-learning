import numpy as np

# ---------- Una matriz es una tabla: filas = ejemplos, columnas = características ----------
gusanos = np.array([
    [1.1, 3, 250],   # gusano A: largo, días, crías
    [0.9, 5, 180],   # gusano B
    [1.2, 4, 300],   # gusano C
])
print("Tamaño de la matriz de gusanos:", gusanos.shape)   # (3, 3)
print("Fila del gusano A (un vector):", gusanos[0])

# ---------- Matriz por vector: un producto punto por fila ----------
X = np.array([[1, 2], [3, 4], [5, 6]])
w = np.array([1, 0.5])
print("\nX · w =", X @ w)   # [2. 5. 8.]

# Fila por fila, para ver que es lo mismo
for i, fila in enumerate(X):
    print(f"  fila {i + 1} · w = {fila @ w}")

# ---------- Esto ya es un modelo lineal ----------
mediciones = np.array([
    [1, 3],   # gusano A: largo, peso
    [2, 1],   # gusano B
    [3, 2],   # gusano C
])
pesos = np.array([2, 1])                 # las "perillas" del modelo (inventadas)
print("\nPredicción de días de vida:", mediciones @ pesos)   # [5 5 8]

# ---------- Producto de matrices ----------
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print("\nA · B =\n", A @ B)      # [[19 22] [43 50]]
print("B · A =\n", B @ A)        # [[23 34] [31 46]]: el orden importa

# ---------- Transpuesta e identidad ----------
print("\nX transpuesta (2 × 3):\n", X.T)
I = np.eye(2)
print("A · I =\n", A @ I)        # vuelve a dar A

# ---------- Ejercicio de hoy ----------
M = np.array([[2, 0], [1, 1]])
v = np.array([3, 4])
print("\nEjercicio: M · v =", M @ v)   # [6 7]