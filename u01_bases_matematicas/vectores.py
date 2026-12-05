import numpy as np

# Un vector en NumPy es un "array"
u = np.array([3, 1])
v = np.array([1, 2])

# Bloque 2: operaciones
print("u + v      =", u + v)          # suma componente a componente
print("2 * u      =", 2 * u)          # multiplicar por un número
print("norma de u =", np.linalg.norm(u))   # el largo: raíz de 3² + 1²

# Bloque 3: producto punto y coseno
punto = u @ v                          # el @ es el producto punto
coseno = punto / (np.linalg.norm(u) * np.linalg.norm(v))
print("u · v      =", punto)
print("coseno     =", round(coseno, 2))

# Con más dimensiones es exactamente igual
a = np.array([2, 1, 1, 2])             # AACGTT contada como (A, C, G, T)
b = np.array([4, 2, 2, 4])             # AACGTTAACGTT
c = np.array([0, 2, 4, 0])             # GGGGCC

def similitud(x, y):
    return x @ y / (np.linalg.norm(x) * np.linalg.norm(y))

print("AACGTT vs AACGTTAACGTT =", round(similitud(a, b), 2))
print("AACGTT vs GGGGCC       =", round(similitud(a, c), 2))