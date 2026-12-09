import numpy as np

# --- Media, varianza y desvío ---
grupo_a = np.array([1.0, 1.2, 0.8, 1.1, 0.9])
grupo_b = np.array([0.5, 1.5, 0.6, 1.4, 1.0])

for nombre, g in [("A", grupo_a), ("B", grupo_b)]:
    print(f"Grupo {nombre}: media={g.mean():.2f}  varianza={g.var():.3f}  desvio={g.std():.3f}")

# Varianza "a mano", paso a paso, para ver que da lo mismo
media = grupo_a.mean()
alejamientos = grupo_a - media
cuadrados = alejamientos ** 2
print("alejamientos:", alejamientos.round(2))
print("cuadrados:   ", cuadrados.round(3))
print("varianza a mano:", cuadrados.mean().round(3))

# --- Normalizar (restar media, dividir por desvío) ---
normalizado = (grupo_b - grupo_b.mean()) / grupo_b.std()
print("grupo B normalizado:", normalizado.round(2))

# --- Probabilidad y Bayes con la tabla de gusanos ---
mutantes, normales = 30, 70
brillan_mut, brillan_norm = 24, 7
total = mutantes + normales

p_mut = mutantes / total
p_brilla_dado_mut = brillan_mut / mutantes
p_brilla = (brillan_mut + brillan_norm) / total

p_mut_dado_brilla = p_brilla_dado_mut * p_mut / p_brilla
print(f"P(mutante) = {p_mut:.2f}")
print(f"P(brilla | mutante) = {p_brilla_dado_mut:.2f}")
print(f"P(mutante | brilla) = {p_mut_dado_brilla:.2f}   <- Bayes")