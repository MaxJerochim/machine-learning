"""
Sobreajuste 1: entrenar dos modelos y ver cual predice mejor un gusano que NO vio.

Entrenamos con 3 gusanos (dias 1, 2 y 3) y escondemos el del dia 4.
"""
import numpy as np

# Los 3 gusanos con los que entrenamos
dias  = np.array([1, 2, 3])
largo = np.array([0.35, 0.45, 0.75])

# Entrenar: polyfit busca las perillas (como el descenso por gradiente, pero al toque)
recta    = np.polyfit(dias, largo, 1)    # grado 1 -> [w, b]
parabola = np.polyfit(dias, largo, 2)    # grado 2 -> [w2, w1, b]
print("recta:", recta)          # [0.2   0.117]       -> 0.2*dias + 0.117
print("parabola:", parabola)    # [0.1  -0.2   0.45]  -> 0.1*dias^2 - 0.2*dias + 0.45

# Predecir el gusano escondido: dia 4 (mide 0.88 de verdad)
# np.polyval(perillas, x) = reemplazar x en la formula
print("recta predice:", np.polyval(recta, 4))         # 0.2*4 + 0.117 = 0.917            -> cerca de 0.88
print("parabola predice:", np.polyval(parabola, 4))   # 0.1*16 - 0.2*4 + 0.45 = 1.25    -> lejisimos