"""
Sobreajuste 3: el caso CONTRARIO. Ahora la parabola gana.

Estos gusanos crecen rapido al principio y despues FRENAN (como en la vida real).
La recta no puede curvarse para seguirlos: eso se llama SUBAJUSTE (modelo demasiado simple).

El codigo es igual a sobreajuste_2.py: solo cambian los datos.
"""
import numpy as np

# 5 gusanos para entrenar (el del dia 4 lo escondemos)
dias  = np.array([1, 2, 3, 5, 6])
largo = np.array([0.30, 0.55, 0.72, 0.89, 0.92])   # crecen mucho al principio y poco al final

# El gusano escondido
dia_nuevo   = 4
largo_nuevo = 0.83

# Entrenar
recta    = np.polyfit(dias, largo, 1)    # [0.118  0.273]          -> 0.118*dias + 0.273
parabola = np.polyfit(dias, largo, 2)    # [-0.028  0.318  0.017]  -> curva que sube y despues se aplana
print("recta:", recta)
print("parabola:", parabola)

# ---------------- RECTA ----------------
pred_entrenamiento = np.polyval(recta, dias)                       # [0.392 0.51 0.629 0.866 0.984]
error_entrenamiento = np.mean((largo - pred_entrenamiento) ** 2)
print("RECTA    error entrenamiento:", round(error_entrenamiento, 5))   # 0.00461 -> le erra bastante a los que vio

pred_nuevo = np.polyval(recta, dia_nuevo)                          # 0.747
error_nuevo = (largo_nuevo - pred_nuevo) ** 2
print("RECTA    error gusano nuevo:  ", round(error_nuevo, 5))          # 0.00687 -> tambien le erra al nuevo

# ---------------- PARABOLA ----------------
pred_entrenamiento = np.polyval(parabola, dias)                    # [0.307 0.54 0.718 0.904 0.912] -> muy cerca
error_entrenamiento = np.mean((largo - pred_entrenamiento) ** 2)
print("PARABOLA error entrenamiento:", round(error_entrenamiento, 5))   # 0.00008 -> muy bajo

pred_nuevo = np.polyval(parabola, dia_nuevo)                       # 0.839
error_nuevo = (largo_nuevo - pred_nuevo) ** 2
print("PARABOLA error gusano nuevo:  ", round(error_nuevo, 5))          # 0.00007 -> muy bajo tambien: GANA

# Conclusion:
#   - Recta:    error ALTO en los dos lugares          -> SUBAJUSTE (es demasiado simple, no puede curvarse)
#   - Parabola: error BAJO y PARECIDO en los dos       -> buen ajuste (la curva de los datos es real)
#
# Comparacion con sobreajuste_2.py:
#   - alla la parabola memorizo el ruido  -> SOBREAJUSTE
#   - aca la parabola sigue una forma real -> le va BIEN
#   => no hay un grado "mejor" siempre: DEPENDE DE LOS DATOS, y se decide midiendo con datos que no vio.