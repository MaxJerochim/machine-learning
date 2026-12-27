"""
Sobreajuste 2: medir el error con NUMEROS (MSE) en dos lugares y compararlos.
    - error de entrenamiento: con los gusanos que el modelo VIO
    - error con el gusano nuevo: con el que NO vio

Lo unico nuevo respecto de sobreajuste_1.py son las cuentas de error.
"""
import numpy as np

# Los 3 gusanos con los que entrenamos
dias  = np.array([1, 2, 3])
largo = np.array([0.35, 0.45, 0.75])

# El gusano escondido (no se usa para entrenar)
dia_nuevo   = 4
largo_nuevo = 0.88

# Entrenar (igual que en sobreajuste_1.py)
recta    = np.polyfit(dias, largo, 1)    # [0.2   0.117]
parabola = np.polyfit(dias, largo, 2)    # [0.1  -0.2   0.45]

# ---------------- RECTA ----------------
# Predicciones de los 3 gusanos que vio (polyval acepta varios dias de una)
pred_entrenamiento = np.polyval(recta, dias)                       # [0.317  0.517  0.717]
error_entrenamiento = np.mean((largo - pred_entrenamiento) ** 2)   # MSE: promedio de los errores al cuadrado
print("RECTA    error entrenamiento:", round(error_entrenamiento, 5))   # 0.00222 -> le erra un poquito a los que vio

pred_nuevo = np.polyval(recta, dia_nuevo)                          # 0.917
error_nuevo = (largo_nuevo - pred_nuevo) ** 2                      # un solo gusano: su error al cuadrado
print("RECTA    error gusano nuevo:  ", round(error_nuevo, 5))          # 0.00134 -> parecido: APRENDIO la tendencia

# ---------------- PARABOLA ----------------
pred_entrenamiento = np.polyval(parabola, dias)                    # [0.35  0.45  0.75] -> exactos
error_entrenamiento = np.mean((largo - pred_entrenamiento) ** 2)
print("PARABOLA error entrenamiento:", round(error_entrenamiento, 5))   # 0.0 -> perfecta con los que vio

pred_nuevo = np.polyval(parabola, dia_nuevo)                       # 1.25
error_nuevo = (largo_nuevo - pred_nuevo) ** 2
print("PARABOLA error gusano nuevo:  ", round(error_nuevo, 5))          # 0.1369 -> 100 veces peor: MEMORIZO

# Conclusion:
#   - Recta:    errores bajos y PARECIDOS en los dos lugares          -> buen ajuste
#   - Parabola: error 0 con los que vio, MUY alto con el nuevo        -> SOBREAJUSTE