"""
Sesgo y varianza en codigo, con recta y parabola.

Solo usamos lo que ya conocemos: np.polyfit (entrenar) y np.polyval (predecir).
La prueba es siempre la misma: entrenar, predecir el gusano del dia 4 (que el modelo NO vio)
y despues CAMBIAR UN POQUITO un dato para ver cuanto se mueve la prediccion.
"""
import numpy as np

# =====================================================================
# 1. VARIANZA: gusanos que crecen en LINEA RECTA. El dia 4 mide 0.88 de verdad.
# =====================================================================
print("1. VARIANZA (gusanos en linea recta, el dia 4 mide 0.88)")

dias = np.array([1, 2, 3])
largo_a = np.array([0.35, 0.45, 0.75])    # datos originales
largo_b = np.array([0.35, 0.50, 0.75])    # el MISMO, pero el dia 2 medido un poquito distinto (+0.05)

for grado, nombre in [(1, "recta"), (2, "parabola")]:
    pred_a = np.polyval(np.polyfit(dias, largo_a, grado), 4)    # predice el dia 4 con los datos originales
    pred_b = np.polyval(np.polyfit(dias, largo_b, grado), 4)    # predice el dia 4 con el dia 2 cambiado
    print(f"  {nombre}: predice {pred_a:.3f} -> {pred_b:.3f}   (se movio {abs(pred_b - pred_a):.3f})")

# Te tiene que dar:
#   recta   : predice 0.917 -> 0.933   (se movio 0.017)   <- casi nada: VARIANZA BAJA
#   parabola: predice 1.250 -> 1.100   (se movio 0.150)   <- 10 veces mas: VARIANZA ALTA
# La parabola obedece a cada punto: si uno se mueve, ella cambia mucho.
# La recta promedia todos: si uno se mueve, ella cambia poco.


# =====================================================================
# 2. SESGO: gusanos que crecen y FRENAN. El dia 4 mide 0.83 de verdad.
# =====================================================================
print("\n2. SESGO (gusanos que crecen y frenan, el dia 4 mide 0.83)")

dias = np.array([1, 2, 3, 5, 6])
largo_a = np.array([0.30, 0.55, 0.72, 0.89, 0.92])   # datos originales (los de sobreajuste_3.py)
largo_b = np.array([0.30, 0.60, 0.72, 0.89, 0.92])   # el dia 2 medido un poquito distinto (+0.05)

for grado, nombre in [(1, "recta"), (2, "parabola")]:
    pred_a = np.polyval(np.polyfit(dias, largo_a, grado), 4)
    pred_b = np.polyval(np.polyfit(dias, largo_b, grado), 4)
    print(f"  {nombre}: predice {pred_a:.3f} -> {pred_b:.3f}   (real: 0.83)")

# Te tiene que dar:
#   recta   : predice 0.747 -> 0.755   (real: 0.83)   <- estable, pero SIEMPRE corta: SESGO ALTO -> PREDICE DE MENOS
#   parabola: predice 0.839 -> 0.852   (real: 0.83)   <- estable Y cerca: bien
# La recta no se puede curvar: aunque cambies los datos, siempre se equivoca para el mismo lado.