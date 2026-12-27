"""
Sobreajuste 4: elegir el grado AUTOMATICAMENTE, como se hace en la vida real.

Lo nuevo respecto de los archivos 1 a 3:
  1. Mas gusanos (20), con un poco de ruido.
  2. Separarlos en 3 grupos: ENTRENAMIENTO, VALIDACION y PRUEBA.
  3. Probar varios grados con un for y quedarnos con el de MENOR error de validacion.
  4. Mirar la PRUEBA una sola vez, al final.
"""
import numpy as np

# ---------------- 1. Los datos ----------------
# 20 gusanos que en la realidad crecen en LINEA RECTA (0.18 por dia, arrancan en 0.13),
# mas un poco de ruido (errores de medicion, azar). El modelo no sabe que es una recta.
rng = np.random.default_rng(7)                         # generador de numeros al azar (7 = siempre los mismos)
dias = rng.uniform(0.5, 8, 20)                         # 20 dias al azar entre 0.5 y 8
largo = 0.18 * dias + 0.13 + rng.normal(0, 0.08, 20)   # recta + ruido

# ---------------- 2. Separar en 3 grupos ----------------
orden = rng.permutation(20)      # los numeros 0..19 mezclados al azar, ej: [13, 4, 17, 0, ...]
ent = orden[:10]                 # los primeros 10 -> ENTRENAMIENTO (para aprender las perillas)
val = orden[10:15]               # los 5 siguientes -> VALIDACION (para elegir el grado)
pru = orden[15:]                 # los ultimos 5   -> PRUEBA (nota final, se mira UNA vez)

# dias[ent] = los dias de los gusanos de entrenamiento, largo[ent] = sus largos (y asi con val y pru)
print("gusanos de entrenamiento:", len(ent), "| validacion:", len(val), "| prueba:", len(pru))

# ---------------- 3. Probar varios grados ----------------
mejor_grado = None
mejor_error_val = None

print("\ngrado | error entrenamiento | error validacion")
for grado in [1, 2, 4, 9]:
    # entrenar SOLO con los de entrenamiento
    perillas = np.polyfit(dias[ent], largo[ent], grado)

    # error con los que VIO (como en sobreajuste_2.py)
    error_ent = np.mean((largo[ent] - np.polyval(perillas, dias[ent])) ** 2)

    # error con los de VALIDACION (los que NO vio)
    error_val = np.mean((largo[val] - np.polyval(perillas, dias[val])) ** 2)

    print(f"  {grado}   |      {error_ent:.5f}        |     {error_val:.5f}")

    # quedarse con el de MENOR error de validacion
    if mejor_error_val is None or error_val < mejor_error_val:
        mejor_grado = grado
        mejor_error_val = error_val

print("\nEl mejor grado (menor error de VALIDACION) es:", mejor_grado)

# ---------------- 4. La nota final: PRUEBA, una sola vez ----------------
perillas = np.polyfit(dias[ent], largo[ent], mejor_grado)
error_prueba = np.mean((largo[pru] - np.polyval(perillas, dias[pru])) ** 2)
print("Error en PRUEBA del grado", mejor_grado, ":", round(error_prueba, 5), " <- lo que esperamos con gusanos nuevos")