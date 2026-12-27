"""
Regularizacion 1: Ridge, el "freno" para que el modelo no memorice.

Mismos 3 gusanos de sobreajuste_1.py y la misma parabola (columnas: dias y dias^2).
Entrenamos con DESCENSO POR GRADIENTE (como en la sesion 3 y 5), pero con UNA cosa nueva:
    error total = MSE + lam * (w1^2 + w2^2)
                        └──── castigo: si las w son grandes, el error total sube ────┘
lam ("lambda") dice cuanto castigamos. lam = 0 es el entrenamiento de siempre.
"""
import numpy as np

# Los 3 gusanos (igual que siempre) y el escondido
dias  = np.array([1, 2, 3.0])
largo = np.array([0.35, 0.45, 0.75])
dia_nuevo, largo_nuevo = 4, 0.88

# Parabola: dos columnas, dias y dias al cuadrado (como el ejemplo con descenso por gradiente)
X = np.column_stack([dias, dias ** 2])
n = len(dias)

print("lam   |  w1 (dias)  w2 (dias^2)    b    | error entren. | predice dia 4 | error dia 4")
for lam in [0, 0.01, 0.1]:
    w = np.zeros(2)
    b = 0.0
    eta = 0.02

    for epoca in range(100000):
        error = largo - (X @ w + b)                       # real - prediccion con las perillas actuales
        # brujula del error (una por perilla)  +  brujula del castigo (lam * w^2 -> 2 * lam * w)
        deriv_w = -2 * X.T @ error / n + 2 * lam * w
        deriv_b = -2 * np.mean(error)                     # a la b no se la castiga
        w = w - eta * deriv_w
        b = b - eta * deriv_b

    error_entren = np.mean((largo - (X @ w + b)) ** 2)
    pred_nuevo = w[0] * dia_nuevo + w[1] * dia_nuevo ** 2 + b
    error_nuevo = (largo_nuevo - pred_nuevo) ** 2
    print(f"{lam:<5} | {w[0]:9.4f}  {w[1]:9.4f}  {b:7.4f} |    {error_entren:.5f}    |     {pred_nuevo:.3f}     |   {error_nuevo:.5f}")

# Te tiene que dar:
# lam   |  w1 (dias)  w2 (dias^2)    b    | error entren. | predice dia 4 | error dia 4
# 0     |   -0.2000     0.1000   0.4500 |    0.00000    |     1.250     |   0.13690   <- sin freno: memoriza
# 0.01  |   -0.1073     0.0772   0.3708 |    0.00012    |     1.177     |   0.08837
# 0.1   |   -0.0124     0.0536   0.2915 |    0.00048    |     1.099     |   0.04794   <- con freno: predice mejor
#
# Que paso:
#   - Con mas lam, las w se achican (sobre todo w2, la que curva la parabola).
#   - El error de entrenamiento SUBE un poquito (ya no pasa exacto por los 3 puntos)...
#   - ...pero el error con el gusano nuevo BAJA casi a la tercera parte. Memoriza menos.