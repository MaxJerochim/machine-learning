import numpy as np


def composicion(secuencia):
    """Convierte una secuencia en un vector (A, C, G, T) contando cada base."""
    na = secuencia.count("A")
    nc = secuencia.count("C")
    ng = secuencia.count("G")
    nt = secuencia.count("T")
    s = np.array([na, nc, ng, nt])
    return s


def similitud(x, y):
    """Similitud coseno entre dos vectores."""
    return x @ y / (np.linalg.norm(x) * np.linalg.norm(y))

secuencias = {
    "s1": "ACGTAC",
    "s2": "AAACCC",
    "s3": "GGGTTT",
    "s4": "ACGTACGTACGT",
    "s5": "TGCATG",
}

for nombre1, seq1 in secuencias.items():
    for nombre2, seq2 in secuencias.items():
        if nombre1 < nombre2:          # así cada par aparece una sola vez
            v1 = composicion(seq1)
            v2 = composicion(seq2)
            print(f"{nombre1} vs {nombre2}: {similitud(v1, v2):.2f}")
