"""
spheres/_codec.py
=================

Codec de ángulos: convierte entre float64 (radianes) e int32 (punto fijo).

Convención
----------
Los ángulos del simulador pertenecen al intervalo (-π, π].
El entero n ∈ [-(2^31), 2^31 - 1] representa el ángulo:

    α = n · π / SCALE       donde SCALE = 2^31

- encode(α) = round(α · SCALE / π)  — truncado al rango int32
- decode(n) = n · π / SCALE

Resolución: π / 2^31 ≈ 1.46 × 10⁻⁹  rad  (≈ 0.084 mdeg)

Regla de desbordamiento
-----------------------
Si el resultado de round() cae fuera de [INT32_MIN, INT32_MAX], se hace
clip (saturación). En la práctica esto no ocurre si α ∈ [-π, π].

Nota sobre 0 (cero)
-------------------
encode(0.0) == 0  exactamente.  Los ángulos de entrelazamiento nulos
(== 0) no se almacenan en los diccionarios sparse.
"""

import numpy as np

# ─── Constantes ───────────────────────────────────────────────────────────────

SCALE: int = 1 << 31          # 2^31
INT32_MIN: int = -(1 << 31)   # −2 147 483 648
INT32_MAX: int = (1 << 31) - 1 #  2 147 483 647

_PI_OVER_SCALE: float = np.pi / SCALE   # constante de decodificación
_SCALE_OVER_PI: float = SCALE / np.pi   # constante de codificación


# ─── Funciones escalares ──────────────────────────────────────────────────────

def encode(alpha: float) -> np.int32:
    """
    Convierte un ángulo float64 (rad) a int32.

    La representación es circular: el rango lógico es (-π, π] pero se almacena
    como [-π, π) identificando π ≡ -π.  Esto garantiza que TANTO 0 COMO π
    tengan representación EXACTA:

        encode(0) = 0           →  decode(0)         = 0    exacto
        encode(π) = INT32_MIN   →  decode(INT32_MIN)  = -π ≡ π  exacto

    La correspondencia es la del desbordamiento natural de complemento a dos:
        round(π · SCALE/π) = round(SCALE) = SCALE = 2^31
    que en int32 es −2^31 = INT32_MIN.

    Cualquier α fuera de (-π, π] se envuelve igualmente al rango canónico.

    >>> encode(0.0)
    0
    >>> encode(np.pi) == INT32_MIN   # π exacto, igual que -π
    True
    >>> abs(decode(encode(np.pi/2)) - np.pi/2) < 1e-9
    True
    """
    n = int(round(float(alpha) * _SCALE_OVER_PI))
    # Envolver circularmente al rango [-SCALE, SCALE-1] = [INT32_MIN, INT32_MAX]
    # Esto hace que π → SCALE → -SCALE = INT32_MIN (mismo punto que -π en el círculo)
    # Envoltorio módulo 2^32 completo (no solo un periodo): un ángulo de varias
    # vueltas, como los que puede dar Newton-LM en extract_theta, cabe en int32.
    period = 2 * SCALE  # 2^32
    n = (n + SCALE) % period - SCALE
    return np.int32(n)


def decode(n) -> float:
    """
    Convierte un entero (int, np.int32, np.int64) a ángulo float64 (rad).

    La conversión se hace con int() explícito para evitar overflow de np.int32
    cuando se multiplica por _PI_OVER_SCALE.
    """
    return int(n) * _PI_OVER_SCALE


# ─── Funciones vectoriales ────────────────────────────────────────────────────

def encode_arr(alphas) -> np.ndarray:
    """
    Convierte un array de ángulos float64 a int32.

    Usa envoltorio circular igual que encode() escalar para garantizar que
    0 y π tengan representación exacta.
    """
    arr = np.asarray(alphas, dtype=np.float64)
    raw = np.round(arr * _SCALE_OVER_PI).astype(np.int64)  # int64 para aritmética segura
    period = 2 * SCALE  # 2^32
    # Envolver al rango [-SCALE, SCALE-1], módulo 2^32 completo
    raw = (raw + SCALE) % period - SCALE
    return raw.astype(np.int32)


def decode_arr(ns) -> np.ndarray:
    """
    Convierte un array de int32 a ángulos float64.
    """
    return np.asarray(ns, dtype=np.int64).astype(np.float64) * _PI_OVER_SCALE


# ─── Aritmética de ángulos en enteros ────────────────────────────────────────

def angle_sum_int(*ns) -> int:
    """
    Suma N enteros codificados SIN desbordamiento (usa int de Python).

    Retorna un int de Python (no int32), listo para pasarse a decode()
    antes de evaluar funciones trigonométricas.

    Ejemplo:
        s = angle_sum_int(theta_base, theta_ent1, theta_ent2)
        val = np.cos(decode(s))
    """
    return sum(int(n) for n in ns)
