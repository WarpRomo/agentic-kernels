"""Is this polynomial within 3e-7 of 2^f for f from -0.5 to 0.5?"""
bits = 32
error = 3e-7
inputs = {"f": ()}

def applies(f): return abs(f) <= 0.5
def before(f): return exp(f * 0.6931471805599453)
def after(f):
    p = 1.34003e-3
    p = p * f + 9.67589e-3
    p = p * f + 5.550328e-2
    p = p * f + 2.4022109e-1
    p = p * f + 6.9314721e-1
    return p * f + 1.0
