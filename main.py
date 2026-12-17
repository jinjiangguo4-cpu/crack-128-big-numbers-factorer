"""Factor up to 128 integers below 2^62 into primes, fast in pure Python.

Reads the single case file in /input (MAKEFUN_INPUT_DIR when the local
grader sets it) and writes one line of prime factors (non-decreasing,
space separated) per input integer to the matching file in /output
(MAKEFUN_OUTPUT_DIR likewise).

Method, per remaining cofactor:
  1. Trial division by every prime below 1000 in one gcd against their
     primorial, extracting the small factors that are present.
  2. A perfect-square check (prime squares would otherwise be the
     slowest Pollard rho cases).
  3. Baillie-PSW primality (strong Miller-Rabin base 2 plus a strong
     Lucas test), which is exact below 2^64.
  4. Pollard's rho with Brent's cycle search and batched gcd, with
     Pollard's p-1 method interleaved: after 1024 rho steps without a
     factor, p-1 with smoothness bound 2000 is tried (built-in modular
     exponentiation); if rho is still running after 8192 steps, so the
     smallest factor is probably large, p-1 is extended to bound
     10000. Either way the rho search then resumes where it left off.
"""

from math import gcd, isqrt, prod
from os import environ, listdir


def sieve(limit):
    """All primes up to limit, by a bytearray sieve of Eratosthenes."""
    flags = bytearray(b"\x01") * (limit + 1)
    flags[0] = flags[1] = 0
    for i in range(2, isqrt(limit) + 1):
        if flags[i]:
            flags[i * i :: i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i in range(2, limit + 1) if flags[i]]


SMALL_PRIMES = sieve(997)
PRIMORIAL = prod(SMALL_PRIMES)
# Chunk primorials let extraction skip prime ranges that do not divide
# the gcd found against the full primorial.
CHUNKS = [
    (prod(SMALL_PRIMES[i : i + 16]), SMALL_PRIMES[i : i + 16])
    for i in range(0, len(SMALL_PRIMES), 16)
]

# Pollard p-1 stage exponents, built lazily on first use: the exponent
# for bound 2000, then the extra factor that extends it to bound 10000.
_PM1_STAGES = None


def pm1_stages():
    global _PM1_STAGES
    if _PM1_STAGES is None:
        primes = sieve(10000)

        def lcm_exponent(bound):
            powers = []
            for p in primes:
                if p > bound:
                    break
                q = p
                while q * p <= bound:
                    q *= p
                powers.append(q)
            return prod(powers)

        first = lcm_exponent(2000)
        _PM1_STAGES = (first, lcm_exponent(10000) // first)
    return _PM1_STAGES


def jacobi(a, n):
    """Jacobi symbol (a / n) for odd positive n."""
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def strong_lucas(n):
    """Strong Lucas probable-prime test, Selfridge parameters.

    Assumes n is odd, composite-or-prime, not a perfect square and free
    of small factors (the caller guarantees all of that).
    """
    # D = 5, -7, 9, -11, 13, ... : first with Jacobi(D, n) == -1.
    d_param = 5
    while jacobi(d_param, n) != -1:
        if gcd(n, abs(d_param)) > 1:
            return False
        d_param = -(d_param + 2) if d_param > 0 else -(d_param - 2)
    q_param = (1 - d_param) // 4

    # n + 1 = d * 2^s with d odd; build U_d, V_d, Q^d by doubling.
    d = n + 1
    s = (d & -d).bit_length() - 1
    d >>= s
    u, v, qk = 1, 1, q_param % n  # U_1, V_1 (P = 1), Q^1
    for bit in bin(d)[3:]:
        u = u * v % n
        v = (v * v - 2 * qk) % n
        qk = qk * qk % n
        if bit == "1":
            # Advance one index: U' = (U + V) / 2, V' = (D*U + V) / 2.
            u, v = u + v, d_param * u + v
            if u & 1:
                u += n
            if v & 1:
                v += n
            u = (u // 2) % n
            v = (v // 2) % n
            qk = qk * q_param % n
    if u == 0 or v == 0:
        return True
    for _ in range(s - 1):
        v = (v * v - 2 * qk) % n
        qk = qk * qk % n
        if v == 0:
            return True
    return False


def is_prime(n):
    """Baillie-PSW: exact for n < 2^64. Caller removed small factors,
    squares, and n below 1009^2, so n is odd and > 10^6 here."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    x = pow(2, d, n)
    if x != 1 and x != n - 1:
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return strong_lucas(n)


def find_factor(n):
    """A nontrivial factor of composite n (no factor below 1000)."""
    c = 1
    steps = 0
    pm1_stage = 0
    pm1_a = 2
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                step = 128 if r - k > 128 else r - k
                for _ in range(step):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += step
                steps += step
                if g == 1 and pm1_stage < 2 and steps >= (
                    1024 if pm1_stage == 0 else 8192
                ):
                    # Interleaved p-1 stage; rho resumes afterwards.
                    exponent = pm1_stages()[pm1_stage]
                    pm1_stage += 1
                    pm1_a = pow(pm1_a, exponent, n)
                    g = gcd(pm1_a - 1, n)
                    if 1 < g < n:
                        return g
                    if g == n:
                        pm1_stage = 2  # both factors smooth: no retry
                    g = 1
            r *= 2
        if g == n:
            # The batch overshot: replay it one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g < n:
            return g
        c += 1  # unlucky polynomial: restart with the next constant


def factorize(n):
    """Prime factors of n in non-decreasing order, with multiplicity."""
    factors = []
    stack = [n]
    while stack:
        n = stack.pop()
        if n == 1:
            continue
        g = gcd(n, PRIMORIAL)
        if g > 1:
            for chunk_product, chunk_primes in CHUNKS:
                if gcd(g, chunk_product) > 1:
                    for p in chunk_primes:
                        while n % p == 0:
                            factors.append(p)
                            n //= p
            if n == 1:
                continue
        if n < 1018081:  # 1009^2: no factor <= 997 means prime
            factors.append(n)
            continue
        root = isqrt(n)
        if root * root == n:
            stack.append(root)
            stack.append(root)
            continue
        if is_prime(n):
            factors.append(n)
            continue
        d = find_factor(n)
        stack.append(d)
        stack.append(n // d)
    factors.sort()
    return factors


def main():
    input_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = listdir(input_dir)[0]
    with open(input_dir + "/" + name, "rb") as handle:
        tokens = handle.read().split()
    count = int(tokens[0])
    cache = {}
    lines = []
    for token in tokens[1 : 1 + count]:
        value = int(token)
        line = cache.get(value)
        if line is None:
            line = " ".join(map(str, factorize(value)))
            cache[value] = line
        lines.append(line)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(output_dir + "/" + out_name, "w") as handle:
        handle.write("\n".join(lines) + "\n")


main()
