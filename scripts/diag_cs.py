import math
import random

random.seed(23)
s = 0.01
sigma_d = 0.03
n = 240
z = math.log(1.0 + s / 2.0)

highs = []
lows = []
lp = 4.6
for _ in range(n):
    hi = lp
    lo = lp
    for _ in range(100):
        lp += sigma_d / 10.0 * random.gauss(0, 1)
        hi = max(hi, lp)
        lo = min(lo, lp)
    highs.append(math.exp(hi + z))
    lows.append(math.exp(lo - z))

r = [math.log(highs[t] / lows[t]) for t in range(n)]
rbar = sum(r) / n

d_sum = 0.0
pairs = 0
r1_sq = 0.0
r12_sq = 0.0
for t in range(n - 1):
    h12 = max(highs[t], highs[t + 1])
    l12 = min(lows[t], lows[t + 1])
    r12 = math.log(h12 / l12)
    d_sum += r[t] ** 2 + r[t + 1] ** 2 - r12 ** 2
    r1_sq += r[t] ** 2
    r12_sq += r12 ** 2
    pairs += 1

d = d_sum / pairs
print(f"rbar={rbar:.6f} (theory {1.5958*0.03 + 2*z:.6f})")
print(f"mean R1^2={r1_sq/pairs:.6f} (theory {4*math.log(2)*0.0009 + 4*z*1.5958*0.03 + 4*z*z:.6f})")
print(f"mean R12^2={r12_sq/pairs:.6f}")
print(f"D={d:.8f} (theory {4*z*(2-math.sqrt(2))*1.5958*0.03 + 4*z*z:.8f})")

disc = 2 * rbar * rbar - d
zz = (math.sqrt(2) * rbar - math.sqrt(disc)) / (2 * (math.sqrt(2) - 1))
print(f"z_est={zz:.6f} (true {z:.6f})  S_est={2*(math.exp(zz)-1):.6f} (true {s})")
