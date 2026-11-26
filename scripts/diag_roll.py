import random
random.seed(22)
rho = 0.6
s = 0.8
n = 40000
q = 1
obs = []
lps = 0.0
for _ in range(n):
    lps += random.gauss(0, 1)
    if random.random() < (1 - rho) / 2:
        q = -q
    obs.append(lps + s / 2 * q)
rets = [obs[i] - obs[i - 1] for i in range(1, n)]
m = sum(rets) / len(rets)
c1 = sum((rets[i] - m) * (rets[i - 1] - m) for i in range(1, len(rets))) / (len(rets) - 1)
c2 = sum((rets[i] - m) * (rets[i - 2] - m) for i in range(2, len(rets))) / (len(rets) - 1)
r = c2 / c1
disc = max(0.0, 1 - 4 * r)
rho_hat = 0.5 * (1 - disc ** 0.5) if r > 0 else 0.0
spread = 2 * (-c1 / (1 - rho_hat)) ** 0.5 if c1 < 0 else 0.0
print(f"c1={c1:.6f} c2={c2:.6f} ratio={r:.4f} rho_hat={rho_hat:.4f} spread={spread:.4f} true={s}")
