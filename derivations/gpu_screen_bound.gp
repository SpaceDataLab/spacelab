/* The second engine for derivations/gpu_screen_bound.mac: the binary32 conjunction screen's bound at
   window 0 (Ф34.D-1), in exact rationals and by replaying the kernel's operations.

   1. The constants of the .mac file -- C = 7 2^-23 (1 + 2^-16), K = 15 2^-24 (1 + 2^-16),
      S3 = 1.73206 -- against HI and LO, the kernel's extreme factors under WGSL §15.7.4, decided in
      Q with the square roots squared away, and HI - 1 = 7u + O(u^2) as a power series.
   2. The bound by regime at D = 10 km, S3 ulp32(L) + C D, as exact fractions.
   3. On 2 000 random pairs per regime (cube half-sizes 7e6, 4.3e7 and 1e5 m, separations from
      1 m to 20 km, seed fixed) the binary64 states are rounded to binary32 by binary64.gp's f32;
      input rounding must move the separation by at most sqrt(3) ulp32(L). A pair whose two points
      round to one binary32 point is outside the kernel's domain (D' >= 2^-20 m) and is counted;
      on the others the kernel is replayed in exact rationals three ways: every step rounded to
      nearest (IEEE), and the two extremes WGSL allows -- each + - * rounded away from or towards
      zero, inverseSqrt moved 2 ULP and the division 2.5 ULP the same way. Each replay
      must lie within C D' of the inputs' exact separation D' and within S3 ulp32(L) + C D of the
      binary64 states' separation D; the worst ratios are printed.
   4. Rule 16: the relative bound alone, applied to binary64 states, is broken by input rounding;
      the round-to-nearest constant 3 2^-24 is exceeded by an allowed replay; the minimum lemma
      with c = 2 has a counterexample. Each prints `caught`.
   A broken check stops with an error.

       timeout 300 gp -q -f derivations/gpu_screen_bound.gp </dev/null                           */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = if (!ok, error("check broken: ", name));

u = 2^-23; u64 = 2^-53; h32 = 2^-24; w = 2^-50;
C = 7 * u * (1 + 2^-16);
K = 15 * h32 * (1 + 2^-16);
S3 = 173206 / 100000;

/* ---- 1. the constants ------------------------------------------------------------------------- */
/* HI^2 and LO^2 from the roundings, times the flush allowance (1 -+ 2^-80)^2 */
HI2 = (1 + u)^5 * (1 + 5 * u / 2)^2 / (1 - 2 * u)^2 * (1 + 2^-80)^2;
LO2 = (1 - u)^5 * (1 - 5 * u / 2)^2 / (1 + 2 * u)^2 * (1 - 2^-80)^2;
{
  my(s = (1 + x)^(5/2) * (1 + 5 * x / 2) / (1 - 2 * x) + O(x^3),
     t = (1 - x)^(5/2) * (1 - 5 * x / 2) / (1 + 2 * x) + O(x^3));
  check("HI is 1 + 7u to first order", polcoef(s, 1) == 7 && polcoef(t, 1) == -7);
  check("kernel above: HI <= 1 + C", HI2 <= (1 + C)^2);
  check("kernel below: LO >= 1 - C", LO2 >= (1 - C)^2);
  my(LR = (1 - 2^-51) * (1 - h32), HR = (1 + 2^-51) * (1 + h32));
  check("binary64 factor", (1 + u64)^7 <= (1 + 2^-51)^2 && (1 - u64)^7 >= (1 - 2^-51)^2);
  check("reference, gpu above", HI2 <= (LR * (1 + K * (1 - w)))^2);
  check("reference, gpu below", HR - K * (1 - w) * LR > 0 && LO2 >= (HR - K * (1 - w) * LR)^2);
  check("S3 above sqrt(3) HI", 3 * HI2 <= (S3 * (1 - w))^2);
  check("caller, gpu above", HI2 <= ((1 - 2^-51) * (1 + C * (1 - w)))^2);
  check("caller, gpu below", LO2 >= ((1 + 2^-51) - C * (1 - w) * (1 - 2^-51))^2);
  printf("ok constants: C = %.6e, K = %.6e, HI - 1 = %.6e, 1 - LO = %.6e, sqrt(3) HI = %.9f\n",
         C, K, sqrt(HI2) - 1, 1 - sqrt(LO2), sqrt(3 * HI2));
}

/* ---- 2. the bound by regime at 10 km, exact -------------------------------------------------- */
binade(a) = my(e = exponent(a)); if (a < 2^e, e - 1, e);   /* 2^e <= a < 2^(e+1), a > 0 */
ulp32(L) = 2^(binade(L) - 23);
{regimes = [["LEO, |x| < 2^23 m", 7 * 10^6, 875/1000], ["GEO, |x| < 2^26 m", 43 * 10^6, 694/100],
            ["cell, |x| < 2^17 m", 10^5, 219/10000]];}
{
  foreach (regimes, r,
    my(b = S3 * ulp32(r[2]) + C * 10^4);
    check(Str("bound within the quoted value, ", r[1]), b <= r[3]);
    printf("ok bound %s at D = 10 km: %s m = %.7f m (quoted %.4g m)\n", r[1], b, b, r[3]));
}

/* ---- 3. replays ----------------------------------------------------------------------------- */
/* WGSL's ULP(x): the least gap between floats a <= x <= b; at a power of two the gap below. */
wulp(x) = my(a = abs(x), e = binade(a)); if (a == 2^e, 2^(e - 24), 2^(e - 23));
nextup(y) = my(e = binade(y)); y + 2^(e - 23);                              /* y > 0 a binary32 */
nextdown(y) = my(e = binade(y)); if (y == 2^e, y - 2^(e - 24), y - 2^(e - 23));
ru(x) = my(y = f32(x)); if (y < x, nextup(y), y);                           /* x > 0 */
rd(x) = my(y = f32(x)); if (y > x, nextdown(y), y);
/* The kernel at window 0 on binary32 a, b. mode 0: round to nearest; +1 / -1: the largest / least
   output WGSL allows, |d_k| rounded away from / towards zero, squares and sums up / down,
   inverseSqrt 2 ULP down / up, the division 2.5 ULP up / down. sqrt of the sum is exact here. */
rnd(x, mode) = if (x == 0, 0, if (mode == 0, f32(x), if (mode > 0, ru(x), rd(x))));
kernel(a, b, mode) = {
  my(d, s, y, r, q);
  d = vector(3, k, rnd(abs(a[k] - b[k]), mode));
  s = 0;
  for (k = 1, 3, s = rnd(s + rnd(d[k]^2, mode), mode));
  y = 1 / sqrt(s);
  if (mode == 0,
    f32(sqrt(s)),
    r = if (mode > 0, ru(y - 2 * wulp(y)), rd(y + 2 * wulp(y)));
    q = 1 / r;
    if (mode > 0, rd(q + 5/2 * wulp(q)), ru(q - 5/2 * wulp(q))));
}
dist(a, b) = sqrt(sum(k = 1, 3, (a[k] - b[k])^2));
unif() = random(2^53) / 2^53;                                              /* exact, in [0, 1) */
wr2s = vector(#regimes);
{
  setrand(20261205);
  for (ri = 1, #regimes,
    my(r = regimes[ri], L = r[2], ul = ulp32(L), win = 0, wk = 0, wc = 0, wieee = 0, wr2 = 0, n = 2000,
       same = 0);
    for (i = 1, n,
      my(xa, off, xb, a, b, D, Dp, g);
      xa = vector(3, k, f64((2 * unif() - 1) * L));
      off = vector(3, k, 2 * unif() - 1);
      off = off * (10^(unif() * 4.3) / sqrt(norml2(off)));                  /* 1 m to 20 km */
      xb = vector(3, k, f64(max(-L, min(L, xa[k] + off[k]))));
      a = apply(f32, xa); b = apply(f32, xb);
      D = dist(xa, xb); Dp = dist(a, b);
      win = max(win, abs(Dp - D) / (sqrt(3) * ul));
      if (Dp < 2^-20, same++; next);                     /* outside the kernel's domain */
      foreach ([0, 1, -1], m,
        g = kernel(a, b, m);
        wk = max(wk, abs(g - Dp) / (C * Dp));
        wc = max(wc, abs(g - D) / (S3 * ul + C * D));
        if (m == 0, wieee = max(wieee, abs(g - Dp) / (C * Dp)));
        if (m != 0, wr2 = max(wr2, abs(g - Dp) / (3 * h32 * Dp)))));
    check(Str("input rounding within sqrt(3) ulp32(L), ", r[1]), win <= 1);
    check(Str("replays within C D', ", r[1]), wk <= 1);
    check(Str("replays within the caller's bound, ", r[1]), wc <= 1);
    printf("ok %s, %d pairs: input rounding %.3f of sqrt(3) ulp32(L); on the %d whose binary32 points differ, replays %.3f of C D' (IEEE %.3f) and %.3f of S3 ulp32(L) + C D\n",
           r[1], n, win, n - same, wk, wieee, wc);
    wr2s[ri] = wr2);
}

/* ---- 4. rule 16 ----------------------------------------------------------------------------- */
{
  my(xa = [10^6 + 3/10, 0, 0], xb = [10^6, 0, 0], a = apply(f32, xa), b = apply(f32, xb), D, Dp);
  D = dist(xa, xb); Dp = dist(a, b);
  check("input rounding breaks the relative bound alone", abs(Dp - D) > C * D);
  printf("ok caught: on binary64 states 0.3 m apart at 1e6 m, input rounding alone moves D by %.4f m, past C D = %.3e m\n",
         abs(Dp - D), C * D);
}
{
  my(r2 = vecmax(wr2s));
  check("an allowed replay exceeds round to nearest's 3 2^-24", r2 > 1);
  printf("ok caught: the WGSL extremes reach %.3f of the round-to-nearest term 3 2^-24 D'\n", r2);
}
{
  my(b = [1, 100], a = [1, -100], c2 = 2);
  check("the minimum lemma needs c < 1",
        abs(a[1] - b[1]) <= c2 * b[1] && abs(a[2] - b[2]) <= c2 * b[2]
        && abs(vecmin(a) - vecmin(b)) > c2 * vecmin(b));
  print("ok caught: with c = 2 the minima of a = (1, -100) and b = (1, 100) are 101 apart, past c min b = 2");
}
