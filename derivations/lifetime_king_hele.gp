/* Second engine for derivations/lifetime_king_hele.mac, at 60 digits, and the fixtures the tests of
   crates/spacelab-propagation/src/lifetime_screening.rs read.

   1. King-Hele's averaged rates (besseli) beside the exact orbit averages (intnum over the eccentric
      anomaly of the drag rates themselves, not of the series), at seven (a, e, H) points from the
      circle to e = 0.2 and c = ae/H from 0 to 320. Each truncation error must sit inside its bound,
      K_a e^3 for da/dt and 2 K_e e^2 for de/dt relative to the King-Hele rate, with the shipped
      K_a = 1.2118 and K_e = 0.5932; an `error` stops the run otherwise, and also when K_a/2 or
      K_e/20 (the planted defects) would pass at every point. Printed rows are
      (a, e, H, da_KH, de_KH, da_exact, de_exact) for `KING_HELE_POINTS`, e as the decimal literal
      whose nearest double the row uses.
   2. The circular decay through the static exponential atmosphere of lifetime_exponential_decay.gp,
      by its erfi closed form, at the thresholds `CIRCULAR_EPOCHS` holds the semi-analytic decay to.
   3. A toy solar cycle: the same circular orbit under rho0 (1 + A sin(2 pi t/P)), A = 1/2, P = 11 d,
      started at eight epochs t0 = j P/8. The decay separates, so the lifetime T(t0) solves
          T + (A P/(2 pi)) (cos(2 pi t0/P) - cos(2 pi (t0 + T)/P)) = T_static,
      T_static the erfi lifetime to 120 km; solved by bracketing. Rows are (t0, T) for `TOY_CYCLE`.
   Every input is the double the Rust test builds (binary64.gp).

       timeout 300 gp -q -f derivations/lifetime_king_hele.gp </dev/null                           */

default(realprecision, 60);
default(path, "derivations:."); read("binary64.gp"); dbl = f64;

mu = 398600441500000;
rho_p = dbl(1 / 10^11);
B = dbl(dbl(22 / 10) * dbl(2 / 100));
Ka = 12118 / 10000; Ke = 5932 / 10000;
if (Ka <= 75 * sqrt(6) - 365/2 || Ke <= (125 * sqrt(6) - 305) / 2, error("a shipped K is not an upper bound"));

kh(a, e, H) = {
  my(c = a * e / H, I = vector(4, n, besseli(n - 1, c)), s = exp(-c));
  [-B * sqrt(mu * a) * rho_p * s * (I[1] + 2 * e * I[2] + 3/4 * e^2 * (I[1] + I[3])),
   -B * sqrt(mu / a) * rho_p * s * (1 - e^2) * (I[2] + e/2 * (I[1] + I[3]) + e^2/8 * (3 * I[2] + I[4]))];
}
exact(a, e, H) = {
  my(c = a * e / H, s = exp(-c),
     ga = x -> (1 + x)^2 / sqrt(1 - x^2), ge = x -> (1 + x) / sqrt(1 - x^2),
     A = intnum(E = 0, 2 * Pi, exp(c * cos(E)) * ga(e * cos(E))) / (2 * Pi),
     D = intnum(E = 0, 2 * Pi, exp(c * cos(E)) * cos(E) * ge(e * cos(E))) / (2 * Pi));
  [-B * sqrt(mu * a) * rho_p * s * A, -B * sqrt(mu / a) * rho_p * s * (1 - e^2) * D];
}

{
  points = [[6700000, "0.0", 0, 50000], [6700000, "0.001", 1/1000, 50000], [6750000, "0.01", 1/100, 50000],
            [6800000, "0.05", 5/100, 40000], [6950000, "0.1", 1/10, 40000], [7000000, "0.2", 2/10, 60000],
            [8000000, "0.2", 2/10, 5000]];
}
/* A Rust literal: no space before the exponent, and the quadrature's 1e-86 for a zero rate as 0.0. */
lit(x) = if (abs(x) < 10^-80, "0.0", strjoin(strsplit(Strprintf("%.24e", x), " "), ""));
worst_a = 0; worst_e = 0; planted_a = 0; planted_e = 0;
{
  foreach (points, p,
    my(a = p[1], e = dbl(p[3]), H = p[4], k = kh(a, e, H), x = exact(a, e, H),
       ra = abs(x[1] - k[1]) / abs(k[1]), re = if (e == 0, abs(x[2] - k[2]), abs(x[2] - k[2]) / abs(k[2])),
       ba = Ka * e^3, be = 2 * Ke * e^2);
    if (e == 0 && (k[2] != 0 || abs(x[2]) > 10^-50), error("the circle has an eccentricity rate"));
    if (ra > max(ba, 10^-50) || (e > 0 && re > be), error("FAIL truncation outside its bound at ", p));
    if (e > 0, worst_a = max(worst_a, ra / ba); worst_e = max(worst_e, re / be);
      planted_a += ra > ba / 2; planted_e += re > be / 20);
    printf("point: (%d.0, %s, %d.0, %s, %s, %s, %s),\n", a, p[2], H, lit(k[1]), lit(k[2]), lit(x[1]), lit(x[2])));
}
printf("truncation over its bound, worst: da %.3g, de %.3g\n", worst_a, worst_e);
/* Rule 16: the bound check catches bounds that are too tight -- K_a halved, K_e a twentieth. */
if (planted_a == 0 || planted_e == 0, error("FAIL a planted tight bound was not refuted"));
printf("planted: K_a/2 refuted at %d points, K_e/20 at %d\n", planted_a, planted_e);

/* 2. The circular decay. */
Re = dbl(637813646 / 100);
rho0 = dbl(2 / 10^11);
H0 = 60000;
r0 = dbl(Re + 400000);
a0 = r0;
erfi(x) = real(-I * (1 - erfc(I * x)));
K = sqrt(Pi * H0) * exp(-r0 / H0) / (rho0 * B * sqrt(mu));
t_closed(a) = K * (erfi(sqrt(a0 / H0)) - erfi(sqrt(a / H0)));
{
  foreach ([350000, 300000, 250000, 200000, 150000, 120000], alt,
    printf("circular: (%d.0, %.25g),\n", alt, t_closed(dbl(Re + alt))));
}

/* 3. The toy cycle. */
P = 11 * 86400; Amp = 1/2;
T_static = t_closed(dbl(Re + 120000));
used(t0, T) = T + Amp * P / (2 * Pi) * (cos(2 * Pi * t0 / P) - cos(2 * Pi * (t0 + T) / P));
{
  for (j = 0, 7,
    my(t0 = j * P / 8, T = solve(T = T_static / (1 + Amp) / 2, 2 * T_static / (1 - Amp), used(t0, T) - T_static));
    if (abs(used(t0, T) - T_static) > 10^-40 * T_static, error("FAIL the toy-cycle lifetime does not solve its equation"));
    printf("cycle: (%d.0, %.25g),\n", t0, T));
}
