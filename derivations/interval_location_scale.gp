/* Second engine for derivations/interval_location_scale.mac (plans/18 Ф23.AG, docs/verification.md §10.67), at
   60 digits by another route: q as the root of Phi(q) = 0.95, the coverage C(m, k) through erfc, the readings
   of I7 by solve(), and the threshold's coverage. Then the quantiles tools/interval-location-scale.py takes
   from scipy, recomputed here for its test: chi-square's from the regularised incomplete gamma, Student's t
   from the quadrature of its density. Prints `PASS` lines and the quantiles; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/interval_location_scale.gp </dev/null                              */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
Phi(t) = erfc(-t/sqrt(2))/2;
q = solve(x = 1, 2, Phi(x) - 95/100);
C(m, k) = Phi((q - m)/k) - Phi((-q - m)/k);

check("q is the f64 the generator ships, 1.6448536269514727", f64(q) == f64(1.6448536269514727));
check("4 C(0, 1) = 0.9, within 1e-55", abs(C(0, 1) - 9/10) < 1e-55);
check("4 q agrees with Maxima's 45 digits", abs(q - 1.64485362695147271486384890799163213608319574) < 1e-44);
{
  my(r = [[0.822, 1.22, 0.68, "82.2 % is k = 1.22 or |m| = 0.68"], [0.782, 1.34, 0.84, "78.2 % is k = 1.34 or |m| = 0.84"]]);
  for (i = 1, #r,
    my(k = solve(x = 1, 2, C(0, x) - r[i][1]), m = solve(x = 0, 3/2, C(x, 1) - r[i][1]));
    check(Str("5 ", r[i][4]),
      round(100*k) == round(100*r[i][2]) && round(100*m) == round(100*r[i][3])));
  check("5 0.996 is k = 0.57", round(100*solve(x = 3/10, 1, C(0, x) - 0.996)) == 57);
}
{
  my(c = C(q*sqrt(1/4), sqrt(3/4)));
  check("6 at rho = 1/4 the 90th-percentile satellite's coverage is Phi(q/sqrt 3) - Phi(-sqrt(3) q)",
    abs(c - (Phi(q/sqrt(3)) - Phi(-sqrt(3)*q))) < 1e-55);
  check("6 and equals Maxima's pinned 0.826663586565499030521781726718277880557827657",
    abs(c - 0.826663586565499030521781726718277880557827657) < 1e-44);
  printf("threshold coverage %.30g\n", c);
}
/* rho = tau^2/(tau^2 + w) at a grid, against the threshold's inversion tau^2 = w/3. */
check("6 rho(w/3, w) = 1/4 for w in 0.1..2", vecmax(vector(20, i, abs((i/10/3)/(i/10/3 + i/10) - 1/4))) < 1e-55);

/* Chi-square quantiles: the root of P(k/2, x/2) = p. */
chi2q(k, p) = solve(x = 10^-30, 20*k + 200, 1 - incgam(k/2, x/2)/gamma(k/2) - p);
{
  foreach([4, 5, 6, 7], k,
    my(lo = chi2q(k, 0.025), hi = chi2q(k, 0.975));
    check(Str("chi2 ", k, " quantiles are roots"),
      abs(1 - incgam(k/2, lo/2)/gamma(k/2) - 0.025) < 1e-50 && abs(1 - incgam(k/2, hi/2)/gamma(k/2) - 0.975) < 1e-50);
    printf("chi2 df %d: 0.025 %.25g, 0.975 %.25g\n", k, lo, hi));
}
/* Student's t: F(x) = 1/2 + int_0^x f; the 0.95 quantile at real nu. */
tdens(t, nu) = gamma((nu + 1)/2)/(sqrt(nu*Pi)*gamma(nu/2))*(1 + t^2/nu)^(-(nu + 1)/2);
tq(nu, p) = solve(x = 0, 20, 1/2 + intnum(t = 0, x, tdens(t, nu)) - p);
{
  foreach([3, 4, 5, 13/2, 10, 30, 1000], nu,
    my(x = tq(nu, 0.95));
    printf("t nu %s: 0.95 %.25g\n", nu, x));
  check("t's 0.95 quantile tends to q", abs(tq(10^8, 0.95) - q) < 1e-7);
  check("t at nu = 1 is tan(0.45 pi)", abs(tq(1, 0.95) - tan(0.45*Pi)) < 1e-40);
}
