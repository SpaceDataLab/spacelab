/* Second engine for derivations/sdtm_lyman_excess.mac: the Lyman-alpha excess on a synthetic daily series at
   60 digits, the 81-day means summed day by day. Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_lyman_excess.gp </dev/null                                     */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*max(1, abs(b));

/* Day 1 is the row's day, day 2 the day before; 81 days of a 27-day rotation with a flare on day 2. */
x = vector(81, k, 140 + 35*sin(2*Pi*k/27) + if (k == 2, 60, 0));
mean81(v) = sum(k = 1, 81, v[k])/81;
feff(L, Fb) = Fb*L[2]/mean81(L);
{
  my(M81 = mean81(x), k = 0.0063/140, lam = 1e3);
  check("1 a proportional proxy gives back F", near(feff(k*x, M81), x[2], 1e-55));
  my(L = vector(81, j, 0.006 + 0.0004*cos(2*Pi*j/27 + 1/3)), Fb = 131.7);
  check("2 the composite's units do not enter", near(feff(lam*L, Fb), feff(L, Fb), 1e-55));
  check("3 the excess", near((feff(L, Fb) - Fb)/100, Fb*(L[2]/mean81(L) - 1)/100, 1e-55));
  my(Lc = vector(81, j, 0.0071));
  check("4 a day at its own mean has no excess", near(feff(Lc, Fb), Fb, 1e-55));
}
