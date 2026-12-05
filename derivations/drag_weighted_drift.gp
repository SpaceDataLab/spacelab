/* Second engine for derivations/drag_weighted_drift.mac (plans/18 Ф23.AH): the order swap by quadrature, and
   the first-order claim on the constant case with the exact drift integrated by intnum rather than by the
   closed form Maxima proves, all at 60 digits. Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/drag_weighted_drift.gp </dev/null                                  */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*abs(b);

/* 1-3: int_0^T int_0^t g = int_0^T (T - tau) g on a g with no closed-form antiderivative. */
{
  my(g = (x -> exp(sin(3*x)) + x^2), T = 2, lhs, rhs);
  lhs = intnum(t = 0, T, intnum(x = 0, t, g(x)));
  rhs = intnum(x = 0, T, (T - x)*g(x));
  check("the order swap on exp(sin 3 tau) + tau^2 over [0, 2], by quadrature, to 1e-40", abs(lhs - rhs) < 1e-40);
}
/* 7-8: in units a = mu = T = 1 the drift ratio depends on u = c T/a and eps only:
   exact = int_0^1 ((1 - u (1 + eps) t)^(-3/2) - (1 - u t)^(-3/2)) dt, first = (3/4) u eps. */
ratio(u, e) = intnum(t = 0, 1, (1 - u*(1 + e)*t)^(-3/2) - (1 - u*t)^(-3/2))/(3/4*u*e);
{
  my(ok = near(ratio(2/10000, 1) - 1, 5.002042454465154e-4, 1e-13)
          && near(ratio(8/10000, 1) - 1, 0.0020032717143166155, 1e-13));
  check("exact/first - 1 at u = 2e-4 and 8e-4, eps = 1, against Maxima to 1e-13", ok);
}
{
  my(ok = 1, u = 10^-15);
  foreach([-1/2, 3/10, 1], e, ok = ok && near((ratio(u, e) - 1)/u, 5/3*(1 + e/2), 1e-12));
  check("the slope (ratio - 1)/u -> (5/3)(1 + eps/2) at eps = -1/2, 3/10, 1", ok);
}
