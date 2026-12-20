/* Second engine for tools/storm-events.py (plans/18 Ф30.R, plans/20 R4; docs/verification.md §10.68): the
   chance of an extreme event, the 18.6-year gap and the generalized Pareto tail of the ap60 event peaks, by
   another route at 38 digits. The tool fits the tail by golden section on the profile and bisection on the
   scale; here the maximum is the root of the two analytic score equations, found by solve(), and the
   interval's ends are roots of the profile's drop. The chi-square drop is solved from erfc, not taken from
   Python's NormalDist. Dates are counted in Julian day numbers, not datetime. Each value is checked against
   the digits the tool prints. Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/ap60_storm_tail.gp </dev/null                                        */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 38);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
/* The tool's printed `value` agrees when the exact one lies within half a unit of its last digit. */
printed(exact, value, places) = abs(exact - value) <= 10^-places/2;

/* The 104 excesses over 200 that the tool prints for the record from 1985-01-01 to the corpus's end. */
y = [65,7,256,94,65,7,36,505,7,7,65,124,94,36,65,65,94,36,155,7,155,65,7,65,94,7,36,36,155,94,294,7,65,7,65,155,36,7,36,36,94,36,124,36,65,94,36,7,7,7,36,155,65,7,334,36,124,36,7,155,65,7,188,188,65,36,7,94,7,374,188,124,188,36,7,36,94,155,7,124,65,36,7,7,36,36,65,65,65,7,65,7,65,124,256,36,65,36,256,124,36,7,124,221];
n = #y;
check("the excesses: 104 of them, summing to 8474", n == 104 && vecsum(y) == 8474);

ll(xi, sg) = if (xi == 0, -n*log(sg) - vecsum(y)/sg, -n*log(sg) - (1 + 1/xi)*sum(i = 1, n, log(1 + xi*y[i]/sg)));
dsg(xi, sg) = (-n + (1 + xi)*sum(i = 1, n, y[i]/(sg + xi*y[i])))/sg;
dxi(xi, sg) = sum(i = 1, n, log(1 + xi*y[i]/sg))/xi^2 - (1 + 1/xi)*sum(i = 1, n, y[i]/(sg + xi*y[i]));
/* For a fixed shape the scale's score has one root above the support's edge max(0, -xi max y). */
sgof(xi) = my(edge = max(0, -xi*vecmax(y))); solve(s = edge + 10^-30 + edge*10^-30, 10^6, dsg(xi, s));
prof(xi) = ll(xi, sgof(xi));
/* The profile's derivative is the shape's score at the profiled scale (envelope theorem). */
xh = solve(x = 1/100, 1/5, dxi(x, sgof(x)));
sh = sgof(xh); lh = ll(xh, sh);
check("the maximum solves both score equations to 1e-30", abs(dxi(xh, sh)) < 1e-30 && abs(dsg(xh, sh)) < 1e-30);
check("it is a maximum of the profile: lower 1e-3 either side", prof(xh - 1/1000) < lh && prof(xh + 1/1000) < lh);
z975 = solve(z = 1, 3, erfc(z/sqrt(2))/2 - 1/40);
drop = z975^2/2;
check("the drop is half chi-square(1)'s 0.95 quantile: P(chi2 <= 2 drop) = 0.95", abs(1 - erfc(sqrt(drop)) - 95/100) < 1e-35);
lo = solve(x = -1/2, xh, prof(x) - (lh - drop));
hi = solve(x = xh, 2, prof(x) - (lh - drop));
print("shape ", precision(xh, 15), " [", precision(lo, 15), ", ", precision(hi, 15), "], scale ", precision(sh, 15), ", log-likelihood ", precision(lh, 20));
check("the tool's shape 0.062, interval [-0.111, 0.325], scale 76.41, log-likelihood -561.45138", printed(xh, 0.062, 3) && printed(lo, -0.111, 3) && printed(hi, 0.325, 3) && printed(sh, 76.41, 2) && printed(lh, -561.45138, 5));

/* Julian day number of a Gregorian date (Fliegel and Van Flandern, CACM 11, 657, 1968). Its divisions truncate
   toward zero, as Fortran's do; PARI's \ floors, which differs for January and February. */
tq(a, b) = truncate(a/b);
jd(Y, M, D) = tq(1461*(Y + 4800 + tq(M - 14, 12)), 4) + tq(367*(M - 2 - 12*tq(M - 14, 12)), 12) - tq(3*tq(Y + 4900 + tq(M - 14, 12), 100), 4) + D - 32075;
check("the day numbers: 2000-01-01 is JD 2451545", jd(2000, 1, 1) == 2451545);
/* The corpus's hours run from 2000-07-29 00 h to 2026-04-30 23 h, the last one included. */
span = (jd(2026, 5, 1) - jd(2000, 7, 29))/(365 + 1/4);
check("the corpus's 25.755 years", printed(span, 25.755, 3));
chance(k, t) = 1 - exp(-k/span*t);
{
  my(rows = [[49, 1.903, [0.614, 0.851, 0.942]], [16, 0.621, [0.267, 0.463, 0.606]], [4, 0.155, [0.075, 0.144, 0.208]]], ok = 1, r);
  for (j = 1, #rows, r = rows[j];
    ok = ok && printed(r[1]/span, r[2], 3);
    for (k = 1, 3, ok = ok && printed(chance(r[1], k/2), r[3][k], 3)));
  check("the rates 1.903, 0.621, 0.155 a year and the chances in 0.5, 1 and 1.5 years, ap60 >= 200, 300, 400", ok);
}
{
  my(rows = [[196, 7.61, 3.1, 1.3], [49, 1.90, 12.3, 5.3], [16, 0.62, 37.6, 16.1]], ok = 1, r, rate);
  for (j = 1, #rows, r = rows[j]; rate = r[1]/span;
    ok = ok && printed(rate, r[2], 2) && printed(10/(rate*72/168), r[3], 1) && printed(10/rate, r[4], 1));
  check("years to 10 storm peaks inside a 72 h forecast, weekly and daily, ap60 >= 100, 200, 300", ok);
}
gap = ((jd(2024, 3, 24) - jd(2005, 8, 24))*24 + 16 - 10)/24/(365 + 1/4);
check("the gap from 2005-08-24 10 h to 2024-03-24 16 h: 18.6 years", printed(gap, 18.6, 1));
