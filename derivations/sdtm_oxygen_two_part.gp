/* Second engine for derivations/sdtm_oxygen_two_part.mac (plans/18 Ф23.AD), by another route. The columns of
   N2 and O above a geopotential height are integrated by intnum at 60 digits, not taken from n T/b; the N2
   depth is found by Newton's method on that integral; the column O/N2 there, with oxygen's e^c and the boundary
   scale e^s, is compared with Maxima's closed form at three T∞ and two sigma, so its freedom from T∞ and sigma
   is measured, not assumed. The filter's held step is checked against the explicit sum of the piecewise
   solution, the latitude weight's mean over the sphere by intnum, and the double the Python test pins against
   the exact value's nearest binary64 (binary64.gp). Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_oxygen_two_part.gp </dev/null                                */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
R = 6356766; z0 = 120000; g0 = 980665/100000*(R/(R + z0))^2; kB = 1380649/10^29; amu = 166053906892/10^38;
T0 = 380;
sgR1 = 33370562963336444/10^21; scR1 = 49658530379170274/10^17;
bN = 280134/10^4*amu*g0/kB; bO = 159994/10^4*amu*g0/kB;
nN0 = scR1*4*10^17; nO0 = scR1*76*10^15;
Nst = 10^21;

\\ Beyond sg x = 1e4 the exponential is below 1e-4000, far under the 60 digits kept.
TS(t, sg, x) = if (sg*x > 10^4, t, t - (t - T0)*exp(-sg*x));
IS(t, sg, x) = (sg*x + log(TS(t, sg, x)/T0))/(sg*t);
dens(n, b, t, sg, x) = n*(T0/TS(t, sg, x))*exp(-b*IS(t, sg, x));
\\ The column above x in geopotential height: sixty pieces of two scale heights T∞/b, then the tail, where the
\\ density falls as exp(-b x/T∞) (intnum's [+oo, b/T∞]). The tail is good to about 1e-17 of itself here, so
\\ it starts 120 scale heights up, where it is below 1e-52 of the column.
col(n, b, t, sg, x) = {
  my(H = 2*t/b, q = vector(61, k, x + (k - 1)*H));
  sum(i = 1, 60, intnum(y = q[i], q[i + 1], dens(n, b, t, sg, y))) + intnum(y = q[61], [+oo, 1.*b/t], dens(n, b, t, sg, y));
}
\\ The N2 depth: col(N2) = N*, by Newton from 20 km; the boundary scale e^s multiplies both species.
depth(t, sg, s) = {
  my(x = 20000.);
  for (k = 1, 8, x = x + (col(nN0*exp(s), bN, t, sg, x) - Nst)/dens(nN0*exp(s), bN, t, sg, x));
  x;
}
closed(c, s) = (bN/bO)*(nO0*exp(c)/nN0)*(nN0*exp(s)*T0/(bN*Nst))^(1 - bO/bN);
check("R1's column O/N2 at c = 0 against Maxima's 40 digits to 1e-38", \
  abs(closed(0, 0)/4.817847255586440788045433067964380733766e-1 - 1) < 10^-38);

{
  my(worst = 0, c = 3/10, s = 1/20);
  foreach([700, 1000, 1500], t,
    foreach([sgR1, 4*sgR1/5], sg,
      my(x = depth(t, sg, s), r);
      r = col(nO0*exp(c + s), bO, t, sg, x)/col(nN0*exp(s), bN, t, sg, x);
      worst = max(worst, abs(r/closed(c, s) - 1))));
  print("largest |quadrature/closed - 1| over T∞ 700, 1000, 1500 K and sigma R1's, 0.8 R1's: ", worst);
  check("the column O/N2 at the depth is the closed form, whatever T∞ and sigma, to 1e-40", worst < 10^-40);
}

\\ The candidate's factor, e^c e^((1 - bO/bN) s), against a direct ratio of two quadratures at T∞ 1000 K.
{
  my(x0 = depth(1000, sgR1, 0), x1 = depth(1000, sgR1, 1/20), r0, r1);
  r0 = col(nO0, bO, 1000, sgR1, x0)/col(nN0, bN, 1000, sgR1, x0);
  r1 = col(nO0*exp(-1/2 + 1/20), bO, 1000, sgR1, x1)/col(nN0*exp(1/20), bN, 1000, sgR1, x1);
  check("c = -1/2, s = 1/20: the ratio moves by e^c e^((1 - bO/bN) s) to 1e-40", \
    abs(r1/r0/(exp(-1/2)*exp((1 - bO/bN)/20)) - 1) < 10^-40);
}

\\ The filter, H held over each interval of h hours: the recursion against the explicit sum of the solution.
{
  my(tau = 37/2, h = 3, a = exp(-h/tau), H = vector(40, k, (k^2 % 17)*23 + 4), X0 = 9, x = X0, sum0);
  for (k = 1, #H, x = H[k] + (x - H[k])*a);
  sum0 = X0*a^#H + sum(k = 1, #H, H[k]*(a^(#H - k) - a^(#H - k + 1)));
  check("the held step over 40 intervals equals the convolution sum to 1e-55", abs(x - sum0) < 10^-55);
}

check("the latitude weight averages to 0 over the sphere, intnum to 1e-55", \
  abs(intnum(p = -Pi/2, Pi/2, (sin(p)^2 - 1/3)*cos(p))) < 10^-55);

\\ tools/test_oxygen_two_part.py pins c and the column ratio of the sample (cq 0.3, d0 0.1, d2 0.2, X 120,
\\ phi 50 degrees, s 0.05) as the doubles below; each must be the exact value's nearest double or one ulp away.
{
  my(cs = 3/10 - log(1 + 120/15)*(1/10 + 2/10*(sin(50*Pi/180)^2 - 1/3)), r = closed(cs, 1/20));
  check("sample c against Maxima's 40 digits to 1e-38", abs(cs/(-3.111768135610516094826982200780398106872e-2) - 1) < 10^-38);
  check("sample column O/N2 against Maxima's 40 digits to 1e-38", abs(r/4.771462342827410943499409793689172421832e-1 - 1) < 10^-38);
  check("the pinned double of c is within one ulp of the exact value", \
    abs(-0.031117681356105157 - f64(cs)) <= 2^(exponent(abs(cs)) - 52));
  check("the pinned double of the column O/N2 is within one ulp of the exact value", \
    abs(0.47714623428274107 - f64(r)) <= 2^(exponent(r) - 52));
}
