\\ Second engine for node_local_time.mac: the drift of the node's local time of
\\ `crates/spacelab-propagation/src/node_local_time.rs` at 50 digits, by routes that share nothing
\\ with the shipped code.
\\
\\ (a) The yearly-mean inclination rate as the year average of the defining product
\\     (s.h) d(s.h)/dOmega by intnum over the Sun's longitude, against K sin(2 psi).
\\ (b) The numbers at 700 km: the Sun-synchronous inclination, K = 0.046133 deg per tropical year,
\\     the drift of the local time in three years at 09:00 and 10:30 by the parabola and by the
\\     pendulum, and M0-10's RK4 table on its own constants.
\\ (c) The pendulum from rest by quadrature of its energy integral: t(chi) = F(phi|m)/w0 with
\\     sin(chi) = k sin(phi), inverted by solve(); the Jacobi functions the code uses appear nowhere.
\\     It writes the rows `tests/node_local_time.rs` holds the code to, at K = 1, D = 1/2 (so that
\\     sqrt(2 D K) = 1 and t is the pendulum's own time), each on the doubles the test passes.
\\ (d) The DSST check of the test: the Sun-synchronous start of the mean (the inclination plus
\\     the Sun's and the Moon's periodic terms at the epoch, by a window mean of their own series)
\\     and the bound on |drift(DSST) - drift(pendulum)|, term by term; the test holds these
\\     numbers verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/node_local_time.gp </dev/null
default(realprecision, 50);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));
deg = Pi / 180; arcsec = deg / 3600;

\\ The shortest decimal in Rust syntax that parses back to the same double: at most 17 digits.
lit(y) = {
  my(s, e10, mant);
  if(y == 0, return("0.0"));
  e10 = floor(log(abs(y * 1.)) / log(10));
  mant = y * 1. / 10^e10;
  if(abs(mant) >= 10, mant /= 10; e10++);
  if(abs(mant) < 1, mant *= 10; e10--);
  for(k = 0, 16,
    s = Strprintf(Str("%.", k, "fe%d"), mant, e10);
    if(f64(eval(s)) == y, return(s)));
  error("no round trip for ", y);
}

\\ ---- The constants the tests pass, as their doubles ----
MU = 398600441800000; RE = 6378137; J2 = f64(108262668 / 10^11);
year = 3652422 / 10000 * 86400;                    \\ the tropical year of SUN_SYNCHRONOUS_NODE_RATE
NS = f64(2 * Pi / f64(year));                      \\ the rate itself, as the double the crate holds
EPS = f64(84381406 / 1000 * arcsec);               \\ IAU 2006 obliquity at J2000
A700 = RE + 700000;

\\ ---- (a) The yearly mean of the defining product, against K sin(2 psi) / (3 kb/(2 n sin i)) ----
dot3(a, b) = a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
hvec(i, om) = [sin(i) * sin(om), -sin(i) * cos(om), cos(i)];
dh_dom(i, om) = [sin(i) * cos(om), sin(i) * sin(om), 0];
dh_di(i, om) = [cos(i) * sin(om), -cos(i) * cos(om), -sin(i)];
svec(lam, ep) = [cos(lam), sin(lam) * cos(ep), sin(lam) * sin(ep)];
Fprod(i, ep, lam, psi) = my(s = svec(lam, ep), om = lam + psi); dot3(s, hvec(i, om)) * dot3(s, dh_dom(i, om));
Gprod(i, ep, lam, psi) = my(s = svec(lam, ep), om = lam + psi); dot3(s, hvec(i, om)) * dot3(s, dh_di(i, om));
{
  my(worst = 0, worstg = 0);
  foreach([7/4, 17/10, 1, 1/3], i,
    foreach([0, 1/7, -Pi/4, -Pi/8, 1, Pi/2], psi,
      my(m = intnum(l = 0, 2 * Pi, Fprod(i, EPS, l, psi)) / (2 * Pi),
         g = intnum(l = 0, 2 * Pi, Gprod(i, EPS, l, psi)) / (2 * Pi));
      worst = max(worst, abs(m - sin(i)^2 * (1 + cos(EPS))^2 * sin(2 * psi) / 8));
      worstg = max(worstg, abs(g - sin(i) * cos(i) * ((1 + cos(EPS))^2 * sin(psi)^2 / 4
                                + (1 - cos(EPS))^2 / 8 - sin(EPS)^2 / 2)))));
  chk("the_year_mean_of_s_dot_h_times_its_node_derivative_is_sin2i_1pluscos_eps_sq_sin2psi_over_8", worst, 1e-45);
  chk("the_year_mean_of_s_dot_h_times_its_i_derivative_is_the_mac_closed_form", worstg, 1e-45);
}

\\ ---- (b) The numbers at 700 km ----
sso(a, ns) = acos(-ns / (3/2 * sqrt(MU / a^3) * J2 * (RE / a)^2));
Kof(a, i, ns) = 3 * ns^2 / (16 * sqrt(MU / a^3)) * sin(i) * (1 + cos(EPS))^2;
Dof(a, i) = 3/2 * sqrt(MU / a^3) * J2 * (RE / a)^2 * sin(i);
I700 = f64(sso(A700, NS));
K700 = Kof(A700, I700, NS); D700 = Dof(A700, I700);
minutes(dpsi) = dpsi * 720 / Pi;

\\ The pendulum from rest at psi0, at t seconds, by quadrature: [psi, i - i0].
pend(psi0, t, K, D) = {
  my(base = Pi * round(psi0 / Pi), r, s, chi0, k, m, w0, Km, u, up, phi, chi, sgn, rate);
  r = psi0 - base;
  if(r > 0, s = Pi / 2; chi0 = r - Pi / 2, s = -Pi / 2; chi0 = r + Pi / 2);
  if(chi0 == 0, return([psi0, 0]));
  k = abs(sin(chi0)); m = k^2; w0 = sqrt(2 * D * K);
  Km = intnum(a = 0, Pi / 2, 1 / sqrt(1 - m * sin(a)^2));
  u = w0 * abs(t); up = u - 4 * Km * floor(u / (4 * Km));
  \\ chi falls from chi0 through 0 to -chi0 while up runs over [0, 2K], and returns over [2K, 4K]
  sgn = if(up > 2 * Km, up = 4 * Km - up; 1, -1);
  phi = if(Km - up == 0, 0, solve(f = -Pi / 2, Pi / 2, intnum(a = 0, f, 1 / sqrt(1 - m * sin(a)^2)) - (Km - up)));
  chi = asin(k * sin(phi)) * sign(chi0);
  rate = sgn * sign(chi0) * sign(t) * w0 * sqrt(max(sin(chi0)^2 - sin(chi)^2, 0));
  [base + s + chi, rate / D];
}
{
  my(ky = K700 * year / deg, t3 = 3 * year, p9, p1030, q9, q1030, t4);
  printf("700 km: i = %.6f deg; K = %.9f deg per tropical year; D = %.12e 1/s; period %.3f years\n",
         I700 / deg, ky, D700, 2 * Pi / sqrt(2 * D700 * K700) / year);
  chk("the_rate_at_700_km_and_psi_45_deg_is_0_046133_deg_per_year", round(ky * 10^6) - 46133, 1/2);
  chk("the_inclination_at_700_km_is_98_188_deg", round(I700 / deg * 1000) - 98188, 1/2);
  p9 = minutes(pend(-Pi/4, t3, K700, D700)[1] + Pi/4);
  p1030 = minutes(pend(-Pi/8, t3, K700, D700)[1] + Pi/8);
  q9 = minutes(-D700 * K700 * t3^2 / 2);
  q1030 = minutes(D700 * K700 * sin(-Pi/4) * t3^2 / 2);
  t4 = minutes((D700 * K700)^2 * sin(-Pi/2) * t3^4 / 24);
  printf("3 years: 09:00 pendulum %.4f min, parabola %.4f; 10:30 pendulum %.4f, parabola %.4f, parabola + t^4 %.4f\n",
         p9, q9, p1030, q1030, q1030 + t4);
  chk("three_years_at_09_00_is_36_min_by_the_pendulum", round(-p9) - 36, 1/2);
  chk("three_years_at_09_00_is_36_min_by_the_parabola", round(-q9) - 36, 1/2);
  chk("three_years_at_10_30_is_26_to_27_min", if(-p1030 > 26 && -p1030 < 27, 0, 1), 1/2);
  \\ the t^4 term is what the parabola drops at 10:30: with it the series is within its t^6 term
  chk("at_10_30_with_the_t4_term_the_gap_is_the_t6_term_to_within_half_of_it",
      abs(p1030 - (q1030 + t4)) / abs(minutes((D700 * K700)^3 * (sin(-3*Pi/4) - 2 * sin(-Pi/4)) * t3^6 / 180)) - 1, 1/2);
  \\ at 09:00 sin(4 psi0) = 0, so pendulum - parabola is the t^6 term (DK)^3 t^6/60 to its own order
  chk("at_09_00_pendulum_minus_parabola_is_the_t6_term",
      (p9 - q9) / minutes((D700 * K700)^3 * t3^6 / 60) - 1, 1/20);
  \\ sin(2 psi) = 0 gives no drift
  chk("no_drift_at_06_00_12_00_18_00",
      abs(pend(-Pi/2 + 10^-40, t3, K700, D700)[1] + Pi/2) + abs(pend(0, t3, K700, D700)[1])
      + abs(pend(Pi/2 - 10^-40, t3, K700, D700)[1] - Pi/2), 1e-35);
}

\\ M0-10's table, on its own constants and its RK4 in 3000 steps: 0, -36.14, -26.56, 0, +26.56, +36.14, 0
m0drift(ltan, K, dOm, yr) = {
  my(psi0 = (ltan - 12) * 15 * deg, y = [psi0, 0.], h = 3 * yr / 3000, f, k1, k2, k3, k4);
  f = (v -> [dOm * v[2], K * sin(2 * v[1])]);
  for(j = 1, 3000, k1 = f(y); k2 = f(y + h/2 * k1); k3 = f(y + h/2 * k2); k4 = f(y + h * k3);
    y = y + h/6 * (k1 + 2*k2 + 2*k3 + k4));
  (y[1] - psi0) / deg / 15 * 60;
}
{
  my(GM = 398600.4418, Re = 6378.137, j2 = 1.0826267e-3, ep = 23.4392911 * deg, yr = 365.2421897 * 86400,
     ns = 2 * Pi / yr, a = Re + 700, n = sqrt(GM / a^3), inc, K, dOm, got, want);
  inc = acos(-ns / (1.5 * n * j2 * (Re / a)^2));
  K = 3 * ns^2 / (16 * n) * sin(inc) * (1 + cos(ep))^2;
  dOm = 1.5 * n * j2 * (Re / a)^2 * sin(inc);
  got = apply(l -> m0drift(l, K, dOm, yr), [6, 9, 21/2, 12, 27/2, 15, 18]);
  want = [0, -36.14, -26.56, 0, 26.56, 36.14, 0];
  chk("m0_10_table_reproduced_to_its_printed_digits", vecmax(apply(abs, got - want)), 0.005);
  \\ and the quadrature pendulum agrees with the RK4 on the same constants
  chk("the_quadrature_pendulum_is_the_rk4_pendulum",
      abs(minutes(pend(-Pi/4, 3 * yr, K, dOm)[1] + Pi/4) - got[2]), 1e-8);
}

\\ ---- (c) The pendulum rows, at K = 1, D = 1/2: (psi0, t, psi, i - i0) ----
prows = List();
{
  foreach([f64(-Pi/4), f64(-Pi/8), f64(-1), f64(-3/2), f64(-1/1000), f64(3/10), f64(2), f64(-7/2), f64(15/10)], psi0,
    foreach([f64(1/4), 1, f64(5/2), 4, f64(15/2), -3], t,
      my(p = pend(psi0, t, 1, 1/2));
      listput(prows, Strprintf("    (%s, %s, %s, %s),", lit(psi0), lit(t), lit(f64(p[1])), lit(f64(p[2]))))));
}
\\ the time to the stable point, K(m)/w0, at K = 1, D = 1/2
qrows = List();
{
  foreach([f64(-Pi/4), f64(-Pi/8), f64(-1/1000), f64(3/10), f64(-3/2)], psi0,
    my(r = psi0 - Pi * round(psi0 / Pi), k = if(r > 0, cos(r), cos(r)), Km);
    Km = intnum(a = 0, Pi / 2, 1 / sqrt(1 - k^2 * sin(a)^2));
    listput(qrows, Strprintf("    (%s, %s),", lit(psi0), lit(f64(Km)))));
}
{
  \\ the quadrature has converged: one row at 80 digits
  my(a = pend(-Pi/8, 4, 1, 1/2), c);
  default(realprecision, 80); c = pend(-Pi/8, 4, 1, 1/2); default(realprecision, 50);
  chk("pendulum_quadrature_converged", vecmax(apply(abs, a - c)), 1e-40);
  \\ the pendulum passes the stable point at K(m)/w0
  my(k = cos(Pi/8), Km = intnum(a = 0, Pi / 2, 1 / sqrt(1 - k^2 * sin(a)^2)));
  chk("the_pendulum_reaches_the_stable_point_at_the_quarter_period", pend(-Pi/8, Km, 1, 1/2)[1] + Pi/2, 1e-40);
  \\ its energy psi'^2/2 + (D K/2) cos(2 psi) is the start's, with psi' = D (i - i0)
  my(e0 = cos(2 * (-Pi/8)) / 4, worst = 0);
  foreach([1/4, 1, 5/2, 4, 15/2], t, my(p = pend(-Pi/8, t, 1, 1/2));
    worst = max(worst, abs((p[2] / 2)^2 / 2 + cos(2 * p[1]) / 4 - e0)));
  chk("the_quadrature_pendulum_keeps_its_energy", worst, 1e-40);
}
print("pendulum rows (psi0, t, psi, i - i0) at K = 1, D = 1/2:");
foreach(prows, s, print(s));
print("quarter-period rows (psi0, K(m)) at K = 1, D = 1/2:");
foreach(qrows, s, print(s));

\\ ---- (d) The DSST check: the year-mean Sun-synchronous start and the bound ----
\\ The world of the check: J2 alone about the J2000 pole, the analytic Sun and Moon, the epoch
\\ 2026-01-01 12:00 TT. The mean Sun is the uniform one on the J2000 ecliptic: its longitude is the
\\ series' L less the IAU 2006 precession in longitude p_A, linear in t at its epoch rate, and the
\\ Sun-synchronous rate is that rate (the J2 pole does not precess in this world).
EPOCH = 820540800; CENT = 36525 * 86400;
T0 = EPOCH / CENT;
LBAR0 = (280460/1000 + 36000771/1000 * T0) * deg - (5028796195/10^6 * T0 + 11054348/10^7 * T0^2) * arcsec;
LBAR0 = LBAR0 - 2 * Pi * floor(LBAR0 / (2 * Pi));
NJ = ((36000771/1000) * deg - (5028796195/10^6 + 2 * 11054348/10^7 * T0) * arcsec) / CENT;
SUN_GM = 132712440041279460000; MOON_GM = 490280011845755100 / 10^5;
AU = 149597870700; RMOON = 385000000;
RMIN = 1000 * (385000 - 20905 - 3699 - 2956 - 570 - 246 - 205 - 171 - 152);
NMONTH = 2 * Pi * 1325552410 / 10^6 / CENT;
\\ the Moon's orbit: node on the ecliptic from the analytic series' own arguments (l0 - F), its
\\ inclination the series' main latitude amplitude, turned to the J2000 equator by its obliquity
moonplane(T) = {
  my(om = 2 * Pi * frac((606433/10^6 + 1336851344/10^6 * T) - (259086/10^6 + 1342227825/10^6 * T)),
     I = 18520 * arcsec, e = 2343929111/10^8 * deg, n = [sin(I) * sin(om), -sin(I) * cos(om), cos(I)], q);
  q = [n[1], n[2] * cos(e) - n[3] * sin(e), n[2] * sin(e) + n[3] * cos(e)];
  [acos(q[3]), atan(q[1] / -q[2]) + if(-q[2] < 0, Pi, 0)];
}
\\ the Sun's yearly product less its mean, and its zero-mean antiderivatives in lambda
fourier(f, k) = [intnum(l = 0, 2 * Pi, f(l) * cos(k * l)) / Pi, intnum(l = 0, 2 * Pi, f(l) * sin(k * l)) / Pi];
\\ zero-mean antiderivative of order q (1 or 2) of the periodic part, and its Fourier-sum bound
anti(c, lam, q) = {
  sum(k = 1, 4, if(q == 1, (c[k][1] * sin(k * lam) - c[k][2] * cos(k * lam)) / k,
                           (-c[k][1] * cos(k * lam) - c[k][2] * sin(k * lam)) / k^2));
}
antibound(c, q) = sum(k = 1, 4, sqrt(c[k][1]^2 + c[k][2]^2) / k^q);
\\ The start's periodic inclination: the zero-mean antiderivative at the epoch of the rate the
\\ third body drives, on its own series (analytic_ephemeris.gp transcribes them), along the pendulum's
\\ own path psi(t), i0 + psi'(t)/D, by its t^6 series. The pendulum is even in t, so its secular
\\ inclination is odd and drops out of a mean over a window symmetric about the epoch, and that mean
\\ of the integral from the epoch is minus the term at the epoch. The window is cos^4(pi t/W): its
\\ leakage falls as the fifth power of the cycles it holds. Trapezoids of 3 h for the Moon, 6 h for
\\ the Sun; 30 digits.
read("analytic_ephemeris.gp");
winstart(psi0, Wyr, body) = {
  localprec(30);
  my(a = A700, n = sqrt(MU / a^3), i0 = acos(-NJ / (3/2 * n * J2 * (RE / a)^2)), K = Kof(a, i0, NJ), D = Dof(a, i0),
     dk = D * K, c2, c4, c6, h = if(body == "moon", 3, 6) * 3600, W = Wyr * year, N, f, gm, fp, fn, gp = 0, gn = 0, sw = 1, sg = 0, w);
  c2 = dk * sin(2 * psi0) / 2; c4 = dk^2 * sin(4 * psi0) / 24; c6 = dk^3 * (sin(6 * psi0) - 2 * sin(2 * psi0)) / 180;
  gm = if(body == "moon", MOON_GM, SUN_GM);
  f = (t -> my(ps = psi0 + c2 * t^2 + c4 * t^4 + c6 * t^6, ii = i0 + (2 * c2 * t + 4 * c4 * t^3 + 6 * c6 * t^5) / D,
              om = LBAR0 + NJ * t + ps, r, rr, s);
         r = if(body == "moon", moon(EPOCH + t), body == "sun", sun(EPOCH + t),
                my(l = LBAR0 + NJ * t); AU * [cos(l), sin(l) * cos(EPS), sin(l) * sin(EPS)]~);
         rr = sqrt(norml2(r)); s = r / rr;
         3 * gm / (2 * n * sin(ii) * rr^3) * dot3(s, hvec(ii, om)) * dot3(s, dh_dom(ii, om)));
  N = round(W / 2 / h); fp = f(0); fn = fp;
  for(j = 1, N, my(t = j * h, f1 = f(t), f2 = f(-t));
    gp += h * (fp + f1) / 2; gn -= h * (fn + f2) / 2; fp = f1; fn = f2;
    w = cos(Pi * t / W)^4; sw += 2 * w; sg += w * (gp + gn));
  -sg / sw;
}
\\ for one start: [i_start, bound coefficients [lin, quad, per], the parts]
s1case(psi0, Tend) = {
  my(a = A700, n = sqrt(MU / a^3), i0 = acos(-NJ / (3/2 * n * J2 * (RE / a)^2)), K = Kof(a, i0, NJ), D = Dof(a, i0),
     cF, cG, dis, mp, iM, kM = MOON_GM / RMOON^3, diM, psiend, psis, dimax, ci,
     bsun, bmoon, becc_i, becc_n, bnorm, bper_sun, bper_moon, bper_month, bper, bstart, lin, quad, ws, wsec);
  cF = vector(4, k, fourier(l -> Fprod(i0, EPS, l, psi0) - sin(i0)^2 * (1 + cos(EPS))^2 * sin(2 * psi0) / 8, k));
  cG = vector(4, k, fourier(l -> Gprod(i0, EPS, l, psi0), k));
  \\ the start's periodic inclination from the Sun and from the Moon, by the window
  dis = winstart(psi0, 6, "sun"); diM = winstart(psi0, 6, "moon");
  mp = moonplane(T0); iM = mp[1];
  \\ the run's reach in psi and in i, from the pendulum
  psiend = pend(psi0, Tend, K, D)[1];
  dimax = abs(pend(psi0, Tend, K, D)[2]) + abs(dis) + abs(diM);
  ci = abs(cos(i0)) + dimax;
  \\ 1. the Sun's yearly node rate, at its largest over the swept psi
  psis = [psi0, psiend]; if((psi0 - Pi/2) * (psiend - Pi/2) < 0, psis = concat(psis, Pi/2));
  if((psi0 + Pi/2) * (psiend + Pi/2) < 0, psis = concat(psis, -Pi/2)); if(psi0 * psiend < 0, psis = concat(psis, 0));
  ws = vecmax(apply(p -> abs((1 + cos(EPS))^2 * sin(p)^2 / 4 + (1 - cos(EPS))^2 / 8 - sin(EPS)^2 / 2), psis));
  bsun = 3 * NJ^2 / (2 * n) * ci * ws;
  \\ 2. the Moon's yearly node rate over every inclination of its plane, eps -+ 5.14 deg, 1 % for its
  \\    distance and eccentricity
  wsec = vecmax(apply(x -> abs(3 * sin(x)^2 - 2), [EPS - 18520 * arcsec, EPS + 18520 * arcsec]));
  bmoon = 101/100 * 3 * kM / (8 * n) * ci * wsec;
  \\ 3. the Sun's eccentricity, first order (the .mac's eF1, eG1), at its largest over psi and the
  \\    perigee: an inclination rate that bends psi as D t^2/2, and a node rate
  my(ecoef = 3 * NJ^2 / (2 * n * sin(i0)) * 1671/100000 * (abs(5 * sin(2 * EPS) - 2 * sin(EPS)) + abs(7 * sin(2 * EPS) + 2 * sin(EPS))));
  becc_i = ecoef * abs(sin(2 * i0)) / 32;
  becc_n = ecoef * abs(cos(2 * i0)) / 16;
  \\ 4. the scale of K: (3/2) e^2 of the Sun's mean 1/r^3 and the AU against n_J^2 a^3, 1e-3 of the drift
  bnorm = 1/1000 * D * K / 2;
  \\ 5. the periodic terms, twice their amplitude since the check takes psi(t) - psi(0): the Sun's,
  \\    psi_per = 3/(2 n sin i)(D Q - n_J P) with Q, P the antiderivatives of the F and G parts; the
  \\    Moon's, D times the integral of its inclination term plus its node term, both over dD/dt = n_J
  bper_sun = 3 / (2 * n * sin(i0)) * (D * antibound(cF, 2) + NJ * antibound(cG, 1));
  bper_moon = 3 * kM / (4 * n * NJ) * sin(iM) * (D / NJ * (sin(i0) * sin(iM) / 8 + abs(cos(i0)) * cos(iM))
              + (abs(cos(i0)) * sin(iM) / 4 + abs(cos(2 * i0)) * cos(iM) / sin(i0)));
  \\    and the Moon's month terms, which the month mean drops: each product is at most 1/2 (s.h and
  \\    s.dh are along orthogonal directions), so a rate of at most 3 kM/(2 n) over sin i for the node
  \\    and 1 for the inclination, the latter integrated twice through D, at the Moon's nearest
  \\    (the series' distance less all its terms) and its slowest month frequency, the anomalistic
  bper_month = 3 * MOON_GM / RMIN^3 / (2 * n) * (1 / (sin(i0) * NMONTH) + D / NMONTH^2);
  bper = 2 * (bper_sun + bper_moon + bper_month);
  \\ 6. the start's terms rest on the quadrupole alone (the Moon's next even term is (a/r)^2 = 3.4e-4
  \\    of it), on the pendulum's t^6 path, and on the window's leakage (under 1 %, checked below):
  \\    3 % of them, times D, as a node-rate error
  bstart = 3/100 * (abs(dis) + abs(diM)) * D;
  lin = bsun + bmoon + becc_n + bstart;
  quad = D * becc_i / 2 + bnorm;
  [i0 + dis + diM, [lin, quad, bper], [bsun, bmoon, becc_n, D * becc_i / 2, bstart, bnorm, bper_sun, bper_moon, bper_month], dis, diM];
}
srows = List();
{
  my(Tend = 1110 * 86400);
  foreach([f64(-Pi/2), f64(-Pi/4), f64(-Pi/8), 0], psi0,
    my(c = s1case(psi0, Tend), b = c[2]);
    printf("S1 start psi0 = %.6f: di_sun = %.3e rad, di_moon = %.3e rad; bound at 1110 d = %.4f min (lin %.3e/s, quad %.3e/s^2, per %.3e)\n",
           psi0, c[4], c[5], minutes(b[1] * Tend + b[2] * Tend^2 + b[3]), b[1], b[2], b[3]);
    printf("   parts: sun node %.3e, moon node %.3e, ecc node %.3e, ecc bend %.3e, start %.3e, scale %.3e, per sun %.3e, per moon %.3e, per month %.3e\n",
           c[3][1], c[3][2], c[3][3], c[3][4], c[3][5], c[3][6], c[3][7], c[3][8], c[3][9]);
    listput(srows, Strprintf("    (%s, %s, %s, %s, %s),", lit(psi0), lit(f64(c[1])), lit(f64(b[1])), lit(f64(b[2])), lit(f64(b[3])))));
  printf("S1 epoch: mean Sun at %.9f rad, rate %s rad/s\n", LBAR0, lit(f64(NJ)));
}
{
  \\ the window is the closed form on the circular Sun, where the pendulum rests (06:00, 12:00)
  my(a = A700, n = sqrt(MU / a^3), i0 = acos(-NJ / (3/2 * n * J2 * (RE / a)^2)), worst = 0);
  foreach([-Pi/2, 0], p0,
    my(cF = vector(4, k, fourier(l -> Fprod(i0, EPS, l, p0) - sin(i0)^2 * (1 + cos(EPS))^2 * sin(2 * p0) / 8, k)));
    worst = max(worst, abs(winstart(p0, 6, "circ") - 3 * NJ / (2 * n * sin(i0)) * anti(cF, LBAR0, 1))));
  chk("the_window_start_is_the_closed_form_on_the_circular_sun", worst, 1e-9);
  \\ and it has converged: eight years against six, where the path moves most (09:00)
  my(s6 = winstart(-Pi/4, 6, "sun"), s8 = winstart(-Pi/4, 8, "sun"), m6 = winstart(-Pi/4, 6, "moon"),
     m8 = winstart(-Pi/4, 8, "moon"));
  printf("window 6 y against 8 y at 09:00: sun %.2e rad, moon %.2e rad\n", abs(s6 - s8), abs(m6 - m8));
  \\ 2e-7 rad moves the drift 0.006 min in three years, a fiftieth of the start's 3 % share
  chk("the_window_start_has_converged_to_2e_7_rad", max(abs(s6 - s8), abs(m6 - m8)), 2e-7);
}
print("DSST rows (psi0, i_start, bound per second, per second squared, constant):");
foreach(srows, s, print(s));
erow = Strprintf("const MEAN_SUN_AT_EPOCH: f64 = %s;", lit(f64(LBAR0)));
nrow = Strprintf("const MEAN_SUN_RATE: f64 = %s;", lit(f64(NJ)));
print(erow); print(nrow);
{
  my(file = "crates/spacelab-propagation/tests/node_local_time.rs", text, missing = 0, have = Map());
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach(prows, s, if(!mapisdefined(have, s), missing++));
  foreach(qrows, s, if(!mapisdefined(have, s), missing++));
  foreach(srows, s, if(!mapisdefined(have, s), missing++));
  foreach([erow, nrow], s, if(!mapisdefined(have, s), missing++));
  chk("every_row_is_in_tests_node_local_time_rs_verbatim", missing, 1/2);
}
