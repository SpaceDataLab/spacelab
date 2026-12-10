\\ Second engine for thermal_balance.mac: the view factor of a tilted plate to a sphere, the albedo
\\ weight's orbit means, and R1's radiator areas, at 60 digits, by methods that share nothing with
\\ `crates/spacelab-propagation/src/thermal.rs`.
\\
\\ (a) The view factor by quadrature over the sphere's disc, F = (1/pi) Int max(0, n . w) dW, in
\\     coordinates about the disc's centre (alpha from it, phi about it): the inner integral over phi
\\     cut at the zero of the cosine, found by solve(); the outer cut at alpha = |pi/2 - g|, where the
\\     plate's plane first touches the disc. Against the closed form in its asin/acos spelling (the
\\     code uses atan2): to 30 digits at every row, the limits and the regime boundaries included.
\\ (b) The albedo weight's bounds on random points of the visible cap: the solar zenith of every
\\     point lies between psi - lambda and psi + lambda.
\\ (c) The orbit means of the two weights by intnum, with psi and lambda as angles and the branch
\\     points solved for.
\\ (d) R1's five areas (plan 20 section 2.3) and the orientation spread.
\\ (e) The orbit-periodic temperature of a plate facing the orbit normal with no albedo, whose heat
\\     is constant in sunlight and constant in the cylinder's shadow: each arc solved exactly,
\\     C dT/(Q - k T^4) = dt integrated as (C/k)(log|(a + T)/(a - T)| + 2 atan(T/a))/(4 a^3),
\\     a = (Q/k)^(1/4), and the two arcs' ends matched by solve().
\\     With a capacity so small that the node relaxes in well under a millisecond the cycle is each
\\     arc's equilibrium: a node at or above the lower equilibrium a0 relaxes at least at the rate
\\     4 k a0^3/C, so the ends lie within (a1 - a0) exp(-4 k a0^3 min(ts, td)/C) of a0 and a1, checked
\\     below 10^-40 (the quasi-static rows).
\\ (f) The rows `tests/thermal.rs` holds the f64 code to, on exact binary64 inputs, and the check
\\     that each is in that file verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/thermal_balance.gp </dev/null
default(realprecision, 60);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));
Re = 6378137;
sgm = 2 * Pi^5 * (1380649/10^29)^4 / (15 * (662607015/10^42)^3 * 299792458^2);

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

\\ ---- (a) The view factor ----
\\ Int_0^{2 pi} max(0, A + B cos(phi)) dphi, B >= 0, cut at the zero solve() finds
inner(A, B) = {
  if(A >= B, return(2 * Pi * A)); if(A <= -B, return(0));
  my(p0 = solve(x = 0, Pi, A + B * cos(x)));
  2 * intnum(x = 0, p0, A + B * cos(x));
}
Fquad(g, r) = {
  my(f = a -> sin(a) * inner(cos(a) * cos(g), sin(a) * sin(g)), k = abs(Pi / 2 - g), pts = [0, r], tot = 0);
  if(k > 0 && k < r, pts = [0, k, r]);
  for(j = 1, #pts - 1, tot += intnum(a = pts[j], pts[j + 1], f(a)));
  tot / Pi;
}
unit(x) = max(-1, min(1, x));
Fclosed(g, r) = {
  my(c = cos(g), s = sin(r), cr = cos(r));
  if(c >= s, return(s^2 * c)); if(c <= -s, return(0));
  1/2 - asin(unit(cr / sin(g))) / Pi + (s^2 * c * acos(unit(-cr * c / (s * sin(g)))) - cr * sqrt(s^2 - c^2)) / Pi;
}
vrows = List();
{
  my(worst = 0, n = 0);
  foreach([300000, 550000, 2000000, 35786000], h,
    my(r = f64(asin(Re / (Re + h))), lo = f64(Pi / 2 - r), up = f64(Pi / 2 + r));
    foreach([0, f64(3/10), lo, f64(lo + 10^-9), f64(12/10), f64(Pi / 2), 2, f64(up - 10^-6), up, f64(Pi)], g,
      my(q = Fquad(g, r));
      worst = max(worst, abs(q - Fclosed(g, r))); n++;
      listput(vrows, Strprintf("    (%s, %s, %s),", lit(g), lit(r), lit(f64(q))))));
  \\ the exact boundaries and limits, not rounded to doubles
  my(r = asin(Re / (Re + 550000)));
  foreach([Pi / 2 - r, Pi / 2 + r, Pi / 2, Pi], g, worst = max(worst, abs(Fquad(g, r) - Fclosed(g, r))); n++);
  chk("the_closed_form_is_the_quadrature_to_30_digits", worst, 1e-30);
  printf("view factor: %d points, worst |quadrature - closed form| %.2e\n", n, worst);
  chk("nadir_is_sin_squared_rho", Fquad(0, r) - sin(r)^2, 1e-50);
  chk("edge_on_is_rho_minus_sin_cos_over_pi", Fquad(Pi / 2, r) - (r - sin(r) * cos(r)) / Pi, 1e-50);
  chk("zenith_is_zero", Fquad(Pi, r), 1e-50);
  chk("the_lower_boundary_is_sin_cubed_rho", Fquad(Pi / 2 - r, r) - sin(r)^3, 1e-50);
  chk("the_upper_boundary_is_zero", Fquad(Pi / 2 + r, r), 1e-50);
  chk("front_minus_back_is_sin_squared_rho_cos_g", Fquad(1, r) - Fquad(Pi - 1, r) - sin(r)^2 * cos(1), 1e-50);
}

\\ ---- (b) The albedo weight's bounds on the cap ----
{
  my(worst = 0, lam = acos(Re / (Re + 550000)));
  setrand(20261210);
  for(j = 1, 2000,
    \\ a sub-satellite point at zenith psi from the Sun, and a point of the cap about it
    my(psi = Pi * random(1.), s = [sin(psi), 0, cos(psi)], z = [0, 0, 1], th = lam * sqrt(random(1.)),
       az = 2 * Pi * random(1.), e1 = [cos(psi), 0, -sin(psi)], e2 = [0, 1, 0], p, zen);
    p = cos(th) * s + sin(th) * (cos(az) * e1 + sin(az) * e2);
    zen = acos(unit(p[3]));
    worst = max(worst, max(max(0, psi - lam) - zen, zen - (psi + lam))));
  chk("every_cap_point_has_its_zenith_within_lambda_of_psi", max(worst, 0), 1e-50);
}

\\ ---- (c) The albedo weight's orbit means ----
whi(psi, lam) = if(psi <= lam, 1, if(psi - lam >= Pi / 2, 0, cos(psi - lam)));
wlo(psi, lam) = if(psi + lam >= Pi / 2, 0, cos(psi + lam));
wmeans(b, h) = {
  my(lam = acos(Re / (Re + h)), psi = u -> acos(unit(cos(b) * cos(u))), pts = List([0, Pi]), lo = 0, hi = 0);
  foreach([lam, lam + Pi / 2, Pi / 2 - lam], level,
    if((psi(0) - level) * (psi(Pi) - level) < 0, listput(pts, solve(u = 0, Pi, psi(u) - level))));
  my(gr = abs(b));
  while(gr > 0 && gr < Pi / 2, listput(pts, gr); listput(pts, Pi - gr); gr *= 2);
  pts = vecsort(Vec(pts), , 8);
  for(j = 1, #pts - 1,
    lo += intnum(u = pts[j], pts[j + 1], wlo(psi(u), lam));
    hi += intnum(u = pts[j], pts[j + 1], whi(psi(u), lam)));
  [lo / Pi, hi / Pi];
}
arows = List();
{
  foreach([550000, 2000000], h,
    my(lam = f64(acos(Re / (Re + h))));
    foreach([0, f64(1/10), lam, f64(1/2), 1, f64(14/10), f64(Pi / 2)], b,
      my(m = wmeans(b, h));
      listput(arows, Strprintf("    (%s, %s, %s, %s),", lit(b), lit(h), lit(f64(m[1])), lit(f64(m[2]))))));
  \\ beta = 0 in closed form: the lower weight is (1/pi) Int_0^{pi/2 - lambda} cos(u + lambda) du, the upper
  \\ (1/pi) (lambda + Int_lambda^{lambda + pi/2} cos(u - lambda) du) = (lambda + 1)/pi
  my(h = 550000, lam = acos(Re / (Re + h)), m = wmeans(0, h));
  chk("beta_0_upper_mean_is_lambda_plus_1_over_pi", m[2] - (lam + 1) / Pi, 1e-50);
  chk("beta_0_lower_mean_is_1_minus_cos_lambda_over_pi", m[1] - (1 - sin(lam)) / Pi, 1e-50);
}

\\ ---- (d) R1's radiator ----
{
  my(P = 1000, T = 320,
     em = 85/100, qIR = 237, alb = 3/10, S = 1361, as = 2/10, r = asin(Re / (Re + 550000)),
     Fn = Fquad(0, r), Fe = Fquad(Pi / 2, r), fl = em * sgm * T^4, areas);
  areas = [P / fl, P / (fl - em * Fn * qIR), P / (fl - em * Fn * qIR - as * Fn * alb * S),
           P / (2 * fl - 2 * em * Fe * qIR), P / (2 * fl - 2 * em * Fe * qIR - 2 * as * Fe * alb * S)];
  chk("R1_area_a_is_1_97865", areas[1] - 1.97865202730074034971252656201456581217, 1e-37);
  chk("R1_area_c_is_3_76718", areas[3] - 3.767180171750037557240008587258827369073, 1e-37);
  chk("R1_area_d_is_1_10267", areas[4] - 1.102673310358606605989642094612289164288, 1e-37);
  rrows = [Strprintf("const R1_AREAS: [f64; 5] = [%s, %s, %s, %s, %s];", lit(f64(areas[1])), lit(f64(areas[2])),
                     lit(f64(areas[3])), lit(f64(areas[4])), lit(f64(areas[5]))),
           Strprintf("const R1_SPREAD: f64 = %s;", lit(f64(areas[3] / areas[4])))];
  printf("R1 orientation spread c/d = %.20g\n", areas[3] / areas[4]);
}

\\ ---- (e) The periodic temperature with a constant heat on each arc ----
H(T, a) = (log(abs((a + T) / (a - T))) + 2 * atan(T / a)) / (4 * a^3);
cycle(b, C) = {
  my(r = Re + 550000, A = 3/2, Qi = 200, P = 5739, em = 85/100, k = em * sgm * A, rho = asin(Re / r),
     qi = em * 230 * (rho - sin(rho) * cos(rho)) / Pi, qs = 2/10 * 1361 * sin(b),
     a1 = ((Qi + A * (qs + qi)) / k)^(1/4), a0 = ((Qi + A * qi) / k)^(1/4),
     eh = acos(sqrt(r^2 - Re^2) / (r * cos(b))), ts = P * (Pi - eh) / Pi, td = P * eh / Pi, d = 10^-50,
     top = lo -> solve(T = lo, a1 * (1 - d), C / k * (H(T, a1) - H(lo, a1)) - ts), lo, hi);
  lo = solve(T = a0 * (1 + d), a1 * (1 - d), C / k * (H(T, a0) - H(top(T), a0)) - td);
  hi = top(lo);
  \\ the two arcs close: sunlit lo -> hi in ts, shadow hi -> lo in td
  chk(Strprintf("the_cycle_closes_beta_%s_C_%s", lit(b), lit(C)),
      abs(C / k * (H(hi, a1) - H(lo, a1)) - ts) + abs(C / k * (H(lo, a0) - H(hi, a0)) - td), 1e-40);
  [lo, hi];
}
crows = List();
{
  foreach([f64(3/10), f64(6/10)], b,
    foreach([2000, 200000], C,
      my(c = cycle(b, C));
      listput(crows, Strprintf("    (%s, %s, %s, %s),", lit(b), lit(C), lit(f64(c[1])), lit(f64(c[2]))))));
}

limit(b, C) = {
  my(r = Re + 550000, A = 3/2, Qi = 200, P = 5739, em = 85/100, k = em * sgm * A, rho = asin(Re / r),
     qi = em * 230 * (rho - sin(rho) * cos(rho)) / Pi, qs = 2/10 * 1361 * sin(b),
     a1 = ((Qi + A * (qs + qi)) / k)^(1/4), a0 = ((Qi + A * qi) / k)^(1/4),
     eh = acos(sqrt(r^2 - Re^2) / (r * cos(b))), ts = P * (Pi - eh) / Pi, td = P * eh / Pi);
  chk(Strprintf("the_quasi_static_cycle_is_the_equilibria_beta_%s_C_%s", lit(b), lit(C)),
      (a1 - a0) * exp(-4 * k * a0^3 * min(ts, td) / C), 1e-40);
  [a0, a1];
}
{
  foreach([f64(3/10), f64(6/10)], b,
    foreach([f64(10^-9), f64(1/1000)], C,
      my(c = limit(b, C));
      listput(crows, Strprintf("    (%s, %s, %s, %s),", lit(b), lit(C), lit(f64(c[1])), lit(f64(c[2]))))));
}

\\ ---- (f) The rows ----
print("view-factor rows (nadir angle, angular radius, F): ", #vrows);
foreach(vrows, s, print(s));
print("albedo-weight rows (beta, altitude, lower mean, upper mean): ", #arows);
foreach(arows, s, print(s));
print("periodic rows (beta, capacity, minimum, maximum): ", #crows);
foreach(crows, s, print(s));
foreach(rrows, s, print(s));
{
  my(file = "crates/spacelab-propagation/tests/thermal.rs", text, missing = 0);
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  my(have = Map());
  foreach(text, line, mapput(have, line, 1));
  foreach(vrows, s, if(!mapisdefined(have, s), missing++));
  foreach(arows, s, if(!mapisdefined(have, s), missing++));
  foreach(crows, s, if(!mapisdefined(have, s), missing++));
  foreach(rrows, s, if(!mapisdefined(have, s), missing++));
  chk("every_row_is_in_tests_thermal_rs_verbatim", missing, 1/2);
}
