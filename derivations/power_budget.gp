\\ Second engine for power_budget.mac: the orbit averages and the battery balance of
\\ `crates/spacelab-propagation/src/power.rs` at 60 digits, by a method that shares nothing with it.
\\
\\ The incidence cosine is taken from the geometry itself (the panel normal in its own axes, the
\\ RSW or LVLH or (p, q, h) vectors, the Sun at beta), not from the harmonic form R cos(u - phi) + C.
\\ Its zeros on the lit arc are found by solve() on a scan of 512 cells, and the clipped cosine is
\\ integrated by intnum between them.
\\
\\ (a) Integration against the closed forms of the .mac (zenith, nadir, orbit normal, along-track,
\\     the tilted panel on both branches, one- and two-axis tracking, inertial).
\\ (b) Integration against the module's kernel, written out at 60 digits (gamma by atan2, the three
\\     copies of the positive arc, the midpoint and half-width form).
\\ (c) The energy over one revolution: the array's energy less the load's against the surplus less
\\     the deficit, each by its own intnum (G4).
\\ (e) The deficit's own kernel (the shortfall below the load on the lit arc) against the integral of
\\     the geometry's clipped cosine, D - S = P T - E_a as an identity of the kernels, and exactly 0
\\     where the array meets the load all round.
\\ (d) The rows `tests/power.rs` holds the f64 code to, on exact binary64 inputs: mean-cosine rows
\\     (law, n1, n2, n3, beta, e, mean) and budget rows (law, n1, n2, n3, beta, shadow, load,
\\     energy lo, energy hi, margin lo, margin hi, dod lo, dod hi); and the check that each row is in
\\     that file verbatim. Law: 0 orbit-fixed (RSW), 1 one-axis, 2 two-axis, 3 nadir body-fixed
\\     (LofType::Lvlh axes), 4 inertial (p, q, h); shadow: 0 cylinder, 1 cones.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/power_budget.gp </dev/null
default(realprecision, 60);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));
Re = 6378137; r0 = 7078137; Rs = 6957 * 10^5; au = 149597870700;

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

\\ ---- The geometry ----
dt(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
sv(b) = [cos(b), 0, sin(b)];
rv(u) = [cos(u), sin(u), 0];
tv(u) = [-sin(u), cos(u), 0];
hv = [0, 0, 1];
nz(n) = n / sqrt(dt(n, n));
\\ the unclipped incidence cosine of each law at beta and u
inc(id, n, b, u) = {
  my(m);
  if(id == 0, m = nz(n); return(dt(m[1] * rv(u) + m[2] * tv(u) + m[3] * hv, sv(b))));
  if(id == 1, return(dt([1, 0, 0], sv(b))));
  if(id == 2, return(dt(sv(b), sv(b))));
  if(id == 3, m = nz(n); return(dt(m[1] * tv(u) - m[2] * hv - m[3] * rv(u), sv(b))));
  if(id == 4, m = nz(n); return(dt(m, sv(b))));
  error("law ", id);
}

\\ Int max(0, F) over [lo, hi], cut at the zeros of every function in G (scan of 512 cells, solve;
\\ a zero on a scan point is taken as it is).
pint(F, G, lo, hi) = {
  my(N = 512, z = List([lo, hi]), tot = 0);
  if(hi <= lo, return(0));
  foreach(G, g,
    for(j = 0, N - 1,
      my(x0 = lo + (hi - lo) * j / N, x1 = lo + (hi - lo) * (j + 1) / N, f0 = g(x0), f1 = g(x1));
      if(f0 == 0, listput(z, x0));
      if(f0 * f1 < 0, listput(z, solve(x = x0, x1, g(x))))));
  z = vecsort(Vec(z));
  for(k = 1, #z - 1,
    my(a = z[k], c = z[k + 1]);
    if(c > a && F((a + c) / 2) > 0, tot += intnum(x = a, c, F(x))));
  tot;
}
mean_by_integration(id, n, b, e) = my(g = u -> inc(id, n, b, u)); pint(g, [g], -(Pi - e), Pi - e) / (2 * Pi);

\\ ---- (b) The module's kernel at 60 digits ----
harm(id, n, b) = {
  my(m);
  if(id == 3, m = nz(n); return(harm(0, [-m[3], m[1], -m[2]], b)));
  if(id == 0, m = nz(n); return([cos(b) * sqrt(m[1]^2 + m[2]^2), atan2c(-m[2], m[1]), m[3] * sin(b)]));
  [0, 0, inc(id, n, b, 0)];
}
atan2c(y, x) = if(x > 0, atan(y / x), if(x < 0, atan(y / x) + if(y >= 0, Pi, -Pi), if(y > 0, Pi / 2, if(y < 0, -Pi / 2, 0))));
kern(H, off, a) = {
  my(R = H[1], ph = H[2], C = H[3] - off, ga, tot = 0);
  if(C >= R, return(2 * R * cos(ph) * sin(a) + 2 * a * C));
  if(C <= -R, return(0));
  ga = atan2c(sqrt((R - C) * (R + C)), -C);
  for(k = -1, 1,
    my(c = ph + 2 * Pi * k, lo = max(c - ga, -a), hi = min(c + ga, a));
    if(hi > lo, tot += 2 * R * cos((lo + hi) / 2 - c) * sin((hi - lo) / 2) + C * (hi - lo)));
  tot;
}
mean_by_kernel(id, n, b, e) = kern(harm(id, n, b), 0, Pi - e) / (2 * Pi);

\\ ---- The samples ----
bs = asin(Re / r0);
cyl(b) = if(abs(b) >= bs, 0, acos(sqrt(1 - (Re / r0)^2) / cos(b)));
{
laws = [[0, [1, 0, 0]], [0, [-1, 0, 0]], [0, [0, 0, 1]], [0, [0, 1, 0]], [0, [1, 0, 1]],
        [0, [f64(3/10), f64(-8/10), f64(5/10)]], [3, [f64(2/10), f64(-6/10), f64(-7/10)]],
        [3, [0, 0, -1]], [1, [0, 0, 0]], [2, [0, 0, 0]], [4, [f64(6/10), f64(1/10), f64(-4/10)]]];
betas = [0, f64(1/4), f64(-2/5), f64(-6/5), f64(asin(cos(bs))), f64(atan(3/2)), f64(bs), f64(bs - 10^-6),
         f64(Pi / 2), -f64(Pi / 2)];
}

\\ ---- (a) Closed forms against integration ----
closedf(j, b, e) = {
  my(a = Pi - e, u0);
  if(j == 1, return(if(a >= Pi / 2, cos(b) / Pi, cos(b) * sin(a) / Pi)));
  if(j == 2, return(if(a >= Pi / 2, cos(b) * (1 - sin(e)) / Pi, 0)));
  if(j == 3, return(max(0, sin(b)) * a / Pi));
  if(j == 4, return(cos(b) * (1 + cos(e)) / (2 * Pi)));
  if(j == 5, \\ tilted by 45 degrees: cos(u0) = -tan(b)
    if(-tan(b) <= -1, return((cos(b) * sin(a) + sin(b) * a) / (Pi * sqrt(2))));
    if(-tan(b) >= 1, return(0));
    u0 = acos(-tan(b));
    return(if(u0 <= a, (cos(b) * sin(u0) + sin(b) * u0), (cos(b) * sin(a) + sin(b) * a)) / (Pi * sqrt(2))));
  if(j == 8, return(cos(b) * a / Pi));   \\ the body's -z is zenith: cos(b)/pi while a >= pi/2
  if(j == 9, return(cos(b) * a / Pi));
  if(j == 10, return(a / Pi));
  if(j == 11, my(m = nz(laws[11][2])); return(max(0, m[1] * cos(b) + m[3] * sin(b)) * a / Pi));
  error("no closed form for ", j);
}
{
  my(wc = 0, wk = 0, n = 0);
  for(j = 1, #laws,
    my(id = laws[j][1], nv = laws[j][2]);
    foreach(betas, b,
      foreach([cyl(b), 1, f64(5/2)], e,
        my(I = mean_by_integration(id, nv, b, e));
        wk = max(wk, abs(mean_by_kernel(id, nv, b, e) - I));
        if(j != 6 && j != 7,
          my(c = if(j == 8, if(Pi - e >= Pi / 2, cos(b) / Pi, cos(b) * sin(Pi - e) / Pi), closedf(j, b, e)));
          wc = max(wc, abs(c - I)); n++))));
  chk("closed_forms_are_the_integral_of_the_clipped_cosine", wc, 1e-45);
  chk("the_kernel_is_the_integral_of_the_clipped_cosine", wk, 1e-45);
  printf("closed forms checked at %d points, the kernel at %d\n", n, #laws * #betas * 3);
}

\\ ---- (c) The energy over one revolution, G4 ----
{
  my(w = 0);
  foreach([[0, [f64(3/10), f64(-8/10), f64(5/10)]], [0, [1, 0, 1]], [1, [0, 0, 0]], [4, [f64(6/10), f64(1/10), f64(-4/10)]]], L,
    foreach([0, f64(1/4), f64(-6/5)], b,
      my(e = cyl(b), a = Pi - e, k = 7/2, P = 1, g = u -> inc(L[1], L[2], b, u), Ea, S, D);
      Ea = k * pint(g, [g], -a, a) + 0;
      S = pint(u -> k * g(u) - P, [g, u -> k * g(u) - P], -a, a);
      D = pint(u -> P - k * max(0, g(u)), [g, u -> k * g(u) - P], -a, a) + P * 2 * e;
      w = max(w, abs((Ea - P * 2 * Pi) - (S - D)))));
  chk("array_less_load_is_surplus_less_deficit", w, 1e-45);
}

\\ ---- (e) The deficit's own kernel at 60 digits (G2) ----
\\ power.rs `Harmonic::shortfall`: Int max(0, L - p) over the revolution, p the clipped cosine on
\\ the lit arc and 0 in the shadow: L (2 pi - the positive arc's lit length) plus the rings about the
\\ cosine's minimum, written out here; against the integral of the geometry's clipped cosine; the
\\ balance D - S = P T - E_a as an identity of the three kernels; and exactly 0 with no shadow and
\\ the array at or above the load all round.
hw(R, C, x) = my(d = C - x); if(d >= R, 0, if(d <= -R, Pi, atan2c(sqrt((R - d) * (R + d)), d)));
litlen(H, a) = {
  my(R = H[1], ph = H[2], C = H[3], ga, tot = 0);
  if(C >= R, return(2 * a));
  if(C <= -R, return(0));
  ga = atan2c(sqrt((R - C) * (R + C)), -C);
  for(k = -1, 1,
    my(c = ph + 2 * Pi * k, lo = max(c - ga, -a), hi = min(c + ga, a));
    if(hi > lo, tot += hi - lo));
  tot;
}
short(H, L, a) = {
  my(R = H[1], ph = H[2], C = H[3], g0, gL, m0, rings = 0);
  g0 = hw(R, C, 0); gL = hw(R, C, L);
  m0 = if(ph > 0, ph - Pi, ph + Pi);
  for(k = -1, 1,
    my(c = m0 + 2 * Pi * k, lo, hi);
    foreach([[g0, gL], [-gL, -g0]], s,
      lo = max(c + s[1], -a); hi = min(c + s[2], a);
      if(hi > lo, rings += 2 * R * cos((lo + hi) / 2 - c) * sin((hi - lo) / 2) + (L - C) * (hi - lo))));
  L * (2 * Pi - litlen(H, a)) + max(0, rings);
}
{
  my(wi = 0, wb = 0, n = 0, zeros = 0, zmiss = 0);
  for(j = 1, #laws,
    my(id = laws[j][1], nv = laws[j][2]);
    foreach(betas, b,
      my(H = harm(id, nv, b), g = u -> inc(id, nv, b, u));
      foreach([[cyl(b), 7/10], [1, 1/5]], eL,
        my(e = eL[1], L = eL[2], a = Pi - e, s = short(H, L, a));
        wi = max(wi, abs(s - pint(u -> L - max(0, g(u)), [g, u -> g(u) - L], -a, a) - 2 * e * L));
        wb = max(wb, abs(s - kern(H, L, a) + kern(H, 0, a) - 2 * Pi * L));
        n++;
        if(e == 0 && H[3] - H[1] >= L, zeros++; if(s != 0, zmiss++)))));
  chk("the_shortfall_kernel_is_the_integral_of_the_shortfall", wi, 1e-45);
  chk("the_kernels_balance_deficit_less_surplus_is_load_less_array", wb, 1e-45);
  chk("the_shortfall_is_exactly_0_where_the_array_meets_the_load_all_round", zmiss + (zeros < 4), 1/2);
  printf("shortfall checked at %d points, %d of them exactly 0\n", n, zeros);
}

\\ ---- (d) The rows ----
rows = List();
{
  for(j = 1, #laws,
    my(id = laws[j][1], nv = laws[j][2]);
    foreach(betas, b,
      foreach([f64(cyl(b)), 1, f64(5/2)], e,
        listput(rows, Strprintf("    (%d, %s, %s, %s, %s, %s, %s),", id, lit(nv[1]), lit(nv[2]), lit(nv[3]),
                                lit(b), lit(e), lit(f64(mean_by_integration(id, nv, b, e))))))));
}
\\ the budget: one array, battery and orbit, the Sun at 152 100 000 km
Dsun = 152100000000; T = 5940; Cap = 360000; etac = f64(95/100); etad = f64(9/10);
k_array = 1361 * (au / Dsun)^2 * 2 * f64(3/10) * (1 - f64(275/10000))^5 * (1 + f64(-22/10000) * 40);
halves(b, sh) = {
  if(sh == 0, my(e = cyl(b)); return([e, e]));
  my(pu = bs - asin((Rs - Re) / Dsun), pp = bs + asin((Rs + Re) / Dsun),
     hf = (ph, bb) -> if(abs(bb) >= ph, 0, acos(cos(ph) / cos(bb))));
  [hf(pu, b), hf(pp, b)];
}
revolution(id, nv, b, e, P) = {
  my(a = Pi - e, k = k_array, g = u -> inc(id, nv, b, u), Ea, S, D);
  Ea = k * pint(g, [g], -a, a) * T / (2 * Pi);
  S = pint(u -> k * g(u) - P, [g, u -> k * g(u) - P], -a, a) * T / (2 * Pi);
  D = (pint(u -> P - k * max(0, g(u)), [g, u -> k * g(u) - P], -a, a) + P * 2 * e) * T / (2 * Pi);
  [Ea, etac * S - D / etad, D / (etad * Cap)];
}
brows = List();
{
  foreach([[0, [1, 0, 0]], [0, [1, 0, 1]], [0, [f64(3/10), f64(-8/10), f64(5/10)]], [1, [0, 0, 0]], [2, [0, 0, 0]],
           [3, [0, 1, 0]], [4, [f64(6/10), f64(1/10), f64(-4/10)]]], L,
    foreach([0, f64(1/4), f64(-6/5), f64(bs - 10^-6)], b,
      foreach([0, 1], sh,
        foreach([30, 120], P,
          my(h = halves(b, sh), lt = revolution(L[1], L[2], b, f64(h[1]), P),
             dk = revolution(L[1], L[2], b, f64(h[2]), P));
          listput(brows, Strprintf("    (%d, %s, %s, %s, %s, %d, %s, %s, %s, %s, %s, %s, %s),",
            L[1], lit(L[2][1]), lit(L[2][2]), lit(L[2][3]), lit(b), sh, lit(P),
            lit(f64(dk[1])), lit(f64(lt[1])), lit(f64(dk[2])), lit(f64(lt[2])), lit(f64(lt[3])), lit(f64(dk[3]))))))));
}
\\ The budget rows take the half-angles as the doubles the code computes from the eclipse module,
\\ rounded once from the exact ones here; the test allows for that one rounding through the slope.
print("mean-cosine rows (law, n1, n2, n3, beta, e, mean): ", #rows);
foreach(rows, s, print(s));
print("budget rows (law, n1, n2, n3, beta, shadow, load, E lo, E hi, margin lo, margin hi, dod lo, dod hi): ", #brows);
foreach(brows, s, print(s));
{
  my(file = "crates/spacelab-propagation/tests/power.rs", text, missing = 0);
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  my(have = Map());
  foreach(text, line, mapput(have, line, 1));
  foreach(rows, s, if(!mapisdefined(have, s), missing++));
  foreach(brows, s, if(!mapisdefined(have, s), missing++));
  chk("every_row_is_in_tests_power_rs_verbatim", missing, 1/2);
}
