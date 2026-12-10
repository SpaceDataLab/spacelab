\\ Second engine for power_margin_floor.mac: the floor of the margin over a box of beta and Sun's
\\ distance, `margin_floor` of `crates/spacelab-propagation/src/power.rs`, at 60 digits.
\\
\\ (a) The margin by integration of the geometry's clipped cosine (the panel normal in its own
\\     axes, zeros by solve(), intnum between them) against the module's kernel, at the boxes'
\\     centres: the kernel is then used for the dense checks.
\\ (b) Over each box (beta within h of the centre, the Sun's distance within dl), on 33 betas and
\\     3 distances, the margin's lower end moves from the centre's by no more than the bound. The
\\     largest cosine near the anti-Sun point is taken here from the geometry, at the arc's ends and
\\     at the cosine's peak where it falls inside, not from the module's pi - |phi|.
\\ (c) A bound with no term for the shadow's edge fails a box (rule 16).
\\ (d) The rows `tests/power.rs` holds the f64 code to: (law, n1, n2, n3, beta, shadow, h, dl,
\\     beta change, distance change), load 120 W, the array, battery and period of the budget rows;
\\     and the check that each row is in that file verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/power_margin_floor.gp </dev/null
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

\\ ---- The geometry, as power_budget.gp ----
dt(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
sv(b) = [cos(b), 0, sin(b)];
rv(u) = [cos(u), sin(u), 0];
tv(u) = [-sin(u), cos(u), 0];
hv = [0, 0, 1];
nz(n) = n / sqrt(dt(n, n));
inc(id, n, b, u) = {
  my(m);
  if(id == 0, m = nz(n); return(dt(m[1] * rv(u) + m[2] * tv(u) + m[3] * hv, sv(b))));
  if(id == 1, return(dt([1, 0, 0], sv(b))));
  if(id == 2, return(dt(sv(b), sv(b))));
  if(id == 3, m = nz(n); return(dt(m[1] * tv(u) - m[2] * hv - m[3] * rv(u), sv(b))));
  if(id == 4, m = nz(n); return(dt(m, sv(b))));
  error("law ", id);
}
pint(F, G, lo, hi) = {
  my(N = 256, z = List([lo, hi]), tot = 0);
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
atan2c(y, x) = if(x > 0, atan(y / x), if(x < 0, atan(y / x) + if(y >= 0, Pi, -Pi), if(y > 0, Pi / 2, if(y < 0, -Pi / 2, 0))));
harm(id, n, b) = {
  my(m);
  if(id == 3, m = nz(n); return(harm(0, [-m[3], m[1], -m[2]], b)));
  if(id == 0, m = nz(n); return([cos(b) * sqrt(m[1]^2 + m[2]^2), atan2c(-m[2], m[1]), m[3] * sin(b)]));
  [0, 0, inc(id, n, b, 0)];
}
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

\\ ---- The budget of the rows of tests/power.rs ----
T = 5940; etac = f64(95/100); etad = f64(9/10); P = 120;
Aeff = 2 * f64(3/10) * (1 - f64(275/10000))^5 * (1 + f64(-22/10000) * 40);
kof(D) = 1361 * (au / D)^2 * Aeff;
bs = asin(Re / r0);
\\ the half-angle of the sharp shadow the margin's lower end takes: the cylinder's or the penumbra's
half(b, D, sh) = my(ph = if(sh == 0, bs, bs + asin((Rs + Re) / D))); if(abs(b) >= ph, 0, acos(cos(ph) / cos(b)));
margin_kernel(id, n, b, D, sh) = {
  my(e = half(b, D, sh), a = Pi - e, k = kof(D), H = harm(id, n, b), Ea, S);
  Ea = k * kern(H, 0, a) * T / (2 * Pi);
  S = k * kern(H, P / k, a) * T / (2 * Pi);
  etac * S - (P * T - Ea + S) / etad;
}
margin_integral(id, n, b, D, sh) = {
  my(e = half(b, D, sh), a = Pi - e, k = kof(D), g = u -> inc(id, n, b, u), S, Dt);
  S = pint(u -> k * g(u) - P, [g, u -> k * g(u) - P], -a, a) * T / (2 * Pi);
  Dt = (pint(u -> P - k * max(0, g(u)), [g, u -> k * g(u) - P], -a, a) + P * 2 * e) * T / (2 * Pi);
  etac * S - Dt / etad;
}
\\ the Lipschitz constants in beta of R and C
slopes(id, n) = {
  my(m);
  if(id == 0, m = nz(n); return([sqrt(m[1]^2 + m[2]^2), abs(m[3])]));
  if(id == 3, m = nz(n); return([sqrt(m[3]^2 + m[1]^2), abs(m[2])]));
  if(id == 1, return([0, 1]));
  if(id == 2, return([0, 0]));
  m = nz(n); [0, sqrt(m[1]^2 + m[3]^2)];
}
\\ the largest clipped cosine at beta within E of the anti-Sun point, from the geometry: the arc's
\\ ends, and the unclipped cosine's peak u = phi where it falls inside (R > 0)
peak(id, n, b, E) = {
  my(H = harm(id, n, b), best = max(inc(id, n, b, Pi - E), inc(id, n, b, Pi + E)));
  if(H[1] > 0,
    for(j = -1, 2, my(u = H[2] + 2 * Pi * j); if(abs(u - Pi) <= E, best = max(best, inc(id, n, b, u)))));
  max(0, best);
}
\\ [beta change, distance change], J; edge = 0 drops the term of the shadow's edge (rule 16)
bound(id, n, b, D, sh, h, dl, edge) = {
  my(es = half(b, D, sh), bn = max(0, abs(b) - h), bf = min(Pi / 2, abs(b) + h), cs, E, de, k, kp, mu,
     l, sl, Lam, sc);
  cs = [half(bn, D - dl, sh), half(bf, D - dl, sh), half(bn, D + dl, sh), half(bf, D + dl, sh)];
  E = vecmax(cs); de = max(E - es, es - vecmin(cs));
  k = kof(D); kp = kof(D - dl);
  mu = kern(harm(id, n, b), 0, Pi - es) / (2 * Pi);
  l = 2 * (Pi - es); sl = slopes(id, n); Lam = min(4 * sl[1] + l * sl[2], l);
  sc = T / (2 * Pi * etad);
  [sc * kp * (Lam * h + edge * 2 * de * (peak(id, n, b, E) + h)), sc * (kp - k) * 2 * Pi * mu];
}

\\ ---- The samples ----
Dsun = 152100000000;
pp = bs + asin((Rs + Re) / Dsun);
{
laws = [[0, [1, 0, 0]], [0, [1, 0, 1]], [0, [f64(3/10), f64(-8/10), f64(5/10)]], [1, [0, 0, 0]], [2, [0, 0, 0]],
        [3, [0, 1, 0]], [4, [f64(6/10), f64(1/10), f64(-4/10)]]];
}
centres = [0, f64(1/4), f64(-6/5), f64(bs - 10^-6), f64(pp - 3 * 10^-4), f64(Pi / 2)];
nets = [[f64(1/100), 2 * 10^9], [f64(1/10000), 3 * 10^7]];

\\ ---- (a) The kernel against integration at the centres ----
{
  my(w = 0, n = 0);
  foreach(laws[1..4], L, foreach(centres, b, foreach([0, 1], sh,
    w = max(w, abs(margin_kernel(L[1], L[2], b, Dsun, sh) - margin_integral(L[1], L[2], b, Dsun, sh))); n++)));
  chk("the_margin_by_the_kernel_is_the_integral", w, 1e-40);
  printf("kernel against integration at %d centres\n", n);
}

\\ ---- (b), (c) The bound over the boxes ----
{
  my(fails = 0, planted = 0, n = 0, tight = 0, boxes = 0);
  foreach(laws, L, foreach(concat(centres, [f64(bs + 5 * 10^-3), f64(-3/10)]), b, foreach([0, 1], sh, foreach(nets, N,
    my(h = N[1], dl = N[2], ms = margin_kernel(L[1], L[2], b, Dsun, sh), w = bound(L[1], L[2], b, Dsun, sh, h, dl, 1),
       w0 = bound(L[1], L[2], b, Dsun, sh, h, dl, 0), worst = 0);
    boxes++;
    for(i = 0, 32, foreach([Dsun - dl, Dsun, Dsun + dl], D,
      my(bt = max(-Pi / 2, min(Pi / 2, b - h + 2 * h * i / 32)), mt = margin_kernel(L[1], L[2], bt, D, sh));
      n++; worst = max(worst, abs(ms - mt));
      if(abs(ms - mt) > w[1] + w[2], fails++; print("fails ", L, " ", b, " ", sh, " ", N, " ", bt, " ", D))));
    tight = max(tight, worst / (w[1] + w[2]));
    if(worst > w0[1] + w0[2], planted++)))));
  printf("the bound over %d boxes at %d points: the largest change is %.9f of it\n", boxes, n, tight);
  chk("the_margin_moves_no_more_than_the_bound_over_each_box", fails, 1/2);
  printf("boxes a bound without the shadow's edge misses: %d\n", planted);
  chk("a_bound_without_the_shadow_edge_fails_some_box", planted == 0, 1/2);
}

\\ ---- (d) The rows ----
rows = List();
{
  foreach(laws, L, foreach(centres, b, foreach([0, 1], sh, foreach(nets, N,
    my(w = bound(L[1], L[2], b, Dsun, sh, N[1], N[2], 1));
    listput(rows, Strprintf("    (%d, %s, %s, %s, %s, %d, %s, %s, %s, %s),", L[1], lit(L[2][1]), lit(L[2][2]),
      lit(L[2][3]), lit(b), sh, lit(N[1]), lit(f64(N[2])), lit(f64(w[1])), lit(f64(w[2]))))))));
}
print("floor rows (law, n1, n2, n3, beta, shadow, beta radius, distance radius, beta change, distance change): ", #rows);
foreach(rows, s, print(s));
{
  my(file = "crates/spacelab-propagation/tests/power.rs", text, missing = 0);
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  my(have = Map());
  foreach(text, line, mapput(have, line, 1));
  foreach(rows, s, if(!mapisdefined(have, s), missing++));
  chk("every_floor_row_is_in_tests_power_rs_verbatim", missing, 1/2);
}
