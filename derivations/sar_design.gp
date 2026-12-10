\\ Second engine for sar_design.mac: the SAR calculators of crates/spacelab-sensors/src/design/sar.rs
\\ at 60 digits, each closed form against a route that shares nothing with it, and the rows
\\ tests/design_gates.rs holds the f64 code to.
\\
\\ (a) The ground-range stretch: the hit points of rays at eta +- e from S = (0, 0, rs), their
\\     ground arc over their slant-range difference, against 1/sin(theta).
\\ (b) The azimuth: the satellite on its circle, the target on the sphere at central angle lam from
\\     the orbit plane; the range history's second derivative at zero Doppler by derivnum against
\\     vs vg/rho; the Doppler -(2/lambda) drho/dt at the two times the target sits on the beam's
\\     edges (found by solve) against 4 vs sin(tha/2)/lambda.
\\ (c) The NESZ assembled from the range equation with f_R from (b)'s derivnum and vg from the
\\     target's own speed about the orbit normal, against the closed form.
\\ (d) The pulse timing: on a grid of 4000 PRFs per geometry, the pulse train and the nadir echoes
\\     placed in time exactly, against membership in the bands.
\\ (e) The rows, and the check that each is in the test verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/sar_design.gp </dev/null
default(realprecision, 100);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));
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
row(v) = my(s = "    ("); for(i = 1, #v, s = Str(s, if(type(v[i]) == "t_STR", v[i], lit(v[i])), if(i < #v, ", ", ""))); Str(s, "),");
dt(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
nrm(a) = sqrt(dt(a, a));
c0 = 299792458; kB = 1380649 * 10^-29;
ep = 10^-25;

/* ---- The closed forms, as the module states them ---- */
geo(re, h, eta) = {
  my(rs = re + h, s = rs * sin(eta) / re, k = sqrt(1 - s^2));
  [s, k, asin(s) - eta, h * (2 * re + h) / (rs * cos(eta) + re * k)];
}
ground_res(re, h, eta, B) = c0 / (2 * B * abs(geo(re, h, eta)[1]));
az_res(re, h, eta, lam, La) = re * cos(geo(re, h, eta)[3]) / (re + h) * lam / (4 * sin(lam / (2 * La)));
nesz(re, h, eta, P, G, lam, B, T, Ls, v) = {
  my(g = geo(re, h, eta));
  4 * (4 * Pi)^3 * g[4]^3 * kB * T * Ls * B * v * abs(g[1]) / (P * G^2 * lam^3 * c0);
}

/* ---- (a) ---- */
hit(S, u, re) = my(b = dt(S, u), c = dt(S, S) - re^2); S + (-b - sqrt(b^2 - c)) * u;
{
my(w = 0);
foreach([[6378137, 500000, 1/3], [6371000, 693000, 7/10], [6378137, 800000, 1/10]], g,
  my(re = g[1], S = [0, 0, re + g[2]], ray = a -> [sin(a), 0, -cos(a)], p1, p2);
  p1 = hit(S, ray(g[3] + ep), re); p2 = hit(S, ray(g[3] - ep), re);
  w = max(w, abs(re * acos(dt(p1, p2) / re^2) / (nrm(p1 - S) - nrm(p2 - S)) * geo(re, g[2], g[3])[1] - 1)));
chk("ground_range_stretch_is_one_over_sin_incidence", w, 10^-20);
}

/* ---- (b), (c) ---- */
\\ The orbit in the x-y plane at rate w; the target at central angle lam from that plane, met by
\\ the zero-Doppler plane at t = 0.
sat(rs, w, t) = rs * [cos(w * t), sin(w * t), 0];
tgt(re, lam) = re * [cos(lam), 0, sin(lam)];
sinpsi(T, rs, w, t) = {
  my(S = sat(rs, w, t), Sd = rs * w * [-sin(w * t), cos(w * t), 0]);
  dt(T - S, Sd) / (nrm(Sd) * nrm(T - S));
}
{
my(wb = 0, wd = 0, wn = 0, mu = 3986004418 * 10^5);
foreach([[6378137, 693000, 1/2, 555/10000, 32/10], [6371000, 514000, 1/3, 31/1000, 48/10], [6378137, 450000, 7/10, 24/100, 11]], g,
  my(re = g[1], h = g[2], eta = g[3], lam = g[4], La = g[5], rs = re + h, gm = geo(re, h, eta), cl = gm[3],
     v = sqrt(mu / rs), w = v / rs, T = tgt(re, cl), rng = t -> nrm(sat(rs, w, t) - T), vg = re * cos(cl) * w, fr, tha = lam / La,
     spsi, tp, tm, dop);
  fr = derivnum(t = 0, rng(t), 2);
  wb = max(wb, abs(fr / (v * vg / rng(0)) - 1));
  /* sin(psi) = (T - S).Sdot/(|Sdot| rho); its edges at +-sin(tha/2) */
  spsi = (t -> sinpsi(T, rs, w, t));
  tp = solve(t = 0, 10, spsi(t) + sin(tha / 2)); tm = solve(t = -10, 0, spsi(t) - sin(tha / 2));
  dop = (t -> -(2 / lam) * derivnum(x = t, rng(x)));
  wd = max(wd, abs((dop(tm) - dop(tp)) / (4 * v * sin(tha / 2) / lam) - 1));
  /* the range equation, assembled: single pulse x tau B x PRF Ta, Ta = B_D/f_R, on the cell */
  my(P = 300, G = 10^(35/10), Bw = 10^8, Ts = 500, Ls = 10^(4/10), tau = 3 * 10^-5, prf = 4000, Pt = P / (tau * prf),
     BD = dop(tm) - dop(tp), fR = 2 * fr / lam, rho = rng(0), sin_inc = abs(gm[1]), s0, snr);
  snr = Pt * G^2 * lam^2 / ((4 * Pi)^3 * rho^4 * kB * Ts * Bw * Ls) * tau * Bw * prf * BD / fR * (c0 / (2 * Bw * sin_inc)) * (vg / BD);
  wn = max(wn, abs((1 / snr) / nesz(re, h, eta, P, G, lam, Bw, Ts, Ls, v) - 1)));
chk("range_curvature_is_vs_vg_over_rho", wb, 10^-20);
chk("doppler_bandwidth_of_the_beam_edges", wd, 10^-20);
chk("nesz_is_the_assembled_range_equation", wn, 10^-20);
}

/* ---- (d) the pulse timing ---- */
times(re, h, en, ef, tau) = [2 * geo(re, h, en)[4] / c0, 2 * geo(re, h, ef)[4] / c0, 2 * h / c0];
\\ 0 clear, 1 a transmitted pulse in the window, 2 a nadir echo in the window, by placing them
verdict(tn, tf, th, tau, taun, P) = {
  my(ws = tn, we = tf + tau, T = 1 / P);
  for(m = 0, ceil(we * P) + 1, if(m * T < we && m * T + tau > ws, return(1)));
  for(m = 0, ceil(we * P) + 1, if(th + m * T < we && th + m * T + taun > ws, return(2)));
  0;
}
echo_band(tn, tf, tau, k) = [k / (tn - tau), (k + 1) / (tf + tau)];
nadir_band(tn, tf, th, tau, taun, j) = [j / (tf + tau - th), j / (tn - taun - th)];
by_bands(tn, tf, th, tau, taun, P) = {
  my(inb = 0, k = 0);
  while(1, my(b = echo_band(tn, tf, tau, k)); if(b[1] > b[2] || b[1] > P, break); if(b[1] < P && P < b[2], inb = 1); k++);
  if(!inb, return(1));
  for(j = 1, ceil(P * (tf + tau - th)) + 1, my(b = nadir_band(tn, tf, th, tau, taun, j)); if(b[1] < P && P < b[2], return(2)));
  0;
}
{
geoms = [[6378137, 693000, f64(3/10), f64(45/100), f64(4/100000), f64(4/100000)],
         [6378137, 514000, f64(25/100), f64(32/100), f64(25/1000000), f64(5/100000)],
         [6371000, 450000, f64(4/10), f64(7/10), f64(5/100000), f64(5/100000)]];
}
{
my(bad = 0, n = 0, cnt = [0, 0, 0]);
foreach(geoms, g,
  my(t = times(g[1], g[2], g[3], g[4], g[5]));
  for(i = 1, 4000, my(P = 500 + i * 3 + 1/7, v = verdict(t[1], t[2], t[3], g[5], g[6], P));
    n++; cnt[v + 1]++; if(v != by_bands(t[1], t[2], t[3], g[5], g[6], P), bad++)));
printf("pulse timing checked at %d PRFs: %d clear, %d transmit, %d nadir\n", n, cnt[1], cnt[2], cnt[3]);
chk("pulse_timing_bands_match_the_pulse_train", bad, 1/2);
}

/* ---- (e) the rows ---- */
{
range_rows = List(); az_rows = List(); nesz_rows = List(); band_rows = List(); verdict_rows = List();
foreach([[6378137, 500000], [6371000, 693000], [6378137, 800000]], g,
  my(re = g[1], h = g[2], limb = asin(re / (re + h)));
  foreach([f64(limb / 20), f64(1/3), f64(7/10), f64(limb - 10^-9)], eta,
    foreach([f64(10^8), f64(15 * 10^6)], B,
      listput(range_rows, row([re, h, eta, B, f64(c0 / (2 * B)), f64(ground_res(re, h, eta, B))])))));
foreach([[6378137, 693000], [6371000, 514000]], g,
  my(re = g[1], h = g[2]);
  foreach([0, f64(1/3), f64(-6/10)], eta,
    foreach([[f64(555/10000), f64(32/10)], [f64(31/1000), f64(48/10)], [f64(24/100), 11], [1, f64(4/10)]], a,
      listput(az_rows, row([re, h, eta, a[1], a[2], f64(az_res(re, h, eta, a[1], a[2]))])))));
foreach([[6378137, 693000, f64(1/2), 300, f64(10^(35/10)), f64(555/10000), f64(10^8), 500, f64(10^(4/10)), f64(75/10 * 10^3)],
         [6371000, 514000, f64(4/10), 60, f64(10^(28/10)), f64(31/1000), f64(3 * 10^8), 700, f64(10^(3/10)), f64(76/10 * 10^3)],
         [6378137, 450000, f64(7/10), 80, f64(10^(25/10)), f64(24/100), f64(6 * 10^6), 400, 2, f64(764/100 * 10^3)],
         [6378137, 693000, f64(1/2), 300, f64(10^(35/10)), f64(555/10000), f64(10^8), 0, 1, f64(75/10 * 10^3)]], a,
  listput(nesz_rows, row(concat(a, [f64(nesz(a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]))]))));
for(gi = 1, #geoms, my(g = geoms[gi], t = times(g[1], g[2], g[3], g[4], g[5]));
  for(k = 0, 3, my(b = echo_band(t[1], t[2], g[5], k)); if(b[1] <= b[2],
    listput(band_rows, row(concat(g, ["0", Str(k), f64(b[1]), f64(b[2])])))));
  for(j = 1, 3, my(b = nadir_band(t[1], t[2], t[3], g[5], g[6], j));
    listput(band_rows, row(concat(g, ["1", Str(j), f64(b[1]), f64(b[2])]))));
  /* one PRF in each of a few places, with the verdict of the pulse train */
  for(i = 0, 24, my(P = f64(1000 + 250 * i + 1/3), v = verdict(t[1], t[2], t[3], g[5], g[6], P));
    listput(verdict_rows, row(concat(g, [P, Str(v)])))));
}
print("range rows (re, h, eta, B, slant, ground): ", #range_rows);
foreach(range_rows, s, print(s));
print("azimuth rows (re, h, eta, wavelength, length, resolution): ", #az_rows);
foreach(az_rows, s, print(s));
print("nesz rows (re, h, eta, P, G, wavelength, B, T, L, v, nesz): ", #nesz_rows);
foreach(nesz_rows, s, print(s));
print("band rows (re, h, near, far, tau, tau_n, nadir?, index, lo, hi): ", #band_rows);
foreach(band_rows, s, print(s));
print("verdict rows (re, h, near, far, tau, tau_n, prf, 0 clear / 1 transmit / 2 nadir): ", #verdict_rows);
foreach(verdict_rows, s, print(s));
{
  my(file = "crates/spacelab-sensors/tests/design_gates.rs", text, missing = 0, have = Map());
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach([range_rows, az_rows, nesz_rows, band_rows, verdict_rows], L,
    foreach(L, s, if(!mapisdefined(have, s), missing++)));
  chk("every_sar_row_is_in_tests_design_gates_rs_verbatim", missing, 1/2);
}
