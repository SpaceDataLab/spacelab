\\ Second engine for optical_design.mac: the optical calculators of
\\ crates/spacelab-sensors/src/design/optical.rs at 60 digits, each closed form checked against a
\\ route that shares nothing with it, and the rows tests/design_gates.rs holds the f64 code to.
\\
\\ (a) The ground sample distance: rays from S = (0, 0, rs) hit the sphere by the ray's quadratic,
\\     and the ground arc between the rays at eta +- e (across) and the chord between the rays
\\     turned +- e out of the look plane (along), over 2e, at e = 10^-25, against rho ifov/cos theta
\\     and rho ifov.
\\ (b) The displacement on WGS 84: the hit of the ray S + rho (u + t d) by the ellipsoid's
\\     quadratic, differenced at t = +-10^-25, against rho (d - (n.d)/(n.u) u).
\\ (c) The swath: the edges' central angles from the hit points' vectors, against asin(L sin eta) - eta.
\\ (d) The pupil MTF as the overlap of two discs, by intnum over the lens; the box and the Gaussian
\\     MTF by intnum of their Fourier integrals; the camera equation by intnum of
\\     Lr cos(th) cos(th') / r^2 over the aperture.
\\ (e) The rows, on exact binary64 inputs, and the check that each is in the test verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/optical_design.gp </dev/null
default(realprecision, 60);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));

/* The shortest decimal in Rust syntax that parses back to the same double: at most 17 digits. */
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
row(v) = my(s = "    ("); for(i = 1, #v, s = Str(s, lit(v[i]), if(i < #v, ", ", ""))); Str(s, "),");
dt(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
nrm(a) = sqrt(dt(a, a));
ep = 10^-25;

/* ---- The closed forms, as the module states them ---- */
gsd(re, h, eta, ifov) = {
  my(rs = re + h, s = rs * sin(eta) / re, k = sqrt(1 - s^2), rho = h * (2 * re + h) / (rs * cos(eta) + re * k));
  [rho * ifov / k, rho * ifov, rho, asin(abs(s))];
}
lam(re, h, eta) = asin((re + h) * sin(eta) / re) - eta;
pupil(nu) = if(nu >= 1, 0, 2 / Pi * (acos(nu) - nu * sqrt(1 - nu^2)));
boxm(f, w) = if(f * w == 0, 1, abs(sin(Pi * w * f) / (Pi * w * f)));
jit(f, s) = exp(-2 * Pi^2 * s^2 * f^2);
hc = 662607015 * 10^-42 * 299792458;
electrons(Lr, lam0, N, p, tau, qe, t) = Pi * Lr * tau * p^2 / (1 + 4 * N^2) * t * qe * lam0 / hc;

/* ---- (a) the sphere's GSD by differencing the hit points ---- */
hit_sphere(S, u, re) = my(b = dt(S, u), c = dt(S, S) - re^2); S + (-b - sqrt(b^2 - c)) * u;
gsd_by_rays(re, h, eta) = {
  my(S = [0, 0, re + h], ray = (a, b) -> [sin(a) * cos(b), sin(b), -cos(a) * cos(b)], p1, p2);
  p1 = hit_sphere(S, ray(eta + ep, 0), re); p2 = hit_sphere(S, ray(eta - ep, 0), re);
  my(cross = re * acos(dt(p1, p2) / re^2) / (2 * ep));
  p1 = hit_sphere(S, ray(eta, ep), re); p2 = hit_sphere(S, ray(eta, -ep), re);
  [cross, nrm(p1 - p2) / (2 * ep)];
}
res = [6378137, 6371000];
hs = [400000, 700000, 35786000];
{
gsd_rows = List(); my(w = 0);
foreach(res, re, foreach(hs, h,
  my(limb = asin(re / (re + h)));
  foreach([0, f64(limb / 10), f64(limb / 2), f64(9/10 * limb), f64(limb - 10^-6)], eta,
    foreach([f64(10^-5), f64(5 * 10^-7)], ifov,
      my(c = gsd(re, h, eta, ifov), r = gsd_by_rays(re, h, eta));
      if(type(c[1]) == "t_COMPLEX" || type(r[1]) == "t_COMPLEX", error("complex at ", [re, h, eta]));
      if(eta != 0, w = max(w, max(abs(c[1] / ifov - r[1]) / r[1], abs(c[2] / ifov - r[2]) / r[2])));
      listput(gsd_rows, row([re, h, eta, ifov, f64(c[1]), f64(c[2]), f64(c[3]), f64(c[4])]))))));
chk("gsd_is_the_derivative_of_the_hit_point", w, 10^-20);
\\ nadir: both are h ifov
chk("nadir_gsd_is_h_ifov", gsd(6378137, 700000, 0, 1)[1] - 700000, 10^-50);
}

/* ---- (b) the displacement on WGS 84 ---- */
A = 6378137; Fl = 1 / 298257223563 * 1000; B = A * (1 - Fl);
hit_ell(S, v) = {
  my(q = [1 / A^2, 1 / A^2, 1 / B^2], a = sum(i = 1, 3, q[i] * v[i]^2), b = sum(i = 1, 3, q[i] * S[i] * v[i]),
     c = sum(i = 1, 3, q[i] * S[i]^2) - 1);
  S + ((-b - sqrt(b^2 - a * c)) / a) * v;
}
displacement(u, n, rho, d) = my(uu = u / nrm(u)); rho * (d - (dt(n, d) / dt(n, uu)) * uu);
{
disp_rows = List(); my(w = 0);
foreach([[[3000000, -1500000, 6200000], [f64(-4/10), f64(2/10), f64(-9/10)]],
         [[0, 0, 7078137], [f64(1/10), f64(-2/10), -1]],
         [[f64(5200000), f64(3100000), f64(3800000)], [-1, f64(-3/10), f64(-1/10)]]], g,
  my(S = g[1], u = g[2], uu = u / nrm(u), P, n, rho);
  P = hit_ell(S, uu); rho = nrm(P - S); n = [P[1] / A^2, P[2] / A^2, P[3] / B^2];
  foreach([[f64(10^-5), 0, 0], [0, f64(10^-5), f64(-3 * 10^-6)], [f64(2 * 10^-6), f64(-7 * 10^-6), f64(4 * 10^-6)]], d,
    my(fd = (hit_ell(S, uu + ep * d) - hit_ell(S, uu - ep * d)) / (2 * ep), want = displacement(uu, n, rho, d));
    w = max(w, nrm(fd - want) / nrm(want));
    /* the row: the doubles of u, n and rho as the code receives them, and the exact value on those */
    my(uf = vector(3, i, f64(u[i])), nf = vector(3, i, f64(n[i] * A)), rf = f64(rho),
       out = displacement(uf, nf, rf, d));
    listput(disp_rows, row(concat([uf, nf, [rf], d, vector(3, i, f64(out[i]))])))));
chk("displacement_is_the_derivative_of_the_hit_on_wgs84", w, 10^-20);
}

/* ---- (c) the swath ---- */
{
swath_rows = List(); my(w = 0);
foreach(res, re, foreach(hs, h,
  my(limb = asin(re / (re + h)));
  foreach([[0, f64(limb / 5)], [f64(3/10 * limb), f64(limb / 20)], [f64(-limb / 5), f64(limb / 10)], [0, f64(limb - 10^-9)], [f64(limb / 2), f64(limb / 2 - 10^-9)]], g,
    my(e0 = g[1], al = g[2], lo = re * lam(re, h, e0 - al), hi = re * lam(re, h, e0 + al), S = [0, 0, re + h], P);
    foreach([e0 - al, e0 + al], eta,
      if(abs(eta) < limb,
        P = hit_sphere(S, [sin(eta), 0, -cos(eta)], re);
        w = max(w, abs(sign(eta) * acos(P[3] / re) - lam(re, h, eta)))));
    listput(swath_rows, row([re, h, e0, al, f64(lo), f64(hi), f64(hi - lo)])))));
chk("swath_edge_is_the_central_angle_of_the_hit", w, 10^-50);
\\ flat Earth: R lam(eta) -> h tan(eta) as R grows
my(R = 10^40, h = 700000, eta = 1/2);
chk("swath_edge_flat_earth_limit", R * lam(R, h, eta) / (h * tan(eta)) - 1, 10^-30);
}

/* ---- (d) the MTF parts and the camera equation ---- */
overlap(nu) = my(c = 1/2 - nu / 2); 2 * intnum(x = 0, c, 2 * sqrt(1/4 - (x + nu / 2)^2)) / (Pi / 4);
{
my(w = 0);
foreach([1/10, 1/4, 1/2, 3/4, 9/10, 99/100], nu, w = max(w, abs(overlap(nu) - pupil(nu))));
chk("pupil_mtf_is_the_disc_overlap", w, 10^-40);
chk("pupil_mtf_at_zero_and_cutoff", abs(pupil(0) - 1) + abs(pupil(1)), 10^-55);
w = 0;
foreach([[3, 1/7], [1/2, 1], [17, 3/100]], g, my(f = g[1], s = g[2]);
  w = max(w, abs(intnum(y = -s / 2, s / 2, cos(2 * Pi * f * y) / s) - sin(Pi * s * f) / (Pi * s * f))));
chk("box_mtf_is_its_fourier_integral", w, 10^-45);
w = 0;
foreach([[3, 1/7], [1/2, 1], [17, 3/100]], g, my(f = g[1], s = g[2]);
  w = max(w, abs(2 * intnum(y = 0, [oo, 1 / s], exp(-y^2 / (2 * s^2)) * cos(2 * Pi * f * y)) / (s * sqrt(2 * Pi)) - jit(f, s))));
chk("jitter_mtf_is_its_fourier_integral", w, 10^-40);
w = 0;
foreach([[1, 2], [3/10, 1/40], [5, 1]], g, my(F = g[1], D = g[2]);
  w = max(w, abs(intnum(r = 0, D / 2, 2 * Pi * r * F^2 / (F^2 + r^2)^2) - Pi / (1 + 4 * (F / D)^2))));
chk("camera_equation_is_the_irradiance_integral", w, 10^-45);
}

/* ---- (e) the rows ---- */
{
mtf_rows = List();
foreach([1, 2^17], fc,
  foreach([0, 1/8, 1/4, f64(1/3), 1/2, f64(51/100), f64(54/100), f64(6/10), 3/4, 7/8, f64(99/100),
           1 - 2^-10, 1 - 2^-20, 1 - 2^-40, 1 - 2^-52, 1, 5/4], nu,
    listput(mtf_rows, row([nu * fc, fc, f64(pupil(nu))]))));
box_rows = List();
foreach([[0, f64(65/10 * 10^-6)], [f64(10^4), f64(65/10 * 10^-6)], [f64(1/(2 * 65/10 * 10^-6)), f64(65/10 * 10^-6)],
         [f64(1/(65/10 * 10^-6)), f64(65/10 * 10^-6)], [f64(23 * 10^4), f64(65/10 * 10^-6)], [f64(7 * 10^4), 0],
         [f64(7 * 10^4), f64(3 * 10^-6)], [f64(7 * 10^4), f64(4 * 10^-5)]], g,
  listput(box_rows, row([g[1], g[2], f64(boxm(g[1], g[2]))])));
jit_rows = List();
foreach([[0, f64(10^-6)], [f64(10^4), 0], [f64(10^4), f64(2 * 10^-6)], [f64(76923), f64(13 * 10^-7)], [f64(3 * 10^5), f64(3 * 10^-6)]], g,
  listput(jit_rows, row([g[1], g[2], f64(jit(g[1], g[2]))])));
snr_rows = List();
foreach([[100, f64(65/100 * 10^-6), 8, f64(65/10 * 10^-6), f64(8/10), f64(6/10), f64(10^-3), 50, 30],
         [f64(225/10), f64(55/100 * 10^-6), f64(56/10), f64(55/10 * 10^-6), f64(7/10), f64(75/100), f64(15 * 10^-5), 0, 0],
         [0, f64(45/100 * 10^-6), 4, f64(10^-5), 1, 1, f64(2 * 10^-3), 200, 12],
         [f64(3/1000), f64(9 * 10^-6), f64(17/10), f64(15 * 10^-6), f64(6/10), f64(7/10), f64(10^-2), f64(4 * 10^4), 90]], g,
  my(S = electrons(g[1], g[2], g[3], g[4], g[5], g[6], g[7]), v = S + g[8] * g[7] + g[9]^2);
  listput(snr_rows, row(concat(g, [f64(S), f64(sqrt(v)), f64(S / sqrt(v))]))));
}
print("gsd rows (re, h, eta, ifov, cross, along, slant, incidence): ", #gsd_rows);
foreach(gsd_rows, s, print(s));
print("displacement rows (u, n, rho, offset, out): ", #disp_rows);
foreach(disp_rows, s, print(s));
print("swath rows (re, h, eta0, alpha, lower, upper, width): ", #swath_rows);
foreach(swath_rows, s, print(s));
print("pupil rows (frequency, cutoff, mtf): ", #mtf_rows);
foreach(mtf_rows, s, print(s));
print("box rows (frequency, width, mtf): ", #box_rows);
foreach(box_rows, s, print(s));
print("jitter rows (frequency, sigma, mtf): ", #jit_rows);
foreach(jit_rows, s, print(s));
print("snr rows (radiance, wavelength, N, pitch, transmission, qe, t, dark, read, signal, noise, snr): ", #snr_rows);
foreach(snr_rows, s, print(s));
{
  my(file = "crates/spacelab-sensors/tests/design_gates.rs", text, missing = 0, have = Map());
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach([gsd_rows, disp_rows, swath_rows, mtf_rows, box_rows, jit_rows, snr_rows], L,
    foreach(L, s, if(!mapisdefined(have, s), missing++)));
  chk("every_optical_row_is_in_tests_design_gates_rs_verbatim", missing, 1/2);
}
