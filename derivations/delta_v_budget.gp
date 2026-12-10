\\ Second engine for delta_v_budget.mac: the Δv budget items of
\\ `crates/spacelab-propagation/src/delta_v.rs` and Edelbaum's spiral of
\\ `crates/spacelab-astro/src/lowthrust.rs` at 60 digits, by routes that share none of their closed
\\ forms.
\\
\\ (a) Hohmann and de-orbit: each burn is the circular speed against the transfer ellipse's speed
\\     h/r, h = sqrt(2 mu rp ra/(rp + ra)) its angular momentum (not vis-viva, not the
\\     rationalised form).
\\ (b) A plane change: the norm of v - R1(di) v for v = (0, sqrt(mu/a), 0) at the node.
\\ (c) Plane spreading: the drift axis as the root, by solve(), of
\\     W'(a) - W'(a0) - dW/T = 0 with W'(a) = -(3/2) sqrt(mu/a^3) J2 (R/a)^2 cos i written as a
\\     product; the time for a given drift axis as dW over that difference.
\\ (d) Phasing: the phasing axis as the root of the defining condition 2 pi k - n0 k P(a) = th,
\\     P(a) = 2 pi sqrt(a^3/mu) the period, and the burns by (a).
\\ (e) Drag make-up: the drag acceleration (1/2) rho B mu/a.
\\ (f) Edelbaum: the initial yaw b0 as the root of V0 sin b0 = V1 sin(b0 + pi di/2), and dv = f t
\\     by intnum of c/sin(b)^2 from b0 to b1 (c = V0 sin b0) -- the yaw family, not the closed form.
\\
\\ It also checks the limits on the shipped forms at 60 digits: the Hohmann pair against n da/2
\\ (ratio -> 1), the plane spread's T dv against 2 n0 a0 |dW|/(7 |W'(a0)|), phasing's dv t
\\ against (2/3) a0 |th| as k grows, and the phase gained against t (n_ph - n0). It prints the rows
\\ tests/delta_v.rs and src/lowthrust.rs hold the f64 code to, each on exact binary64 inputs, and
\\ checks each row is in its file verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/delta_v_budget.gp </dev/null
default(realprecision, 60);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));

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

mu = 398600441800000;
Re = 6378137;
J2 = f64(108262668 / 10^11);
deg(x) = f64(x * Pi / 180);

\\ ---- (a) burns from the angular momentum ----
hmom(p, q) = sqrt(2 * mu * p * q / (p + q));
burn(r, p, q) = abs(hmom(p, q) / r - sqrt(mu / r));
hoh1(r1, r2) = burn(r1, r1, r2);
hoh2(r1, r2) = burn(r2, r1, r2);
htime(r1, r2) = Pi * sqrt(((r1 + r2) / 2)^3 / mu);
\\ the shipped closed forms, for the agreement checks only
vc(r) = sqrt(mu / r);
hoh1_c(r1, r2) = vc(r1) * abs(r2 - r1) / ((r1 + r2) * (sqrt(2 * r2 / (r1 + r2)) + 1));
hoh2_c(r1, r2) = vc(r2) * abs(r2 - r1) / ((r1 + r2) * (1 + sqrt(2 * r1 / (r1 + r2))));
hrows = List();
{
  my(worst = 0);
  foreach([[6878137, 6928137], [6928137, 6678137], [6678137, 42164137], [7000000, 7000000.5]], c,
    my(r1 = f64(c[1]), r2 = f64(c[2]));
    worst = max(worst, abs(hoh1(r1, r2) - hoh1_c(r1, r2)) + abs(hoh2(r1, r2) - hoh2_c(r1, r2)));
    listput(hrows, Strprintf("    (%s, %s, %s, %s, %s),", lit(r1), lit(r2), lit(f64(hoh1(r1, r2))),
      lit(f64(hoh2(r1, r2))), lit(f64(htime(r1, r2))))));
  chk("hohmann_closed_form_is_the_angular_momentum_route", worst, 1e-50);
  my(a = 6878137, n = sqrt(mu / a^3), r = (hoh1(a, a + 10^-12) + hoh2(a, a + 10^-12)) / (n * 10^-12 / 2));
  chk("hohmann_small_limit_is_gauss", r - 1, 1e-17);
}

\\ ---- (b) plane change ----
rot1(t) = [1, 0, 0; 0, cos(t), -sin(t); 0, sin(t), cos(t)];
chord(a, di) = my(v = [0, sqrt(mu / a), 0]~, w = rot1(di) * v - v); sqrt(w~ * w);
irows = List();
{
  my(worst = 0);
  foreach([[6878137, deg(1/10)], [7078137, -deg(98)], [42164137, f64(Pi)], [6678137, f64(10^-9)]], c,
    my(a = f64(c[1]), di = c[2]);
    worst = max(worst, abs(chord(a, di) - 2 * vc(a) * sin(abs(di) / 2)));
    listput(irows, Strprintf("    (%s, %s, %s),", lit(a), lit(di), lit(f64(chord(a, di))))));
  chk("plane_change_closed_form_is_the_rotated_chord", worst, 1e-50);
}

\\ ---- (c) plane spreading ----
wdot(a, i) = -3/2 * sqrt(mu / a^3) * J2 * (Re / a)^2 * cos(i);
drift(a0, i, dW, T) = solve(a = Re, 100 * a0, wdot(a, i) - wdot(a0, i) - dW / T);
srows = List();
trows = List();
day = 86400;
{
  foreach([[6878137, deg(53), deg(10), 20 * day], [6878137, deg(53), -deg(5), 30 * day],
           [6978137, deg(974/10), deg(10), 60 * day], [6878137, deg(53), deg(1/100), 1000 * day]], c,
    my(a0 = f64(c[1]), i = c[2], dW = c[3], T = f64(c[4]), ad = drift(a0, i, dW, T));
    listput(srows, Strprintf("    (%s, %s, %s, %s, %s, %s),", lit(a0), lit(i), lit(dW), lit(T),
      lit(f64(ad)), lit(f64(2 * (hoh1(a0, ad) + hoh2(a0, ad)))))));
  foreach([[6878137, deg(53), deg(10), 6978137], [6878137, deg(53), deg(-5), 6778137],
           [7078137, deg(974/10), deg(2), 7058137]], c,
    my(a0 = f64(c[1]), i = c[2], dW = c[3], ad = f64(c[4]), T = dW / (wdot(ad, i) - wdot(a0, i)));
    listput(trows, Strprintf("    (%s, %s, %s, %s, %s, %s),", lit(a0), lit(i), lit(dW), lit(ad),
      lit(f64(T)), lit(f64(2 * (hoh1(a0, ad) + hoh2(a0, ad)))))));
  \\ the asymptote T dv -> 2 n0 a0 |dW| / (7 |W'(a0)|)
  my(a0 = 6878137, i = deg(53), dW = deg(10), T = 10^20, ad = drift(a0, i, dW, T),
     want = 2 * sqrt(mu / a0^3) * a0 * dW / (7 * abs(wdot(a0, i))));
  chk("plane_spread_asymptote", T * 2 * (hoh1(a0, ad) + hoh2(a0, ad)) / want - 1, 1e-14);
}

\\ ---- (d) phasing ----
period(a) = 2 * Pi * sqrt(a^3 / mu);
phase_axis(a0, th, k) = solve(a = a0 / 2 + 1/10^30, 4 * a0, 2 * Pi * k - sqrt(mu / a0^3) * k * period(a) - th);
prows = List();
{
  my(worst = 0);
  foreach([[6878137, deg(10), 1], [6878137, deg(30), 5], [6878137, -deg(45), 3], [7078137, f64(10^-6), 1]], c,
    my(a0 = f64(c[1]), th = c[2], k = c[3], ap = phase_axis(a0, th, k), other = 2 * ap - a0, t = k * period(ap),
       dv = 2 * burn(a0, min(a0, other), max(a0, other)));
    \\ the phase gained is the time times the mean-motion difference
    worst = max(worst, abs(t * (sqrt(mu / ap^3) - sqrt(mu / a0^3)) - th));
    listput(prows, Strprintf("    (%s, %s, %d, %s, %s, %s, %s),", lit(a0), lit(th), k, lit(f64(ap)),
      lit(f64(other)), lit(f64(dv)), lit(f64(t)))));
  chk("phase_gained_is_time_times_mean_motion_difference", worst, 1e-45);
  my(a0 = 6878137, th = deg(30), k = 10^8, ap = phase_axis(a0, th, k), other = 2 * ap - a0,
     dv = 2 * burn(a0, other, a0));
  chk("phasing_asymptote", dv * k * period(ap) / (2/3 * a0 * th) - 1, 1e-6);
  my(a0 = 6878137, d = 10^-20, t = deg(1) / (sqrt(mu / (a0 + d)^3) - sqrt(mu / a0^3)));
  chk("phasing_time_against_da", deg(1) / (t * d) / (-3/2 * sqrt(mu / a0^3) / a0) - 1, 1e-18);
}

\\ ---- (e) drag make-up ----
drows = List();
{
  foreach([[6778137, 3 / 10^12, 22 / 1000], [6878137, 1 / 10^12, 1 / 100]], c,
    my(a = f64(c[1]), rho = f64(c[2]), B = f64(c[3]));
    listput(drows, Strprintf("    (%s, %s, %s, %s),", lit(a), lit(rho), lit(B), lit(f64(rho * B * mu / a / 2)))));
}

\\ ---- de-orbit ----
orows = List();
{
  foreach([[6878137, 6428137], [6928137, 6928137], [42164137, 6478137]], c,
    my(a0 = f64(c[1]), rp = f64(c[2]));
    listput(orows, Strprintf("    (%s, %s, %s),", lit(a0), lit(rp), lit(f64(if(rp == a0, 0, burn(a0, rp, a0)))))));
}

\\ ---- (f) Edelbaum ----
edel(V0, V1, di) = {
  my(phi = Pi * abs(di) / 2, b0, c);
  b0 = solve(b = 10^-40, Pi - phi - 10^-40, V0 * sin(b) - V1 * sin(b + phi));
  c = V0 * sin(b0);
  intnum(b = b0, b0 + phi, c / sin(b)^2);
}
erows = List();
{
  my(worst = 0);
  foreach([[7726, f64(30746/10), deg(285/10)], [f64(76126/10), f64(76126/10), deg(10)],
           [f64(78/10), f64(307/100), f64(19/10)], [1, f64(1/2), f64(3/10)]], c,
    my(V0 = f64(c[1]), V1 = f64(c[2]), di = c[3], dv = edel(V0, V1, di));
    worst = max(worst, abs(dv - sqrt(V0^2 - 2 * V0 * V1 * cos(Pi * di / 2) + V1^2)));
    listput(erows, Strprintf("        (%s, %s, %s, %s),", lit(V0), lit(V1), lit(di), lit(f64(dv)))));
  chk("edelbaum_closed_form_is_the_integrated_yaw_family", worst, 1e-40);
}

print("hohmann rows (r1, r2, first, second, time):"); foreach(hrows, s, print(s));
print("inclination rows (a, di, dv):"); foreach(irows, s, print(s));
print("plane spread by time rows (a0, i, dW, T, drift axis, dv):"); foreach(srows, s, print(s));
print("plane spread by drift orbit rows (a0, i, dW, drift axis, T, dv):"); foreach(trows, s, print(s));
print("phasing rows (a0, phase, k, axis, other apsis, dv, time):"); foreach(prows, s, print(s));
print("drag make-up rows (a, rho, B, dv per s):"); foreach(drows, s, print(s));
print("de-orbit rows (a0, rp, dv):"); foreach(orows, s, print(s));
print("edelbaum rows (V0, V1, di, dv):"); foreach(erows, s, print(s));
verbatim(file, rows) = {
  my(text, have = Map(), missing = 0);
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach(rows, s, if(!mapisdefined(have, s), missing++));
  missing;
}
{
  chk("every_row_is_in_tests_delta_v_rs_verbatim",
      verbatim("crates/spacelab-propagation/tests/delta_v.rs",
               concat([Vec(hrows), Vec(irows), Vec(srows), Vec(trows), Vec(prows), Vec(drows), Vec(orows)])), 1/2);
  chk("every_row_is_in_src_lowthrust_rs_verbatim",
      verbatim("crates/spacelab-astro/src/lowthrust.rs", Vec(erows)), 1/2);
}
