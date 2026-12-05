\\ Second engine for launch_injection.mac: the launch geometry of
\\ `crates/spacelab-propagation/src/launch.rs` at 60 digits, by methods that share nothing with it.
\\
\\ (a) The triangle by root finding: the site's argument of latitude u is the root of
\\     sin(u) sin(i) = sin(phi) on the pass's half of the orbit (solve()); the orbit point and its
\\     direction of motion come from the rotation matrices R3(W) R1(i); the offset is the point's
\\     right ascension minus W, the azimuth the angle of the motion from the local north towards the
\\     east. Against the closed forms atan2(cos i, c), atan2(sin(phi) cos i, c), atan2(sin phi, c).
\\ (b) Reachability on a grid: the orbit reaches latitude phi exactly when |sin phi| <= sin i (its
\\     highest latitude is min(i, pi - i)), against |phi| <= i <= pi - |phi| and the radicand's sign.
\\ (c) The ground-relative azimuth and speed from 3-vectors: v_I - w x r, against the closed form.
\\ (d) The J2 node rate's partials and Hessian diagonal by derivnum, against the closed forms.
\\ (e) The lifetime's sensitivity: T(a0) by intnum of 1/(rho B sqrt(mu a)) from the re-entry
\\     radius, differentiated by derivnum, against 1/(rho(a0) B sqrt(mu a0)) and its second
\\     derivative (1/H - 1/(2 a0)) dT/da0.
\\
\\ It prints the rows `tests/launch.rs` holds the f64 code to, each on exact binary64 inputs: the
\\ sites' geocentric latitudes from their cited geodetic coordinates (tan phi' = (1 - f)^2 tan phi
\\ on the WGS 84 ellipsoid), the target inclinations, the launch instants' UT1 day fractions, and
\\ the dispersion cases; and checks that each row is in that file verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/launch_injection.gp </dev/null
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

rot3(t) = [cos(t), -sin(t), 0; sin(t), cos(t), 0; 0, 0, 1];
rot1(t) = [1, 0, 0; 0, cos(t), -sin(t); 0, sin(t), cos(t)];
orbpos(W, i, u) = rot3(W) * rot1(i) * [cos(u), sin(u), 0]~;
orbdir(W, i, u) = rot3(W) * rot1(i) * [-sin(u), cos(u), 0]~;
wrap(x) = x - 2 * Pi * floor(x / (2 * Pi));
wrapc(x) = x - 2 * Pi * round(x / (2 * Pi));
east(al) = [-sin(al), cos(al), 0]~;
north(f, al) = [-sin(f) * cos(al), -sin(f) * sin(al), cos(f)]~;
dot3(p, q) = p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
cross3(p, q) = [p[2] * q[3] - p[3] * q[2], p[3] * q[1] - p[1] * q[3], p[1] * q[2] - p[2] * q[1]]~;

\\ The shipped closed forms (exact): the signed radicand root and the three atan2s.
rad(f, i, asc) = (2 * asc - 1) * sqrt(sin(i - abs(f)) * sin(i + abs(f)));
az_c(f, i, asc) = wrap(arg(rad(f, i, asc) + I * cos(i)));
off_c(f, i, asc) = arg(rad(f, i, asc) + I * sin(f) * cos(i));
ulat_c(f, i, asc) = arg(rad(f, i, asc) + I * sin(f));

\\ The engine's route: u from the defining equation on the pass's half-orbit.
uroot(f, i, asc) = {
  if(asc, solve(u = -Pi / 2, Pi / 2, sin(u) * sin(i) - sin(f)),
          solve(u = Pi / 2, 3 * Pi / 2, sin(u) * sin(i) - sin(f)));
}
engine(W, f, i, asc) = {
  my(u = uroot(f, i, asc), p = orbpos(W, i, u), t = orbdir(W, i, u), al, e, n);
  al = arg(p[1] + I * p[2]);
  e = east(al); n = north(f, al);
  [wrap(arg(dot3(t, n) + I * dot3(t, e))), wrapc(al - W), wrapc(u), p[3] - sin(f)];
}

\\ ---- (a) The triangle --------------------------------------------------------------------------
{
  my(worst = [0, 0, 0, 0], s = 20261125);
  setrand(s);
  for(k = 1, 400,
    my(f = (random(2^60) / 2^60 - 1/2) * Pi * 0.98, i, W = random(2^60) / 2^60 * 2 * Pi, asc = k % 2, g);
    \\ an inclination strictly inside the reachable range [|f|, pi - |f|]
    i = abs(f) + (random(2^60) / 2^60) * (Pi - 2 * abs(f));
    g = engine(W, f, i, asc);
    worst[1] = max(worst[1], abs(wrapc(g[1] - az_c(f, i, asc))));
    worst[2] = max(worst[2], abs(wrapc(g[2] - off_c(f, i, asc))));
    worst[3] = max(worst[3], abs(wrapc(g[3] - ulat_c(f, i, asc))));
    worst[4] = max(worst[4], abs(g[4])));
  chk("azimuth_is_the_direction_of_motion_at_the_root", worst[1], 1e-50);
  chk("node_offset_is_the_right_ascension_at_the_root", worst[2], 1e-50);
  chk("argument_of_latitude_is_the_root", worst[3], 1e-50);
  chk("the_root_is_at_the_site_latitude", worst[4], 1e-50);
}
\\ sin(Az) cos(phi) = cos(i), the textbook relation, on the same draws
{
  my(worst = 0);
  setrand(7);
  for(k = 1, 200,
    my(f = (random(2^60) / 2^60 - 1/2) * Pi * 0.98, i, asc = k % 2);
    i = abs(f) + (random(2^60) / 2^60) * (Pi - 2 * abs(f));
    worst = max(worst, abs(sin(az_c(f, i, asc)) * cos(f) - cos(i))));
  chk("sin_azimuth_cos_phi_is_cos_i", worst, 1e-55);
}
\\ G3: the equator and i = 0 give due east; a polar orbit 0 and pi; the tangency due east
chk("equatorial_site_equatorial_orbit_is_due_east", az_c(0, 0, 1) - Pi / 2, 1e-55);
{
  chk("polar_orbit_ascending_is_due_north",
      vecmax(apply(f -> abs(wrapc(az_c(f, Pi / 2, 1))), [0, 1/3, -1/2, 3/2])), 1e-55);
  chk("polar_orbit_descending_is_due_south",
      vecmax(apply(f -> abs(az_c(f, Pi / 2, 0) - Pi), [0, 1/3, -1/2, 3/2])), 1e-55);
}
chk("kennedy_at_its_own_latitude_is_due_east", az_c(285 * Pi / 1800, 285 * Pi / 1800, 1) - Pi / 2, 1e-55);

\\ The code's PI_TAIL: pi minus the double PI, to the nearest double.
chk("pi_tail_is_the_double_nearest_pi_minus_PI", f64(Pi - f64(Pi)) - f64(1.2246467991473532e-16), 1e-300);

\\ ---- (b) Reachability --------------------------------------------------------------------------
{
  my(miss = 0);
  for(k = -40, 40, for(m = 0, 80,
    my(f = (k + 1/3) * Pi / 82, i = (m + 1/7) * Pi / 81, reaches, closed, radicand);
    reaches = abs(sin(f)) <= sin(i);
    closed = abs(f) <= i && i + abs(f) <= Pi;
    radicand = sin(i - abs(f)) * sin(i + abs(f)) >= 0;
    if(reaches != closed || closed != radicand, miss++)));
  chk("reachable_exactly_when_abs_phi_le_i_le_pi_minus_abs_phi", miss, 1/2);
}

\\ ---- (c) The velocity over the rotating ground --------------------------------------------------
{
  my(worst = [0, 0]);
  setrand(11);
  for(k = 1, 200,
    my(f = (random(2^60) / 2^60 - 1/2) * Pi * 0.98, al = random(2^60) / 2^60 * 2 * Pi,
       A = random(2^60) / 2^60 * 2 * Pi, v = 7000 + random(2000), r = 6378137 + random(10^6),
       w = 7292115 / 10^11, s, vi, vr, e, n);
    s = cos(f) * [cos(al), sin(al), 0]~ + [0, 0, sin(f)]~;
    e = east(al); n = north(f, al);
    vi = v * (sin(A) * e + cos(A) * n);
    vr = vi - cross3([0, 0, w]~, r * s);
    worst[1] = max(worst[1], abs(wrapc(wrap(arg(dot3(vr, n) + I * dot3(vr, e)))
                                       - wrap(arg(v * cos(A) + I * (v * sin(A) - w * r * cos(f)))))));
    worst[2] = max(worst[2], abs(sqrt(dot3(vr, vr))
                                 - sqrt((v * cos(A))^2 + (v * sin(A) - w * r * cos(f))^2))));
  chk("ground_relative_azimuth_from_three_vectors", worst[1], 1e-50);
  chk("ground_relative_speed_from_three_vectors", worst[2], 1e-45);
}

\\ ---- (d) The J2 node rate's partials -------------------------------------------------------------
\\ the doubles the tests pass: mu and Re are integers, J2 the double nearest 1.08262668e-3
mu = 3986004418 * 10^5; Re = 6378137; J2 = f64(108262668 / 10^11);
wdot(a, e, i) = -3/2 * sqrt(mu / a^3) * J2 * (Re / (a * (1 - e^2)))^2 * cos(i);
wa(a, e, i) = -7/2 * wdot(a, e, i) / a;
we(a, e, i) = 4 * e * wdot(a, e, i) / (1 - e^2);
wi(a, e, i) = 3/2 * sqrt(mu / a^3) * J2 * (Re / (a * (1 - e^2)))^2 * sin(i);
{
  my(worst = 0, worst2 = 0);
  foreach([[7078137, 0, 17/10], [6878137, 1/1000, 9/10], [7578137, 1/10, 2], [26560000, 7/10, 11/10]], c,
    my(a = c[1], e = c[2], i = c[3], w = wdot(a, e, i));
    worst = max(worst, abs(derivnum(x = a, wdot(x, e, i)) / wa(a, e, i) - 1));
    if(e > 0, worst = max(worst, abs(derivnum(x = e, wdot(a, x, i)) / we(a, e, i) - 1)));
    worst = max(worst, abs(derivnum(x = i, wdot(a, e, x)) / wi(a, e, i) - 1));
    worst2 = max(worst2, abs(derivnum(x = a, wdot(x, e, i), 2) / (63/4 * w / a^2) - 1));
    worst2 = max(worst2, abs(derivnum(x = e, wdot(a, x, i), 2) / (4 * (1 + 5 * e^2) / (1 - e^2)^2 * w) - 1));
    worst2 = max(worst2, abs(derivnum(x = i, wdot(a, e, x), 2) / (-w) - 1)));
  chk("node_rate_partials_by_numerical_differentiation", worst, 1e-40);
  chk("node_rate_hessian_diagonal_by_numerical_differentiation", worst2, 1e-30);
}

\\ ---- (e) The lifetime's sensitivity ---------------------------------------------------------------
{
  my(rho0 = 2 / 10^11, r0 = Re + 400000, H = 60000, B = 44 / 1000, are = Re + 120000, rho, life, d1, d2,
     worst = 0, worst2 = 0);
  \\ an arrow's body runs to the end of the sequence, so each closure is parenthesised
  rho = (x -> rho0 * exp(-(x - r0) / H));
  life = (x -> intnum(y = are, x, 1 / (rho(y) * B * sqrt(mu * y))));
  foreach([Re + 300000, Re + 400000, Re + 550000], a0,
    d1 = derivnum(x = a0, life(x));
    d2 = derivnum(x = a0, life(x), 2);
    worst = max(worst, abs(d1 * rho(a0) * B * sqrt(mu * a0) - 1));
    worst2 = max(worst2, abs(d2 / ((1 / H - 1 / (2 * a0)) * d1) - 1)));
  chk("lifetime_derivative_is_one_over_the_decay_rate", worst, 1e-35);
  chk("lifetime_second_derivative_by_numerical_differentiation", worst2, 1e-25);
}

\\ ---- The rows `tests/launch.rs` holds the code to ------------------------------------------------
\\ Geodetic coordinates (degrees, minutes, seconds; north and east positive), each as cited in
\\ tests/launch.rs, and the target inclinations (degrees) each site is tried at.
dms(d, m, s) = d + m / 60 + s / 3600;
flat = 1 / (298257223563 / 10^9);
geocentric(lat_deg) = atan((1 - flat)^2 * tan(lat_deg * Pi / 180));
{
sites = [
  ["kennedy_lc39a", dms(28, 36, 30), -dms(80, 36, 16), [285/10, 5164/100, 90, 9740/100]],
  ["baikonur_31", dms(45, 59, 46), dms(63, 33, 51), [5164/100, 6340/100, 9760/100, 1323/10]],
  ["kourou_ela3", dms(5, 13, 56), -dms(52, 46, 32), [6, 2850/100, 9800/100, 17450/100]],
  ["vandenberg_slc4", dms(34, 37, 59), -dms(120, 36, 47), [70, 90, 9740/100, 140]],
  ["mahia_lc1", -dms(39, 15, 39), dms(177, 51, 57), [45, 9750/100, 120, 140]]
];
}
rows = List();
{
  foreach(sites, st,
    my(f = f64(geocentric(st[2])), incs);
    \\ the target inclinations, and both tangencies approached to 1e-9 rad: due east and due west
    incs = concat(apply(deg -> f64(deg * Pi / 180), st[4]), [f64(abs(f) + 10^-9), f64(Pi - abs(f) - 10^-9)]);
    foreach(incs, i,
      if(abs(f) <= i && i + abs(f) <= Pi,
        listput(rows, Strprintf("    (%s, %s, %s, %s, %s, %s, %s),", lit(f), lit(i),
          lit(f64(az_c(f, i, 1))), lit(f64(az_c(f, i, 0))), lit(f64(off_c(f, i, 1))),
          lit(f64(off_c(f, i, 0))), lit(f64(ulat_c(f, i, 1))))))));
}
\\ The sites' geocentric latitudes and east longitudes as the doubles the tests pass.
srows = List();
{
  foreach(sites, st,
    listput(srows, Strprintf("    (\"%s\", %s, %s),", st[1], lit(f64(geocentric(st[2]))), lit(f64(st[3] * Pi / 180)))));
}
\\ Local time of the node from the launch instant: (latitude, longitude, inclination, UT1 ns since
\\ J2000, ascending LTAN h, descending LTAN h), the day fraction as the code forms it.
ltan_c(f, lam, i, asc, fr) = {
  my(h = 12 + 24 * fr + (lam - off_c(f, i, asc)) * 12 / Pi);
  h - 24 * floor(h / 24);
}
lrows = List();
{
  foreach([[4, 9740/100, 845078400 * 10^9 + 66600 * 10^9], [2, 5164/100, 848275200 * 10^9 + 12345678901234],
           [5, 9750/100, 851731200 * 10^9 + 81000 * 10^9 + 1], [3, 6, 0]], c,
    my(st = sites[c[1]], f = f64(geocentric(st[2])), lam = f64(st[3] * Pi / 180), i = f64(c[2] * Pi / 180),
       ns = c[3], rem = ns % (86400 * 10^9), fr = f64(rem / (86400 * 10^9)));
    listput(lrows, Strprintf("    (%s, %s, %s, %d, %s, %s),", lit(f), lit(lam), lit(i), ns,
      lit(f64(ltan_c(f, lam, i, 1, fr))), lit(f64(ltan_c(f, lam, i, 0, fr))))));
}
\\ The first-order maps: (a, e, i, elapsed s, d LTAN / d(a, e, i, W) in h per m, 1, rad, rad).
year = 36525 * 864;
drows = List();
{
  foreach([[7078137, 0, f64(98186 * Pi / 180000)], [7078137, 1/1000, f64(98186 * Pi / 180000)],
           [6928137, 0, f64(5164 * Pi / 18000)]], c,
    my(a = c[1], e = f64(c[2]), i = c[3], t = year, k = 12 / Pi);
    listput(drows, Strprintf("    (%s, %s, %s, %s, [%s, %s, %s, %s]),", lit(a), lit(e), lit(i), lit(t),
      lit(f64(k * t * wa(a, e, i))), lit(f64(k * t * we(a, e, i))), lit(f64(k * t * wi(a, e, i))), lit(f64(k)))));
}
\\ (a0, rho0, B, dT/da0 s per m) for the circular decay.
trows = List();
{
  foreach([[6878137, 2 / 10^12, 44 / 1000], [6678137, 5 / 10^11, 1 / 100]], c,
    my(a0 = c[1], rho0 = f64(c[2]), B = f64(c[3]));
    listput(trows, Strprintf("    (%s, %s, %s, %s),", lit(a0), lit(rho0), lit(B), lit(f64(1 / (rho0 * B * sqrt(mu * a0)))))));
}
print("azimuth rows (latitude, inclination, az ascending, az descending, offset ascending, offset descending, u ascending):");
foreach(rows, s, print(s));
print("site rows (name, geocentric latitude, east longitude):");
foreach(srows, s, print(s));
print("local time rows (latitude, longitude, inclination, UT1 ns since J2000, LTAN ascending, LTAN descending):");
foreach(lrows, s, print(s));
print("local time map rows (a, e, i, t, d LTAN / d(a, e, i, node)):");
foreach(drows, s, print(s));
print("lifetime rows (a0, rho0, B, dT/da0):");
foreach(trows, s, print(s));
{
  my(file = "crates/spacelab-propagation/tests/launch.rs", text, missing = 0, have = Map());
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach(concat([Vec(rows), Vec(srows), Vec(lrows), Vec(drows), Vec(trows)]), s, if(!mapisdefined(have, s), missing++));
  chk("every_row_is_in_tests_launch_rs_verbatim", missing, 1/2);
}
