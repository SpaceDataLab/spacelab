\\ Second engine for long_run_scenario.mac: the chain `crates/spacelab-scenario/src/run.rs` follows
\\ from a circular orbit's elements to the torus of `long_run_coverage`, at 60 digits on doubles,
\\ by routes that share nothing with the code but the definitions.
\\
\\ (a) For planes turned by a rotation M = R3(a) R1(b) R3(c) into the Earth-fixed frame, prograde
\\     and retrograde: the inclination atan2(|n_xy|, n_z), the node longitude atan2(n_x, -n_y) and
\\     u = atan2((n x N).r, N.r) the runner reads rebuild the turned position as
\\     R3(L) R1(i') (cos u, sin u, 0), and the normal from the elements is r(0) x r(pi/2).
\\ (b) The track over time: a plane fixed inertially (two-body), the satellite moving at u' and the
\\     Earth turning at omega_E about the Earth-fixed pole, against the torus R3(L0 - kappa (u - u0))
\\     R1(i')(cos u, sin u, 0), kappa = omega_E/u', over a day; and with a regressing node when the
\\     poles coincide, kappa = (omega_E - Omega')/u'.
\\ (c) When they do not, the node turning about a pole tilted b from the Earth's: the inclination to
\\     the Earth's equator stays within b of the inclination to the inertial one over a nodal cycle,
\\     and comes within 1e-6 b of both ends: the assumption the output states.
\\ (d) The ground offset on a repeat cycle at the u0 of each branch, the same modulo the slot, and
\\     the drift tolerance 1/(10 Np^2) a tenth of a slot over the cycle.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/long_run_scenario.gp </dev/null
default(realprecision, 60);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));

R3(t) = [cos(t), -sin(t), 0; sin(t), cos(t), 0; 0, 0, 1];
R1(t) = [1, 0, 0; 0, cos(t), -sin(t); 0, sin(t), cos(t)];
cross(p, q) = [p[2]*q[3] - p[3]*q[2], p[3]*q[1] - p[1]*q[3], p[1]*q[2] - p[2]*q[1]]~;
dot(p, q) = sum(k = 1, 3, p[k] * q[k]);
nrm(p) = sqrt(dot(p, p));
deg(x) = f64(x * Pi / 180);
\\ the plane of inclination i, node om, at argument of latitude u
pos(i, om, u) = R3(om) * R1(i) * [cos(u), sin(u), 0]~;
normal(i, om) = [sin(i) * sin(om), -sin(i) * cos(om), cos(i)]~;
\\ what the runner reads from a turned normal n and position p: [i', L, u]
reads(n, p) = {
  my(ip = atan2(sqrt(n[1]^2 + n[2]^2), n[3]), L = atan2(n[1], -n[2]), N = [cos(L), sin(L), 0]~);
  [ip, L, atan2(dot(cross(n, N), p), dot(N, p))];
}
atan2(y, x) = arg(x + I * y);

\\ ---- (a) the plane's reading ----
{
  my(worst = 0, worstn = 0);
  foreach([[51.6, 40, 75], [97.8, 300, 200], [143, 10, 359], [5, 170, 1]], e,
    my(i = deg(e[1]), om = deg(e[2]), u = deg(e[3]));
    foreach([[0.3, 0.0026, 1.7], [-2, 0.4, 0.9], [0, 0, 0]], m,
      my(M = R3(m[1]) * R1(m[2]) * R3(m[3]), p = M * pos(i, om, u), n = M * normal(i, om), x);
      worstn = max(worstn, nrm(normal(i, om) - cross(pos(i, om, 0), pos(i, om, Pi / 2))));
      x = reads(n, p);
      worst = max(worst, nrm(p - R3(x[2]) * R1(x[1]) * [cos(x[3]), sin(x[3]), 0]~))));
  chk("the_normal_is_r0_cross_r_quarter", worstn, 1e-55);
  chk("inclination_node_and_u_rebuild_the_turned_position", worst, 1e-55);
}

\\ ---- (b) the track over time ----
omE = f64(7292115146706979 / 10^20);
track(M, i, om, omd, u0, ud, t) = R3(-omE * t) * M * pos(i, om + omd * t, u0 + ud * t);
{
  my(M = R3(0.3) * R1(0.0026) * R3(1.7), i = deg(51.6), om = deg(40), u0 = deg(75), ud = f64(15 * omE),
     x = reads(M * normal(i, om), M * pos(i, om, u0)), kappa = omE / ud, worst = 0);
  for (k = 0, 96,
    my(t = 900 * k, u = x[3] + ud * t);
    worst = max(worst, nrm(track(M, i, om, 0, u0, ud, t) - R3(x[2] - kappa * (u - x[3])) * R1(x[1]) * [cos(u), sin(u), 0]~)));
  chk("a_fixed_plane_is_the_torus_with_kappa_omega_over_u_rate", worst, 1e-50);
}
{
  my(M = R3(-1.1), i = deg(97.8), om = deg(300), u0 = deg(200), ud = f64(29 / 2 * omE), omd = f64(1991 / 10^10),
     x = reads(M * normal(i, om), M * pos(i, om, u0)), kappa = (omE - omd) / ud, worst = 0);
  for (k = 0, 192,
    my(t = 900 * k, u = x[3] + ud * t);
    worst = max(worst, nrm(track(M, i, om, omd, u0, ud, t) - R3(x[2] - kappa * (u - x[3])) * R1(x[1]) * [cos(u), sin(u), 0]~)));
  chk("a_regressing_node_about_the_earth_s_pole_has_kappa_omega_minus_node_rate", worst, 1e-50);
}

\\ ---- (c) a node turning about a tilted pole ----
{
  my(b = f64(26 / 10^4), M = R1(b), lo = 10, hi = -10);
  foreach([deg(51.6), deg(97.8)], i,
    lo = 10; hi = -10;
    for (k = 0, 3600,
      my(n = M * normal(i, 2 * Pi * k / 3600), ip = atan2(sqrt(n[1]^2 + n[2]^2), n[3]));
      lo = min(lo, ip - i); hi = max(hi, ip - i));
    chk(Str("the_inclination_stays_within_the_tilt_at_", round(i * 180 / Pi)), max(0, max(hi, -lo) - b), 1e-55);
    chk(Str("and_reaches_both_ends_at_", round(i * 180 / Pi)), max(abs(hi - b), abs(lo + b)) / b, 1e-6));
}

\\ ---- (d) a repeat cycle ----
{
  my(Np = 15, Nd = 1, slot = 2 * Pi / Np, Lp = deg(-40), L0 = 1.234, u0 = deg(75), worst = 0, off);
  off = (v -> Lp - (L0 + Nd / Np * v));
  for (k = -3, 3,
    my(d = (off(u0 + 2 * Pi * k) - off(u0)) / slot);
    worst = max(worst, abs(d - round(d))));
  chk("another_branch_moves_the_offset_by_whole_slots", worst, 1e-55);
  chk("the_drift_at_the_tolerance_is_a_tenth_of_a_slot", 1 / (10 * Np^2) * 2 * Pi * Np - slot / 10, 1e-55);
}
