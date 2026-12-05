/* Second engine for spacelab-elements' design_mean_orbit (plan 18 Ph31.H): the Sun-synchronous,
   repeat-ground-track and frozen conditions solved on the Eckstein-Hechler mean rates at 50 digits
   by PARI's bracketing root finder, solve(), on the defining equations themselves:

     Sun-synchronous   Omdot(a, i) = n_sun,
     repeat Np/Nd      alphadot(a, i) = (Np/Nd) (w_E - Omdot(a, i)),
     frozen            d(e_x)/dt = 0 on the theory's closed form: e_y = eps2/(1 - eps1), e_x = 0,

   where the code iterates fixed points. The rates are the theory's (omm_d, a_md, rdpom, eps1, eps2
   of crates/spacelab-elements/src/eckstein_hechler.rs, which derivations/eckstein_hechler.mac holds
   against the second-order mean zonal Hamiltonian); they are written here from that file. Inputs are
   the doubles the Rust test passes, as exact rationals; each result is printed as its nearest double
   and must be in the module's tests verbatim. Prints `<name>: 0` when a check holds.

       timeout 300 gp -q -f derivations/orbit_design_eh.gp </dev/null                            */

default(realprecision, 50);
default(path, "derivations:."); read("binary64.gp");
chk(name, e, tol) = printf("%s: %s\n", name, if(abs(e) < tol, Strprintf("0   (|residual| %.1e)", abs(e)), Str("FAIL ", e)));
lit(y) = {
  my(s, e10, mant);
  if(y == 0, return("0.0"));
  e10 = floor(log(abs(y * 1.)) / log(10)); mant = y * 1. / 10^e10;
  if(abs(mant) >= 10, mant /= 10; e10++);
  if(abs(mant) < 1, mant *= 10; e10--);
  for(k = 0, 16, s = Strprintf(Str("%.", k, "fe%d"), mant, e10); if(f64(eval(s)) == y, return(s)));
  error("no round trip for ", y);
}

\\ WGS 84 and EGM96's J2..J6 as the test's literals (J6 = -sqrt(13) Cbar60, Cbar60 = -0.149957994714e-6)
MU = 398600441800000; RE = 6378137; WE = f64(72921151467 / 10^15);
J = [f64(108262668 / 10^11), f64(-253265649 / 10^14), f64(-161962159 / 10^14), f64(-227296083 / 10^15), f64(540681239107 / 10^18)];
\\ SUN_SYNCHRONOUS_NODE_RATE, as the crate computes it: TAU / (365.2422 * 86400.0)
NSUN = f64(f64(2 * Pi) / f64(f64(3652422 / 10000) * 86400));
DEG = Pi / 180;

\\ The theory's coefficients at mean (a, i): [omm_d, a_md, eps1, eps2, n0]
eh(a, i) = {
  my(q = RE / a, g2 = -J[1] * q^2, g3 = -J[2] * q^3, g4 = -J[3] * q^4, g5 = -J[4] * q^5, g6 = -J[5] * q^6,
     s1 = sin(i), c1 = cos(i), s2 = s1^2, s4 = s2^2, s6 = s2^3, rdpom, eps1, eps2, omm, rdl, amd);
  rdpom = -3/4 * g2 * (4 - 5 * s2);
  eps1 = 3 / (32 * rdpom) * (g2^2 * s2 * (30 * s2 - 26) + g4 * s2 * (30 - 35 * s2)
         - 175 * g6 * s2 * (1 - 3 * s2 + 33/16 * s4));
  eps2 = 3 * s1 / (8 * rdpom) * (g3 * (4 - 5 * s2) - g5 * (10 - 35 * s2 + 105/4 * s4));
  omm = c1 * (3/2 * g2 - 9/4 * g2^2 * (5/2 - 19/6 * s2) + 15/16 * g4 * (7 * s2 - 4)
        + 105/32 * g6 * (2 - 9 * s2 + 33/4 * s4));
  rdl = 1 - 3/2 * g2 * (3 - 4 * s2);
  amd = rdl + 9/4 * g2^2 * (9 - 263/12 * s2 + 341/24 * s4) + 15/16 * g4 * (8 - 31 * s2 + 49/2 * s4)
        + 105/32 * g6 * (-10/3 + 25 * s2 - 195/4 * s4 + 55/2 * s6);
  [omm, amd, eps1, eps2, sqrt(MU / a^3)];
}
node(a, i) = my(r = eh(a, i)); r[1] * r[5];
lat(a, i) = my(r = eh(a, i)); r[2] * r[5];
kepler(n) = (MU / n^2)^(1/3);

\\ Sun-synchronous at a: Omdot runs from 0 at 90 deg to its largest at 180 deg
sso(a) = solve(i = Pi / 2, Pi, node(a, i) - NSUN);
\\ Sun-synchronous and repeating
ssorep(q) = {
  my(a0 = kepler(q * (WE - NSUN)), a);
  a = solve(x = 0.97 * a0, 1.03 * a0, lat(x, sso(x)) - q * (WE - NSUN));
  [a, sso(a)];
}
\\ repeating at i
rep(q, i) = my(a0 = kepler(q * WE)); [solve(x = 0.97 * a0, 1.03 * a0, lat(x, i) + q * node(x, i) - q * WE), i];
\\ the frozen eccentricity vector: the root of d(e_x)/dt = w (eps2 - (1 - eps1) e_y) = 0
frozen(a, i) = my(r = eh(a, i)); solve(y = -1/10, 1/10, r[4] - (1 - r[3]) * y);

\\ The test's cases, in its order: [a, i] then [e, w]
cases = List();
{
  my(ai, ey);
  ai = ssorep(233 / 16); ey = frozen(ai[1], ai[2]); listput(cases, [ai[1], abs(ey), ai[2], if(ey < 0, 3, 1) * Pi / 2]);
  ai = ssorep(143 / 10); ey = frozen(ai[1], ai[2]); listput(cases, [ai[1], abs(ey), ai[2], if(ey < 0, 3, 1) * Pi / 2]);
  my(a = RE + 700000); ai = [a, sso(a)]; ey = frozen(a, ai[2]); listput(cases, [a, abs(ey), ai[2], if(ey < 0, 3, 1) * Pi / 2]);
  ai = rep(31 / 2, f64(f64(516 / 10) * f64(Pi / 180))); listput(cases, [ai[1], f64(5 / 10000), ai[2], f64(f64(30) * f64(Pi / 180))]);
  my(a = RE + 800000, i = f64(f64(70) * f64(Pi / 180))); ey = frozen(a, i); listput(cases, [a, abs(ey), i, if(ey < 0, 3, 1) * Pi / 2]);
  ai = rep(43 / 3, f64(f64(40) * f64(Pi / 180))); ey = frozen(ai[1], ai[2]); listput(cases, [ai[1], abs(ey), ai[2], if(ey < 0, 3, 1) * Pi / 2]);
}
rows = List();
foreach(cases, c, listput(rows, Strprintf("        (%s, %s, %s, %s),", lit(f64(c[1])), lit(f64(c[2])), lit(f64(c[3])), lit(f64(c[4])))));
print("design rows (a, e, i, w):"); foreach(rows, s, print(s));
foreach(cases, c, printf("   a - Re = %.6f km, e = %.9f, i = %.9f deg, w = %.1f deg\n", (c[1] - RE) / 1000, c[2], c[3] / DEG, c[4] / DEG));

\\ The roots solve their equations
{
  my(c = cases, worst = 0);
  worst = max(worst, abs(node(c[1][1], c[1][3]) / NSUN - 1) + abs(lat(c[1][1], c[1][3]) / ((233/16) * (WE - NSUN)) - 1));
  worst = max(worst, abs(node(c[2][1], c[2][3]) / NSUN - 1) + abs(lat(c[2][1], c[2][3]) / ((143/10) * (WE - NSUN)) - 1));
  worst = max(worst, abs(node(c[3][1], c[3][3]) / NSUN - 1));
  worst = max(worst, abs(lat(c[4][1], c[4][3]) / ((31/2) * (WE - node(c[4][1], c[4][3]))) - 1));
  worst = max(worst, abs(lat(c[6][1], c[6][3]) / ((43/3) * (WE - node(c[6][1], c[6][3]))) - 1));
  chk("every_root_meets_its_conditions", worst, 1e-40);
}
\\ J2^2, J4 and J6 move the Sun-synchronous inclination at 700 km off the first-order one by more
\\ than the test's resolution: what the theory is chosen for
{
  my(a = RE + 700000, n = sqrt(MU / a^3), first = acos(-NSUN / (3/2 * n * J[1] * (RE / a)^2)), d);
  d = (cases[3][3] - first) / DEG;
  printf("700 km: Eckstein-Hechler i - first-order i = %.6f deg\n", d);
  chk("the_second_order_moves_the_sso_inclination_by_more_than_1e_3_deg", if(abs(d) > 1/1000, 0, 1), 1/2);
}
\\ the J2^2 node rate's share of that shift, which the DSST's first-order zonal rates miss (design.rs)
{
  my(a = RE + 700000, n = sqrt(MU / a^3), g2 = -J[1] * (RE / a)^2, first, d2);
  first = acos(-NSUN / (3/2 * n * J[1] * (RE / a)^2));
  d2 = solve(i = Pi / 2 + 1/100, Pi,
             n * cos(i) * (3/2 * g2 - 9/4 * g2^2 * (5/2 - 19/6 * sin(i)^2)) - NSUN) - first;
  printf("700 km: the J2^2 node rate alone moves it %.6f deg\n", d2 / DEG);
  chk("the_j2_squared_share_at_700_km_is_0_0066_deg", round(d2 / DEG * 10^4) - 66, 1/2);
}
\\ the Sun-synchronous axis where the inclination is critical, 116.565 deg: the theory's refusal
{
  my(ic = acos(-1 / sqrt(5)), ac);
  ac = solve(x = 9 * 10^6, 11 * 10^6, node(x, ic) - NSUN);
  printf("critical Sun-synchronous axis: %.3f m\n", ac);
}
{
  my(file = "crates/spacelab-elements/src/design.rs", text, missing = 0, have = Map());
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach(rows, s, if(!mapisdefined(have, s), missing++));
  chk("every_row_is_in_design_rs_verbatim", missing + abs(#rows - 6), 1/2);
}
