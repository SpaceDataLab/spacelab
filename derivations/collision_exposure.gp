\\ Second engine for collision_exposure.mac: the collision-exposure layer of
\\ `crates/spacelab-estimation/src/exposure.rs` at 60 digits, by routes that share none of the
\\ shipped closed forms.
\\
\\ (a) The Poisson law: the exposure sum_k F_k dt_k A as an exact rational of the doubles, and
\\     P = 1 - exp(-lambda) by PARI's exp. Each row prints the smallest double at or above the
\\     exact lambda and the exact P (what an upward rounding may return at best), and the double
\\     nearest 1 - exp(-L) at that double L (what the test measures libm's expm1 against).
\\ (b) The kinetic gas: the isotropic mean relative speed as the mean over a uniform heading of the
\\     norm of v1 - v2 by intnum (not the half-angle form); a shell's volume as the difference of
\\     two cubes; the encounter rate as an exact product, rounded up.
\\ (c) Time at radius: (2/P) times intnum of dr/rdot, the radial speed from vis-viva and the
\\     angular momentum, rdot^2 = mu (2/r - 1/a) - h^2/r^2, h^2 = mu a (1 - e^2), the endpoint
\\     singularities at perigee and apogee given to intnum as (r - q)^(-1/2) -- not the Kepler
\\     antiderivative the code evaluates, which is compared here at 60 digits.
\\ (d) The Pc radii: Pc(d) of an isotropic Gaussian over a disc by the Rice integral
\\     exp(-d^2/2s^2) int_0^R (x/s^2) exp(-x^2/2s^2) I0(x d/s^2) dx (besseli), and the root d* of
\\     Pc(d*) = Pt by solve() between the two radii -- which also checks that the radii bracket it,
\\     Pc(inner) >= Pt >= Pc(outer).
\\
\\ It prints the rows tests/collision_exposure.rs holds the f64 code to, each on exact binary64
\\ inputs, and checks each row is in that file verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/collision_exposure.gp </dev/null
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
\\ The binade of a positive rational, exact for every type (binary64.gp's correction).
binade(x) = my(e = exponent(x)); if(x < 2^e, e--); e;
\\ The smallest double at or above x > 0, and the largest at or below it (normal range).
up64(x) = my(y = f64(x)); if(y < x, y + 2^(binade(y) - 52), y);
down64(x) = my(y = f64(x)); if(y > x, y - 2^(binade(y) - 52 - (y == 2^binade(y))), y);

mu = 398600441800000;
d64(s) = f64(eval(s));

\\ ---- (a) the Poisson law ----
\\ (area, f1, t1, f2, t2, f3, t3)
prows = List();
{
  my(cases = [
      ["1", "1.07e-12", "1.577880e8", "0", "0", "0", "0"],
      ["4.5", "2.6e-12", "3.15576e7", "1.1e-12", "6.31152e7", "4e-13", "9.46728e7"],
      ["1e-2", "1e-15", "1", "0", "0", "0", "0"],
      ["10", "1e-8", "1e7", "0", "0", "0", "0"],
      ["10", "5e-6", "1e6", "0", "0", "0", "0"],
      ["3", "0", "1e8", "0", "2e8", "0", "0"],
      ["0.7", "3.3e-9", "4.3e7", "0", "0", "0", "0"],
      ["1e-5", "1e-20", "1e-6", "0", "0", "0", "0"],
      ["2.25", "7.3e-11", "8.64e4", "3.1e-11", "2.592e6", "1.9e-12", "3.15576e8"]],
     w, A, lam, p, lu, pn, smallworst = 0);
  foreach(cases, c,
    w = vector(7, k, d64(c[k]));
    A = w[1];
    lam = (w[2] * w[3] + w[4] * w[5] + w[6] * w[7]) * A;
    p = if(lam == 0, 0, localprec(150); 1 - exp(-lam));
    lu = if(lam == 0, 0, up64(lam));
    pn = if(lu == 0, 0, localprec(150); 1 - exp(-lu));
    if(lam > 0 && lam < 10^-3, smallworst = max(smallworst, abs(abs(p / lam - 1) / lam - 1/2)));
    listput(prows, Strprintf("    (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s),",
      lit(w[1]), lit(w[2]), lit(w[3]), lit(w[4]), lit(w[5]), lit(w[6]), lit(w[7]),
      lit(lu), lit(if(p == 0, 0, up64(p))), lit(f64(pn)))));
  \\ G3 on the rows: P/lambda = 1 - lambda/2 + O(lambda^2) where lambda < 1e-3
  chk("small_exposure_rows_follow_the_series", smallworst, 10^-3);
}

\\ ---- (b) the kinetic gas ----
\\ the mean of |v1 - v2| over a uniform heading difference, equal unit speeds, by the vector norm
vmean = intnum(t = 0, 2 * Pi, sqrt((cos(t) - 1)^2 + sin(t)^2)) / (2 * Pi);
chk("isotropic_mean_by_the_vector_norm", vmean - 4 / Pi, 10^-50);
srows = List();
{foreach(["6.878137e6", "7.078137e6", "4.2164137e7", "1e3"], s,
  my(r = d64(s), m = if(s == "1e3", 1, mu));
  listput(srows, Strprintf("    (%s, %s, %s),", lit(r), lit(m), lit(f64(vmean * sqrt(m / r))))));}
vrows = List();
{foreach([["6.878137e6", "6.978137e6"], ["6.928137e6", "6.928138e6"], ["0", "1"],
         ["6.578137e6", "4.2164137e7"]], c,
  my(a = d64(c[1]), b = d64(c[2]));
  listput(vrows, Strprintf("    (%s, %s, %s),", lit(a), lit(b), lit(f64(4 / 3 * Pi * (b^3 - a^3))))));}
rrows = List();
{foreach([["1e-17", "78.5", "9656"], ["3.3e-18", "3.1415926e8", "10000"], ["0", "1", "1"],
         ["1.7e-16", "0.37", "7.3e3"]], c,
  my(rho = d64(c[1]), sg = d64(c[2]), w = d64(c[3]), rate = rho * sg * w);
  listput(rrows, Strprintf("    (%s, %s, %s, %s),", lit(rho), lit(sg), lit(w),
                           lit(if(rate == 0, 0, up64(rate))))));}

\\ ---- (c) time at radius ----
tfrac(q, Q, lo, hi) =
{
  my(a = (q + Q) / 2, h2 = mu * 2 * q * Q / (q + Q), per = 2 * Pi * sqrt(a^3 / mu),
     l = max(lo, q), u = min(hi, Q), rdot, ends);
  if(l >= u, return(0));
  rdot = (r -> sqrt(mu * (2 / r - 1 / a) - h2 / r^2));
  ends = [if(l == q, [l, -1/2], l), if(u == Q, [u, -1/2], u)];
  2 / per * intnum(r = ends[1], ends[2], 1 / rdot(r));
}
\\ the code's Kepler form, for the agreement check only
fcode(q, Q, r) =
{
  my(a = (q + Q) / 2, s);
  if(r <= q, return(0)); if(r >= Q, return(1));
  s = sqrt((r - q) * (Q - r));
  (atan2(s, a - r) - s / a) / Pi;
}
atan2(y, x) = if(x > 0, atan(y / x), if(x < 0, Pi - atan(y / -x), Pi / 2));
trows = List();
{
  my(cases = [
      ["6.778137e6", "7.178137e6", "6.878137e6", "6.978137e6"],
      ["6.778137e6", "7.178137e6", "6.7e6", "6.9e6"],
      ["6.778137e6", "7.178137e6", "7.1e6", "7.3e6"],
      ["6.778137e6", "7.178137e6", "6e6", "8e6"],
      ["6.578137e6", "4.2164137e7", "6.8e6", "7e6"],
      ["6.6e6", "1.3e9", "1e8", "1e9"],
      ["7e6", "7.000001e6", "7.00000025e6", "7.0000005e6"],
      ["6.778137e6", "7.178137e6", "6.9e6", "6.9000001e6"]],
     v, f, worst = 0);
  foreach(cases, c,
    v = vector(4, k, d64(c[k]));
    f = tfrac(v[1], v[2], v[3], v[4]);
    worst = max(worst, abs(f - (fcode(v[1], v[2], v[4]) - fcode(v[1], v[2], v[3]))));
    listput(trows, Strprintf("    (%s, %s, %s, %s, %s),", lit(v[1]), lit(v[2]), lit(v[3]), lit(v[4]),
                             lit(f64(f)))));
  chk("time_integral_is_the_kepler_fraction", worst, 10^-40);
  \\ G3: the bin over the whole orbit holds all of it, by the time integral alone
  chk("whole_orbit_by_the_time_integral", tfrac(d64("6.578137e6"), d64("4.2164137e7"), 0, 10^8) - 1, 10^-40);
}

\\ ---- (d) the Pc radii ----
pc(R, s, d) = exp(-d^2 / (2 * s^2)) * intnum(x = 0, R, x / s^2 * exp(-x^2 / (2 * s^2)) * besseli(0, x * d / s^2));
crows = List();
{
  my(cases = [["10", "100", "5e-4"], ["5", "1000", "1e-4"], ["20", "50", "1e-4"], ["1", "1", "1e-6"],
              ["10", "100", "4.99e-3"], ["10", "100", "4.9e-3"], ["0.5", "2e3", "1e-9"]],
     R, s, pt, y, dc, inner, outer, root, bad = 0, z, worst0 = 0);
  foreach(cases, c,
    R = d64(c[1]); s = d64(c[2]); pt = d64(c[3]);
    y = R^2 / (2 * s^2);
    \\ G3: Pc at zero miss is 1 - exp(-y), the Rice integral at d = 0
    worst0 = max(worst0, abs(pc(R, s, 0) - (1 - exp(-y))));
    if(y <= pt,
      inner = 0; outer = 0;
      root = -1;
      if(pc(R, s, 0) >= pt, bad++),
      dc = s * sqrt(2 * log(y / pt));
      inner = max(dc - R, 0); outer = R + dc;
      if(pc(R, s, 0) < pt,
        root = -1,
        if(pc(R, s, inner) < pt || pc(R, s, outer) > pt, bad++);
        root = solve(d = inner, outer, pc(R, s, d) - pt)));
    listput(crows, Strprintf("    (%s, %s, %s, %s, %s, %s),", lit(R), lit(s), lit(pt),
      lit(if(inner == 0, 0, down64(inner))), lit(if(outer == 0, 0, up64(outer))),
      lit(if(root < 0, -1, f64(root))))));
  chk("the_radii_bracket_every_threshold_root", bad, 1/2);
  chk("pc_at_zero_miss_by_the_rice_integral", worst0, 10^-50);
}

print("poisson rows (area, f1, t1, f2, t2, f3, t3, lambda up, P up, P nearest at lambda up):"); foreach(prows, s, print(s));
print("isotropic speed rows (radius, mu, mean relative speed):"); foreach(srows, s, print(s));
print("shell volume rows (inner, outer, volume):"); foreach(vrows, s, print(s));
print("encounter rate rows (density, cross-section, speed, rate up):"); foreach(rrows, s, print(s));
print("time fraction rows (perigee, apogee, lower, upper, fraction):"); foreach(trows, s, print(s));
print("pc radii rows (R, sigma, Pt, inner down, outer up, root or -1):"); foreach(crows, s, print(s));
verbatim(file, rows) = {
  my(text, have = Map(), missing = 0);
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach(rows, s, if(!mapisdefined(have, s), missing++));
  missing;
}
{chk("every_row_is_in_tests_collision_exposure_rs_verbatim",
    verbatim("crates/spacelab-estimation/tests/collision_exposure.rs",
             concat([Vec(prows), Vec(srows), Vec(vrows), Vec(rrows), Vec(trows), Vec(crows)])), 1/2);}
