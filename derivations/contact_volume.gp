\\ Second engine for contact_volume.mac: the gate's circular pass at 60 digits, its edges found by
\\ solving the elevation equation on the vectors themselves (solve() on the angle between the line
\\ of sight and the zenith), not by the closed form acos(Re cos e/r) - e, which is compared here.
\\
\\ The gate (crates/spacelab-coverage/tests/contact_volume.rs) scans a satellite on a circle of
\\ radius r about a sphere that does not turn, S(t) = r (cos(n t), sin(n t), 0), from a station at
\\ (Re, 0, 0) with zenith (1, 0, 0), over [0, 2 T], T = TAU/n, with n, T and 2 T the doubles the
\\ test computes: n = f64(sqrt(f64(mu/f64(r^3)))), T = f64(f64(2 pi)/n). The satellite is overhead
\\ at 0, at 2 pi/n and at 4 pi/n (exact reals of the double n); above the mask e_k for
\\ |n t - 2 pi j| <= th_k. So the time above e_k is th_k/n + 2 th_k/n + (2 T - (4 pi - th_k)/n),
\\ the last window cut at the study's end, and V = sum_k (R_k - R_(k-1)) D_k. Every input is an
\\ exact double.
\\
\\ It prints the rows the test holds the code to and checks each row is in that file verbatim.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/contact_volume.gp </dev/null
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

mu = 398600441800000; r = 7078137; Re = 6378137;
masks = [1/16, 1/4, 5/8];
rates = [2000000, 10000000, 50000000];

\\ The doubles of the test: r^3, mu/r^3, its square root, TAU and TAU/n, each rounded once.
n64 = f64(sqrt(f64(mu / f64(r^3))));
T64 = f64(f64(2 * Pi) / n64);
S = 2 * T64;

\\ The elevation of the satellite at angle th seen from the station, from the vectors: the angle
\\ between the line of sight d = S - C and the zenith z is pi/2 - e.
{
elev(th) = my(d = [r*cos(th) - Re, r*sin(th), 0], up = [1, 0, 0]);
  Pi/2 - acos((d*up~) / sqrt(d*d~));
}

drows = List(); worst = 0; dk = vector(#masks);
{
  for(k = 1, #masks,
    my(e = masks[k], th = solve(x = 10^-6, Pi/2, elev(x) - e));
    worst = max(worst, abs(th - (acos(Re*cos(e)/r) - e)));
    dk[k] = th/n64 + 2*th/n64 + (S - (4*Pi - th)/n64);
    listput(drows, Strprintf("    (%s, %s),", lit(e), lit(f64(dk[k])))));
}
chk("the_solved_edge_is_the_closed_form", worst, 10^-50);
\\ The last window opens inside the study, so it is cut at the study's end.
chk("the_last_window_opens_inside_the_study", !((4*Pi - (acos(Re*cos(1/16)/r) - 1/16))/n64 < S), 1/2);
V = sum(k = 1, #masks, (rates[k] - if(k == 1, 0, rates[k - 1])) * dk[k]);
\\ The same volume as the bands' times their rates, sum_k R_k (D_k - D_(k+1)).
Vb = sum(k = 1, #masks, rates[k] * (dk[k] - if(k == #masks, 0, dk[k + 1])));
chk("abel_summation_on_the_pass", V - Vb, 10^-50);
vrow = Strprintf("const VOLUME_BITS: f64 = %s;", lit(f64(V)));

print("time above each mask over [0, 2T] (mask rad, seconds):"); foreach(drows, s, print(s));
print(vrow);

verbatim(file, rows) = {
  my(text, have = Map(), missing = 0);
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach(rows, s, if(!mapisdefined(have, s), missing++));
  missing;
}
{chk("every_row_is_in_tests_contact_volume_rs_verbatim",
    verbatim("crates/spacelab-coverage/tests/contact_volume.rs",
             concat(Vec(drows), [vrow])), 1/2);}
