\\ Second engine for giqe5.mac: GIQE 5 of crates/spacelab-sensors/src/design/optical.rs at 60
\\ digits (NGA, "General Image Quality Equation (GIQE) Version 5.0", 2015, eqs. (2), (5), (7) and
\\ Table 2), and the rows tests/giqe5_gates.rs holds the f64 code to.
\\
\\ (a) NIIRS by the route the module states, GSD_W = GSD/0.0254/sin(elev)^(1/4) in inches and its
\\     log10, against the code's route, the logarithm by parts, on every row.
\\ (b) Maxima's 50-digit values at its five sample points (giqe5.mac), against this file's.
\\ (c) The weighted GSD as the geometric mean of the normal- and ground-plane GSDs, and the weighted
\\     RER as the cube root of c a^2, on every row, against the code's forms.
\\ (d) The rows, on exact binary64 inputs, and the check that each is in the test verbatim.
\\ (e) Comparators, printed with a leading "C" and deciding nothing: Table 3's RER_gm and RER_wt rows
\\     from its RER_cs and RER_as rows, and Table 6's NIIRS losses from Table 3's and Table 5's RERs.
\\ Prints `<name>: 0` when a check holds and `<name>: FAIL ...` when it does not.
\\ Run: timeout 300 gp -q -f derivations/giqe5.gp </dev/null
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
l10(x) = log(x) / log(10);
/* exp below -10^5 is under 10^-43000, nothing at 60 digits, and past PARI's exponent range at an
   SNR of 10^-300 */
ex(x) = if(x < -10^5, 0, exp(x));

/* ---- GIQE 5, Table 2, the coefficients as the document prints them ---- */
A0 = 957/100; A1 = -332/100; A2 = 332/100; A3 = -19/10; A4 = -2; A5 = -18/10;
inch = 127/5000;
/* (a) the module's route: GSD_W in inches, then its log10 */
niirs(g, e, r, s) = {
  my(G = g / inch / sin(e)^(1/4));
  A0 + A1 * l10(G) + A2 * (1 - ex(A3 / s)) * l10(r) + A4 * l10(r)^4 + A5 / s;
}
/* the code's route: log10 by parts */
niirs_parts(g, e, r, s) = {
  A0 + A1 * (l10(g) - l10(inch) - l10(sin(e)) / 4) + A2 * (-(ex(A3 / s) - 1)) * l10(r)
    + A4 * l10(r)^4 + A5 / s;
}
wgsd(g, e) = g / sin(e)^(1/4);
wrer(a, b) = my(c = max(a, b), d = min(a, b)); (c * d^2)^(1/3);

/* The doubles the code compares against: the f64 of the module's constant 8.9 pi/180, evaluated as
   the Rust const expression rounds it, and FRAC_PI_2. */
emin = f64(f64(f64(89/10) * f64(Pi)) / 180);
eps = [emin, f64(3/10), f64(Pi/4), f64(12/10), f64(Pi/2)];
gsds = [f64(10^-200), f64(1/100), f64(3/10), f64(254/1000 * 208/100), 1, 5, f64(10^300)];
rers = [f64(10^-300), f64(1/100), f64(1/10), f64(329/1000), f64(1/2), f64(9/10), 1];
snrs = [f64(10^-300), f64(10^-3), f64(1/2), 3, 12, 50, f64(10^6), f64(10^300)];

{
niirs_rows = List(); my(w = 0);
for(k = 0, 59,
  my(g = gsds[k % 7 + 1], e = eps[(k \ 7) % 5 + 1], r = rers[(3 * k + 1) % 7 + 1], s = snrs[(5 * k + 2) % 8 + 1],
     v = niirs(g, e, r, s));
  w = max(w, abs(v - niirs_parts(g, e, r, s)));
  listput(niirs_rows, row([g, e, r, s, f64(v)])));
chk("niirs_in_inches_is_the_log_by_parts", w, 10^-55);
}

/* (b) Maxima's values at giqe5.mac's sample points: (GSD m, elevation deg, RER, SNR). */
{
my(pts = [[1/2, 90, 1/2, 50, "5.18377848016915129188947432329229142970953888388"],
          [254/1000 * 208/100, 90, 1/10, 3, "1.0363503037895178919999993286973537838149251806859"],
          [3/10, 30, 33/100, 12, "5.2685803228395629441637090034270103312823528507505"],
          [5, 9, 1, 1/10, "-16.715236548891087316310841042471313928648113652496"],
          [7/10, 60, 1/100, 400, "-27.299492340324416455809991321470508623658901973206"]], w = 0);
foreach(pts, p, w = max(w, abs(niirs(p[1], p[2] * Pi / 180, p[3], p[4]) - eval(p[5]))));
chk("niirs_agrees_with_maxima_at_its_sample_points", w, 10^-45);
}

/* (c) the weighted GSD and RER */
{
wgsd_rows = List(); my(w = 0);
foreach([f64(10^-300), f64(3/10), f64(52832/100000), 7, f64(10^300)], g,
  foreach(eps, e,
    my(v = wgsd(g, e), gp = g / sin(e)^(1/2));
    w = max(w, abs(v / sqrt(g * gp) - 1));
    listput(wgsd_rows, row([g, e, f64(v)]))));
chk("weighted_gsd_is_the_geometric_mean_of_normal_and_ground_plane", w, 10^-55);
wrer_rows = List(); w = 0;
foreach([[f64(329/1000), f64(302/1000)], [f64(302/1000), f64(329/1000)], [f64(22/100), f64(95/1000)], [1, 1],
         [1, f64(10^-300)], [f64(10^-300), f64(10^-300)], [f64(5/10), f64(5/10)], [f64(9/10), f64(1/100)],
         [f64(10^-5), 1], [f64(41/100), f64(31/100)]], p,
  my(v = wrer(p[1], p[2]), c = max(p[1], p[2]), d = min(p[1], p[2]));
  w = max(w, abs(v / (c^(1/3) * d^(2/3)) - 1));
  listput(wrer_rows, row([p[1], p[2], f64(v)])));
chk("weighted_rer_is_the_cube_root_of_c_a_squared", w, 10^-55);
}

/* (d) the rows */
print("niirs rows (gsd m, elevation rad, rer, snr, niirs): ", #niirs_rows);
foreach(niirs_rows, s, print(s));
print("weighted gsd rows (gsd, elevation rad, gsd_w): ", #wgsd_rows);
foreach(wgsd_rows, s, print(s));
print("weighted rer rows (cross scan, along scan, rer_wt): ", #wrer_rows);
foreach(wrer_rows, s, print(s));
print("min elevation: ", lit(emin));
{
  my(file = "crates/spacelab-sensors/tests/giqe5_gates.rs", text, missing = 0, have = Map());
  text = iferr(readstr(Str("../", file)), E, iferr(readstr(file), E2, []));
  foreach(text, line, mapput(have, line, 1));
  foreach([niirs_rows, wgsd_rows, wrer_rows], L,
    foreach(L, s, if(!mapisdefined(have, s), missing++)));
  chk("every_giqe5_row_is_in_tests_giqe5_gates_rs_verbatim", missing, 1/2);
}

/* (e) comparators */
{
my(cs1 = 329/1000, as1 = [329, 302, 247, 169, 100] / 1000, cs2 = 22/100,
   as2 = [22/100, 211/1000, 187/1000, 138/1000, 95/1000], smear = [0, 1, 2, 4, 8],
   gm3 = [329, 315, 285, 236, 181] / 1000, wt3 = [329, 311, 272, 211, 149] / 1000,
   t6 = [[0, 0, 0, 0], [-3, -3, -5, -4], [-11, -12, -19, -17], [-33, -43, -51, -56], [-87, -97, -119, -120]] / 100,
   d = (c, a0, a, s) -> niirs(1, Pi / 2, wrer(c, a), s) - niirs(1, Pi / 2, wrer(c, a0), s));
  for(i = 1, 5,
    printf("C Table 3, %d px smear: RER_gm %.4f (printed %.3f), RER_wt %.4f (printed %.3f)\n",
      smear[i], sqrt(cs1 * as1[i]), gm3[i], wrer(cs1, as1[i]), wt3[i]));
  for(i = 1, 5,
    my(ours = [d(cs1, as1[1], as1[i], 50), d(cs2, as2[1], as2[i], 50), d(cs1, as1[1], as1[i], 5), d(cs2, as2[1], as2[i], 5)]);
    printf("C Table 6, %d px smear: SNR 50 Q 1 %+.4f (%+.2f), Q 2 %+.4f (%+.2f); SNR 5 Q 1 %+.4f (%+.2f), Q 2 %+.4f (%+.2f)\n",
      smear[i], ours[1], t6[i][1], ours[2], t6[i][2], ours[3], t6[i][3], ours[4], t6[i][4]));
}
