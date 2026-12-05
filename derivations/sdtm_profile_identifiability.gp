/* Second engine for derivations/sdtm_profile_identifiability.mac (plans/18 Ф23.AB): the shipped profile's
   columns c_sig = d ln rho/d ln sigma and c_T = d ln rho/d ln T∞ by central differences in ln sigma and ln T∞
   at 60 digits, not by the closed forms Maxima proves; the ratio c_sig/c_T; the condition number of the two
   unit columns at two heights from the Gram matrix's eigenvalues (qfjacobi, not the 1 +- c formula); and the
   boundary and far limits of items 5-7 on one species. Every number against Maxima's printed value.
   Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_profile_identifiability.gp </dev/null                        */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
R = 6356766; z0 = 120000; g0 = 980665/100000*(R/(R + z0))^2; kB = 1380649/10^29; amu = 166053906892/10^38;
TB = 380; sgs = 3341439818644104/10^20;
sp = [[280134/10^4, 4*10^17, 0], [319988/10^4, 75*10^15, 0], [159994/10^4, 76*10^15, 0], \
      [39948/10^3, 18*10^14, 0], [40026/10^4, 34*10^12, -38/100]];
geo(z) = (z - z0)*(R + z0)/(R + z);
lnrho(t, s, h) = {
  my(tt = t - (t - TB)*exp(-s*h), i = (s*h + log(tt/TB))/(s*t));
  log(sum(k = 1, 5, sp[k][1]*amu*sp[k][2]*(TB/tt)^(1 + sp[k][3])*exp(-sp[k][1]*amu*g0/kB*i)));
}
/* d/d ln q by a central difference of step 1e-20 in ln q: error of order 1e-40. */
cols(t, s, h) = {
  my(e = 10^-20);
  [(lnrho(t, s*exp(e), h) - lnrho(t, s*exp(-e), h))/(2*e), (lnrho(t*exp(e), s, h) - lnrho(t*exp(-e), s, h))/(2*e)];
}
near(a, b, tol) = abs(a - b) <= tol*abs(b);
{
  my(z = [200000, 250000, 300000, 400000, 500000], temps = [700, 1000, 1200], ok = 1, c,
     maxS = [[0.47114533480147847, 0.5472166308709949, 0.5238604817424369, 0.4733159903067026, 0.4129190611513973],
             [0.5540966028354409, 0.6757571250190931, 0.6613135556188894, 0.5794884713688536, 0.532382678052853],
             [0.5575073667925494, 0.696775375399291, 0.6954909368918432, 0.6136972398606846, 0.5548888551438208]],
     maxT = [[1.6282080693124337, 2.866827154936166, 3.828022314576438, 5.673877699994253, 6.912636110743223],
             [1.2183443381514765, 2.2762051150032545, 3.0932151009632247, 4.365653261657179, 5.593517768754426],
             [1.0089798142074387, 1.963775986420432, 2.73456175306032, 3.8777685446431795, 4.865869933820055]],
     maxR = [[0.2893643286023239, 0.19087883618263674, 0.1368488578939752, 0.08342019608691637, 0.059733950194436274],
             [0.4547947451999816, 0.29687883599107323, 0.21379488138828653, 0.13273808904119952, 0.09517850842036475],
             [0.5525456098747384, 0.3548140827759953, 0.25433360066325106, 0.1582604100258787, 0.11403692714576805]]);
  for (j = 1, 3, for (k = 1, 5,
    c = cols(temps[j], sgs, geo(z[k]));
    ok = ok && near(c[1], maxS[j][k], 1e-14) && near(c[2], maxT[j][k], 1e-14) && near(c[1]/c[2], maxR[j][k], 1e-14)));
  check("c_sig, c_T and their ratio at five heights and three T_inf against Maxima to 1e-14", ok);
}
cond2(t, za, zb) = {
  my(u = cols(t, sgs, geo(za)), v = cols(t, sgs, geo(zb)), A, ev);
  A = [u[1], u[2]; v[1], v[2]];
  A = matconcat([A[, 1]/sqrt(norml2(A[, 1])), A[, 2]/sqrt(norml2(A[, 2]))]);
  ev = qfjacobi(A~*A)[1];
  sqrt(vecmax(ev)/vecmin(ev));
}
{
  my(temps = [700, 1000, 1200], ok = 1,
     maxLow = [3.869802814258405, 3.9616929571340136, 3.9815301294497494],
     maxHigh = [19.649794329175748, 19.269302245163537, 19.486896121962353]);
  for (j = 1, 3, ok = ok && near(cond2(temps[j], 250000, 480000), maxLow[j], 1e-13)
                        && near(cond2(temps[j], 450000, 520000), maxHigh[j], 1e-13));
  check("the condition numbers at 250 and 480 km and at 450 and 520 km against Maxima to 1e-13", ok);
}
/* Items 5-7 on one species (N2's beta, alpha 0) at T_inf 1000 K: the ratio near the boundary, and the far
   growth and limit, by differences. */
{
  my(b = sp[1][1]*amu*g0/kB, t = 1000, s = sgs, lnf, d, x, ok = 1);
  /* In parentheses: an unbracketed GP closure takes the rest of the sequence as its body. */
  lnf = ((tt, ss, xx) -> my(T = tt - (tt - TB)*exp(-ss*xx)); -log(T/TB) - b*(ss*xx + log(T/TB))/(ss*tt));
  d = ((tt, ss, xx) -> my(e = 10^-20); [(lnf(tt, ss*exp(e), xx) - lnf(tt, ss*exp(-e), xx))/(2*e),
                                        (lnf(tt*exp(e), ss, xx) - lnf(tt*exp(-e), ss, xx))/(2*e)]);
  x = d(t, s, 10^-12); ok = ok && near(x[1]/x[2], (t - TB)/t, 1e-9);
  x = d(t, s, 10^8); ok = ok && near(x[1], b*log(t/TB)/(s*t), 1e-20);
  ok = ok && near((d(t, s, 2*10^8)[2] - d(t, s, 10^8)[2])/10^8, b/t, 1e-20);
  check("items 5-7: (T_inf - T0)/T_inf at the boundary, the far slope beta/T_inf and limit beta ln(T_inf/T0)/(sigma T_inf)", ok);
}
