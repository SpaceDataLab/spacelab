/* Second engine for derivations/sdtm_storm_kelvin.mac: the storm term in kelvins, at 60 digits. The profile
   column g = d ln rho/d T∞ is taken here by central differences of ln rho, not by diff() as in the .mac.
   Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_storm_kelvin.gp </dev/null                                      */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*max(1, abs(b));

R = 6356766; z0 = 120000; g0 = 980665/100000*(R/(R + z0))^2;
kB = 1380649/10^29; amu = 166053906892/10^38; TB = 380; sgs = 3341439818644104/10^20;
{species = [[280134/10^4, 4*10^17, 0], [319988/10^4, 75*10^15, 0], [159994/10^4, 76*10^15, 0],
            [39948/10^3, 18*10^14, 0], [40026/10^4, 34*10^12, -38/100]];}
geo(z) = (z - z0)*(R + z0)/(R + z);
lnrho(t, h) = {
  my(tt = t - (t - TB)*exp(-sgs*h), i = (sgs*h + log(tt/TB))/(sgs*t), s = 0, sp);
  for (k = 1, 5, sp = species[k]; s += sp[1]*amu*sp[2]*(TB/tt)^(1 + sp[3])*exp(-sp[1]*amu*g0/kB*i));
  log(s);
}
gT(t, h) = my(e = 1e-20); (lnrho(t + e, h) - lnrho(t - e, h))/(2*e);

/* 2: d ln rho/d theta_k = g D Y_k, by a difference in theta_2 through the candidate's T∞. */
{
  my(h = geo(350000), Eq = log(620), D = 85, Y = [1, 0.4, -0.7, 0.2], th = [2.1, 0.3, -0.5, 0.1], e = 1e-20,
     T(t2) = TB + exp(Eq) + D*(th[1]*Y[1] + th[2]*Y[2] + t2*Y[3] + th[4]*Y[4]), lhs);
  lhs = (lnrho(T(th[3] + e), h) - lnrho(T(th[3] - e), h))/(2*e);
  check("2 d ln rho/d theta_k = g D Y_k", near(lhs, gT(T(th[3]), h)*D*Y[3], 1e-30));
}
/* 6: (T_q - T0) g at 400 km, against the .mac's printed values and R1's two decimals. */
{
  my(h = geo(400000), v = vector(4, k, ([700, 900, 1100, 1300][k] - TB)*gT([700, 900, 1100, 1300][k], h)),
     mac = [2.5937726628545157, 2.7145538735227324, 2.683195701724435, 2.6087024841207356]);
  check("6 the shipped response at 400 km against Maxima",
    near(v[1], mac[1], 1e-15) && near(v[2], mac[2], 1e-15) && near(v[3], mac[3], 1e-15) && near(v[4], mac[4], 1e-15));
  check("6 and at two decimals 2.59 / 2.71 / 2.68 / 2.61", round(100*v) == [259, 271, 268, 261]);
}
/* 7: g(700 K)/g(1300 K) at four heights, against the .mac's printed values and the bracket [2.7, 3.0]. */
{
  my(z = [250000, 300000, 400000, 500000], r,
     mac = [2.914020004804352, 2.760562594448303, 2.8585461359040907, 2.795031144600069], ok = 1);
  for (k = 1, 4, r = gT(700, geo(z[k]))/gT(1300, geo(z[k]));
    ok = ok && near(r, mac[k], 1e-15) && r >= 27/10 && r <= 3);
  check("7 the kelvin response ratio against Maxima, inside [2.7, 3.0]", ok);
}
