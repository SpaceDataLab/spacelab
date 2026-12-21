/* Second engine for derivations/sdtm_helium_shape.mac: R2 W4's helium boundary and the shape that follows T_inf,
   on the shipped five-species profile at 60 digits, by quadrature and central differences. Prints `PASS` lines; a
   failed check prints `FAIL`. Its last block pins the f64 samples tools/test_helium_shape.py and
   spacelab_propagation::sdtm_candidate's tests hold the code to.

       timeout 300 gp -q -f derivations/sdtm_helium_shape.gp </dev/null                                     */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*max(1, abs(b));

R = 6356766; z0 = 120000; g0 = 980665/100000*(R/(R + z0))^2;
kB = 1380649/10^29; amu = 166053906892/10^38; T0 = 380;
{species = [[280134/10^4, 4*10^17, 0], [319988/10^4, 75*10^15, 0], [159994/10^4, 76*10^15, 0],
            [39948/10^3, 18*10^14, 0], [40026/10^4, 34*10^12, -38/100]];}
geo(z) = (z - z0)*(R + z0)/(R + z);
temp(t, s, h) = t - (t - T0)*exp(-s*h);
i1(t, s, h) = (s*h + log(temp(t, s, h)/T0))/(s*t);
\\ Each species' mass density, helium's times e^c.
part(k, t, s, h, c) = {
  my(sp = species[k], tt = temp(t, s, h));
  sp[1]*amu*sp[2]*(T0/tt)^(1 + sp[3])*exp(-sp[1]*amu*g0/kB*i1(t, s, h))*if (k == 5, exp(c), 1);
}
rho(t, s, h, c) = sum(k = 1, 5, part(k, t, s, h, c));
shape(s0, t, q) = s0*((t - T0)/600)^(-q);
y10(p) = sqrt(3)*sin(p);
y20(p) = sqrt(5)*(3*sin(p)^2 - 1)/2;
helium(hv, p, w) = hv[1] + hv[2]*y10(p) + hv[3]*y20(p) + y10(p)*(hv[4]*cos(w) + hv[5]*sin(w));

\\ 1, 2: the closed form against the defining integral of 1/T, at three T_inf, two shapes and two heights.
{
  my(worst = 0);
  foreach([700, 1000, 1400], t,
    foreach([shape(33/10^6, t, 2/5), shape(33/10^6, t, -3/2)], s,
      foreach([geo(250000), geo(500000)], h,
        worst = max(worst, abs(intnum(x = 0, h, 1/temp(t, s, x))/i1(t, s, h) - 1)))));
  check("1-2 I1 is the integral of 1/T from the boundary, intnum to 1e-50", worst < 10^-50);
}

\\ 3, 4: T rises and each species falls with height, on a grid from the boundary to 1000 km, at the shapes'
\\ extremes q = -3 and 3 and at T_inf 20 K above the boundary, 600 K and 2000 K.
{
  my(ok = 1, eps = 10^-20);
  \\ T_inf as a 60-digit real: an exact 400 would carry e^(-sigma z)'s full accuracy into T.
  foreach([400., 600., 2000.], t,
    foreach([-3, 0, 3], q,
      my(s = shape(33/10^6, t, q));
      for (j = 0, 88,
        my(h = 1.*geo(120000 + j*10000), dt, dr);
        dt = (temp(t, s, h + eps) - temp(t, s, h - eps))/(2*eps);
        \\ dT/dz = sigma (T_inf - T) >= 0, as Maxima's 3; it is below the precision once T has reached T_inf.
        if (!(dt >= 0 && abs(dt - s*(t - temp(t, s, h))) <= 10^-30*s*(t - T0)
              && temp(t, s, h) >= T0 && temp(t, s, h) <= t), ok = 0);
        for (k = 1, 5,
          dr = (log(part(k, t, s, h + eps, 1/2)) - log(part(k, t, s, h - eps, 1/2)))/(2*eps);
          if (!(dr < 0), ok = 0)))));
  check("3-4 dT/dz = sigma (T_inf - T) >= 0, T in [T0, T_inf], every species falls, 120-1000 km, q in {-3, 0, 3}", ok);
}

\\ 5-7: the shape's limits and elasticity.
check("5 q = 0 is the shipped sigma", shape(33/10^6, 950, 0) == 33/10^6);
{check("6 at q = 1 the gradient sigma (T_inf - T0) is 600 s0 at 700 K and 1500 K",
  shape(33/10^6, 700, 1)*320 == 600*33/10^6 && shape(33/10^6, 1500, 1)*1120 == 600*33/10^6);}
{
  my(e = 10^-20, q = 7/10, d = 520);
  check("7 d ln sigma/d ln D = -q",
    near((log(shape(1, T0 + d*(1 + e), q)) - log(shape(1, T0 + d*(1 - e), q)))/(log(1 + e) - log(1 - e)), -q, 10^-30));
}

\\ 8-10: the chain d ln rho/dE = D d_T ln rho - q sigma d_sigma ln rho, with d_sigma's closed form.
{
  my(e = 10^-20, E = log(560), q = 2/5, s0 = 31/10^6, h = geo(330000), t = T0 + exp(E), s = shape(s0, t, q),
     dT, dS, closedS = 0, chainE, dI);
  chainE = (log(rho(T0 + exp(E + e), shape(s0, T0 + exp(E + e), q), h, 0))
          - log(rho(T0 + exp(E - e), shape(s0, T0 + exp(E - e), q), h, 0)))/(2*e);
  dT = (log(rho(t*(1 + e), s, h, 0)) - log(rho(t*(1 - e), s, h, 0)))/(2*e*t);
  dS = (log(rho(t, s*(1 + e), h, 0)) - log(rho(t, s*(1 - e), h, 0)))/(2*e*s);
  check("8 d ln rho/dE = D d_T ln rho - q sigma d_sigma ln rho", near(chainE, exp(E)*dT - q*s*dS, 10^-30));
  dI = h*(1 + (t - T0)*exp(-s*h)/temp(t, s, h))/(s*t) - i1(t, s, h)/s;
  check("9 dI1/dsigma's closed form", near((i1(t, s*(1 + e), h) - i1(t, s*(1 - e), h))/(2*e*s), dI, 10^-30));
  for (k = 1, 5, my(sp = species[k]);
    closedS += part(k, t, s, h, 0)*(-(1 + sp[3])*h*(t - T0)*exp(-s*h)/temp(t, s, h) - sp[1]*amu*g0/kB*dI));
  check("10 d ln rho/dsigma = sum of the species' closed forms over rho", near(dS, closedS/rho(t, s, h, 0), 10^-30));
}

\\ 11: helium's columns are its mass fraction times the harmonics.
{
  my(e = 10^-20, t = 760, s = 3/10^5, h = geo(510000), p = 0.7, w = 2.1, hv = [1/5, -1/10, 3/10, 1/20, -7/100],
     c = helium(hv, p, w), wHe = part(5, t, s, h, c)/rho(t, s, h, c), y = [1, y10(p), y20(p), y10(p)*cos(w), y10(p)*sin(w)],
     ok = 1);
  for (k = 1, 5, my(up = hv, dn = hv, d);
    up[k] += e; dn[k] -= e;
    d = (log(rho(t, s, h, helium(up, p, w))) - log(rho(t, s, h, helium(dn, p, w))))/(2*e);
    if (!near(d, wHe*y[k], 10^-30), ok = 0));
  check("11 d ln rho/dh_k = w_He Y_k for the five h", ok);
}

\\ The f64 samples: T_inf 900 K at 450 km, s0 = 3.3e-5 per m, q = 0.4, the five h above, latitude 50 degrees, day of
\\ the year 80.5. sigma, c and the density (boundary scale 1) are pinned as the doubles below; each must be the exact
\\ value's nearest double or one ulp away.
{
  my(t = 900, h = geo(450000), q = 2/5, s = shape(33/10^6, t, q), p = 50*Pi/180, w = 2*Pi*(161/2)/(1461/4),
     c = helium([1/5, -1/10, 3/10, 1/20, -7/100], p, w), r = rho(t, s, h, c));
  printf("exact sigma %.25g c %.25g rho %.25g\n", s, c, r);
  printf("nearest doubles %.17g %.17g %.17g\n", f64(s), f64(c), f64(r));
  check("the pinned double of sigma is within one ulp of the exact value",
    abs(3.494403909537989e-05 - f64(s)) <= 2^(exponent(abs(s)) - 52));
  check("the pinned double of c is within one ulp of the exact value",
    abs(0.24337995872815624 - f64(c)) <= 2^(exponent(abs(c)) - 52));
  check("the pinned double of rho is within one ulp of the exact value",
    abs(9.936778105587378e-13 - f64(r)) <= 2^(exponent(abs(r)) - 52));
}
