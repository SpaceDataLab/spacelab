/* Second engine for derivations/sdtm_gradient_composition.mac: what sigma does at the corpus's heights (R2 W5,
   docs/verification.md §10.73), at 60 digits, by quadrature and central differences. Prints `PASS` lines; a failed
   check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_gradient_composition.gp </dev/null                              */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*max(1, abs(b));

R = 6356766; z0 = 120000; g0 = 980665/100000*(R/(R + z0))^2;
kB = 1380649/10^29; amu = 166053906892/10^38; T0 = 380;
mN2 = 280134/10^4; mO = 159994/10^4; mHe = 40026/10^4;
bm(m) = m*amu*g0/kB;
geo(z) = (z - z0)*(R + z0)/(R + z);
temp(t, s, h) = t - (t - T0)*exp(-s*h);
i1(t, s, h) = (s*h + log(temp(t, s, h)/T0))/(s*t);
lnn(t, s, h, b, al) = (1 + al)*log(T0/temp(t, s, h)) - b*i1(t, s, h);
dd(F, x, e) = (F(x + e) - F(x - e))/(2*e);

\\ 1: T'(0) = sigma (T_inf - T0), by a central difference at the boundary's two sides of the same closed form.
{
  check("1 T'(0) = sigma (T_inf - T0)",
    near(dd(h -> temp(1000, 3*10^-5, h), 0, 10^-15), 3*10^-5*620, 10^-25));
}

\\ 2: I1 by intnum of 1/T against (z + delta)/T_inf + ln(T/T_inf)/(sigma T_inf), three T_inf, two sigma, two heights.
{
  my(worst = 0);
  foreach([700, 1000, 1300], t, foreach([299/10^7, 6/10^5], s, foreach([geo(225000), geo(550000)], h,
    my(q = intnum(x = 0, h, 1/temp(t, s, x)));
    worst = max(worst, abs(q - ((h + log(t/T0)/s)/t + log(temp(t, s, h)/t)/(s*t)))/q))));
  check("2 I1 = (z + delta)/T_inf + ln(T/T_inf)/(sigma T_inf), intnum to 1e-50", worst < 10^-50);
}

\\ 3-5: far above (z = 3000 km of geopotential, e^(-sigma z) below 1e-39), d ln n_i/d(1/sigma) by a central
\\ difference in u = 1/sigma against -b_i ln(T_inf/T0)/T_inf, for N2, O and He; and the ratio O/N2 = m_O/m_N2.
{
  my(h = 3*10^6, s = 3*10^-5, t = 1000, e = 10^-12, r, ok = 1);
  r = vector(3, k, my(m = [mN2, mO, mHe][k], al = [0, 0, -38/100][k]);
    dd(u -> lnn(t, 1/u, h, bm(m), al), 1/s, e));
  for (k = 1, 3, if (!near(r[k], -bm([mN2, mO, mHe][k])*log(t/T0)/t, 10^-20), ok = 0));
  check("3-4 far above, d ln n_i/d(1/sigma) = -b_i ln(T_inf/T0)/T_inf, N2 O He", ok);
  check("5 the responses' ratio is the mass ratio", near(r[2]/r[1], mO/mN2, 10^-20) && near(r[3]/r[1], mHe/mN2, 10^-20));
}

\\ 6-8: f(T) = ln(T/T0)/T, its stationary point and maximum, by differences and by solve.
f(t) = log(t/T0)/t;
check("6 f' = 0 at e T0", abs(dd(f, exp(1)*T0, 10^-15)) < 10^-25);
{
  check("7 f'' = -1/(e T0)^3", near((f(exp(1)*T0 + 10^-10) - 2*f(exp(1)*T0) + f(exp(1)*T0 - 10^-10))/10^-20,
    -1/(exp(1)*T0)^3, 10^-15));
}
{
  check("8 f(e T0) = 1/(e T0), the maximum over 400-3000 K",
    near(f(exp(1)*T0), 1/(exp(1)*T0), 10^-50) && near(solve(t = 500, 3000, 1 - log(t/T0)), exp(1)*T0, 10^-50)
    && vecmax(vector(261, j, f(400 + 10*(j - 1)))) <= 1/(exp(1)*T0));
}

\\ 9: sigma -> oo at fixed z > 0: I1 -> z/T_inf. The error is delta/T_inf = ln(T_inf/T0)/(sigma T_inf): at 225 km it
\\ falls tenfold from sigma = 1e-3 to 1e-2 per m, and is below 1e-3 relative at 1e-2.
{
  my(h = geo(225000), e3 = i1(1000, 10^-3, h) - h/1000, e2 = i1(1000, 10^-2, h) - h/1000);
  check("9 I1 -> z/T_inf as sigma -> oo", e2 > 0 && e2 < 10^-3*h/1000 && near(e3/e2, 10, 10^-3));
}

\\ 10: far above, d ln n_i/d ln T0 = (1 + alpha_i) + b_i/(sigma T_inf), helium's alpha included.
{
  my(h = 3*10^6, s = 3*10^-5, t = 1000, e = 10^-12, F);
  F = (c -> (1 - 38/100)*log(exp(c)/(t - (t - exp(c))*exp(-s*h)))
            - bm(mHe)*(s*h + log((t - (t - exp(c))*exp(-s*h))/exp(c)))/(s*t));
  check("10 far above, d ln n_i/d ln T0 = (1 + alpha) + b/(sigma T_inf)",
    near(dd(F, log(380), e), (1 - 38/100) + bm(mHe)/(s*t), 10^-20));
}

\\ 11-12: MSIS's form sigma = G/(T_inf - T0): T'(0) = G; far above d ln n_i/d(1/G) = -b_i (T_inf - T0) ln(T_inf/T0)/T_inf.
{
  my(h = 3*10^6, t = 1000, Gm = 16/1000, e = 10^-9);
  check("11 sigma = G/(T_inf - T0) has T'(0) = G", near(dd(x -> temp(t, Gm/(t - T0), x), 0, 10^-15), Gm, 10^-25));
  check("12 far above, d ln n_i/d(1/G) = -b (T_inf - T0) ln(T_inf/T0)/T_inf",
    near(dd(v -> lnn(t, 1/(v*(t - T0)), h, bm(mO), 0), 1/Gm, e), -bm(mO)*(t - T0)*log(t/T0)/t, 10^-15));
}

\\ The numbers the .mac prints, recomputed, and the remainder of item 2 at GOCE's lowest height.
{
  my(r1 = 299/10^7, cap = 6/10^5, ok = 1, a, b);
  foreach([[700, 9.568, 19.2], [1000, 18.538, 37.2], [1300, 27.508, 55.2]], w,
    if (!near(r1*(w[1] - T0)*1000, w[2], 10^-12) || !near(cap*(w[1] - T0)*1000, w[3], 10^-12), ok = 0));
  check("T'(120 km) at R1's sigma and at the bound", ok);
  check("f(700)/f_max = 0.90148108825895, f(1300)/f_max = 0.97728577975439",
    near(f(700)*exp(1)*T0, 0.90148108825895, 10^-13) && near(f(1300)*exp(1)*T0, 0.97728577975439, 10^-13));
  a = -(bm(mN2) - bm(mO))*f(1000)*(1/r1 - 1/cap);
  b = -(bm(mN2) - bm(mHe))*f(1000)*(1/r1 - 1/cap);
  check("sigma 0.0299 -> 0.06/km at 1000 K: ln(n_O/n_N2) -0.2215965026589, ln(n_He/n_N2) -0.4428757537908",
    near(a, -0.2215965026589, 10^-12) && near(b, -0.4428757537908, 10^-12));
  a = -(bm(mN2) - bm(mO))*f(1000)/cap;
  b = -(bm(mN2) - bm(mHe))*f(1000)/cap;
  check("sigma 0.06/km -> oo at 1000 K: ln(n_O/n_N2) -0.2201241006479, ln(n_He/n_N2) -0.4399330577523",
    near(a, -0.2201241006479, 10^-12) && near(b, -0.4399330577523, 10^-12));
  check("MSIS form: (T_inf - T0) ln(T_inf/T0)/T_inf = 0.27927272 at 700 K, 0.87042494 at 1300 K",
    near((700 - T0)*log(700/T0)/700, 0.27927272, 10^-7) && near((1300 - T0)*log(1300/T0)/1300, 0.87042494, 10^-7));
  \\ At 225 km the remainder ln(T/T_inf)/sigma is a few per cent of delta at R1's sigma, below 0.4 % at the bound.
  my(h = geo(225000), rem1 = -log(temp(1000, r1, h)/1000)/log(1000/T0),
     rem2 = -log(temp(1000, cap, h)/1000)/log(1000/T0));
  print("remainder / delta at 225 km, 1000 K: R1's sigma ", rem1*1., ", the bound ", rem2*1.);
  check("the remainder at 225 km is below 4 % of delta at R1's sigma and below 0.4 % at the bound",
    rem1 > 0 && rem1 < 4/100 && rem2 > 0 && rem2 < 4/1000);
}
