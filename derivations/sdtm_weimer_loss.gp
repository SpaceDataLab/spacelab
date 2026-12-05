/* Second engine for derivations/sdtm_weimer_loss.mac: Weimer's loss as the delta form, at 60 digits. The physical
   pair and the rescaled pair are integrated apart by RK4 and compared, rather than transformed symbolically;
   the frozen step is checked against intnum.
   Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_weimer_loss.gp </dev/null                                       */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*max(1, abs(b));
rk4(f, y0, t, n) = {
  my(y = y0, s = t/n, k1, k2, k3, k4);
  for (i = 1, n, k1 = f(y); k2 = f(y + s/2*k1); k3 = f(y + s/2*k2); k4 = f(y + s*k3);
    y = y + s/6*(k1 + 2*k2 + 2*k3 + k4));
  y;
}
/* Weimer's constants in hours, GW and K; beta is 1e-4 per GW per 4 min step. */
alpha = 708e-6*60; tauc = 16.3; gam = 395e-7*60; tauNO = 14.9; beta = 1e-4/4*60; eps = 544.;
Theta = alpha*tauc; Hs = 1/(gam*beta*tauNO*tauc);

/* 1-3: a 12 h storm at 600 GW from rest, then 24 h quiet, at T_S = 1000 K: T_S + dT against T_q + Theta D. */
{
  my(TS = 1000, delta = (TS - eps)/Theta, phys, resc, y = [0, 0]~, z = [0, 0]~, ok = 1);
  forstep (k = 1, 2, 1,
    my(P = [600, 0][k], t = [12, 24][k]);
    phys = (v -> [alpha*P - v[1]/tauc - gam*v[2]*(TS + v[1] - eps), beta*P - v[2]/tauNO]~);
    resc = (v -> [(P - v[1])/tauc - (v[1] + delta)*v[2]/(tauc*Hs), (P - v[2])/tauNO]~);
    y = rk4(phys, y, t, 1200); z = rk4(resc, z, t, 1200);
    ok = ok && near(TS + y[1], TS + Theta*z[1], 1e-40) && near(y[2], beta*tauNO*z[2], 1e-40));
  check("1-3 the physical pair is the rescaled delta form, through a storm and its recovery", ok);
  check("7 after the storm the state has overcooled below zero (T_S > eps)", z[1] < 0);
}
/* 5-6: the steady state under a held drive, and the thermostat at a large drive, at two quiet temperatures. */
{
  my(ok = 1, Tq, delta, H, D, f);
  for (k = 1, 2, Tq = [700, 1200][k]; delta = (Tq - eps)/Theta;
    H = 300; f = (v -> [(H - v[1])/tauc - (v[1] + delta)*v[2]/(tauc*Hs), (H - v[2])/tauNO]~);
    D = rk4(f, [0, 0]~, 2000, 4000)[1];
    ok = ok && near(D, H*(Hs - delta)/(Hs + H), 1e-30);
    H = 10^12; ok = ok && near(Tq + Theta*H*(Hs - delta)/(Hs + H), eps + Theta*Hs, 1e-8));
  check("5-6 the steady state, and one thermostat temperature at any T_q", ok);
}
/* 8: the frozen step with delta held, against the variation of constants integrated by intnum with N frozen
   at nbar: D(h) = exp(-k h) (D0 + int_0^h exp(k s) (H - dl c)/tau_c ds), k = (1 + c)/tau_c. */
{
  my(H = 250, nbar = 140, dl = 300, D0 = 40, h = 3, c = nbar/Hs, tgt = (H - dl*c)/(1 + c), k, exact, num);
  exact = tgt + (D0 - tgt)*exp(-(1 + c)*h/tauc);
  k = (1 + c)/tauc;
  num = exp(-k*h)*(D0 + intnum(s = 0, h, exp(k*s)*(H - dl*c)/tauc));
  check("8 the frozen step with delta held is exact", near(exact, num, 1e-40));
}
/* 9: R1's numbers at its printed digits. */
{
  my(dl = vector(3, k, ([700, 1000, 1200][k] - eps)/Theta));
  check("9 Theta 0.692 K/GW, H_s 1158 GW, delta 225 / 659 / 947 GW",
    round(1000*Theta) == 692 && round(Hs) == 1158 && round(dl) == [225, 659, 947]);
  check("9 1 - delta/H_s 0.81 / 0.43 / 0.18, thermostat 1346 K",
    round(vector(3, k, 100*(1 - dl[k]/Hs))) == [81, 43, 18] && round(eps + Theta*Hs) == 1346);
}
