/* Second engine for derivations/sdtm_sigma_flux.mac: the flux-dependent profile shape on the shipped five-species
   profile, by central differences at 60 digits. Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_sigma_flux.gp </dev/null                                        */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*max(1, abs(b));

R = 6356766; z0 = 120000; g0 = 980665/100000*(R/(R + z0))^2;
kB = 1380649/10^29; amu = 166053906892/10^38; TB = 380; sgs = 3341439818644104/10^20;
{species = [[280134/10^4, 4*10^17, 0], [319988/10^4, 75*10^15, 0], [159994/10^4, 76*10^15, 0],
            [39948/10^3, 18*10^14, 0], [40026/10^4, 34*10^12, -38/100]];}
geo(z) = (z - z0)*(R + z0)/(R + z);
lnrho(t, s, h) = {
  my(tt = t - (t - TB)*exp(-s*h), i = (s*h + log(tt/TB))/(s*t), acc = 0, sp);
  for (k = 1, 5, sp = species[k]; acc += sp[1]*amu*sp[2]*(TB/tt)^(1 + sp[3])*exp(-sp[1]*amu*g0/kB*i));
  log(acc);
}
sig(s0, F, p) = s0*(F/150)^p;
{
  my(t = 950, h = geo(260000), F = 95, p = -0.4, e = 1e-20, s = sig(sgs, F, p), csig, dp, ds0);
  check("1 p = 0 is the shipped sigma0", sig(sgs, F, 0) == sgs);
  check("2 d ln sigma/d ln F = p",
    near((log(sig(sgs, F*(1 + e), p)) - log(sig(sgs, F*(1 - e), p)))/(log(1 + e) - log(1 - e)), p, 1e-30));
  check("3 at F = 150 the shape is sigma0", near(sig(sgs, 150, p), sgs, 1e-55));
  csig = s*(lnrho(t, s*(1 + e), h) - lnrho(t, s*(1 - e), h))/(2*e*s);
  dp = (lnrho(t, sig(sgs, F, p + e), h) - lnrho(t, sig(sgs, F, p - e), h))/(2*e);
  ds0 = (lnrho(t, sig(sgs*(1 + e), F, p), h) - lnrho(t, sig(sgs*(1 - e), F, p), h))/(2*e*sgs);
  check("4 d ln rho/d p = c_sig ln(F/150)", near(dp, csig*log(F/150), 1e-30));
  check("5 d ln rho/d sigma0 = c_sig/sigma0", near(ds0, csig/sgs, 1e-30));
}
