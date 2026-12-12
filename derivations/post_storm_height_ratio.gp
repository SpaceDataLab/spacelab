/* Second engine for derivations/post_storm_height_ratio.mac (plans/18 Ф23.AC): the height ratio of a pure
   temperature change under SDTM-1's profile, by another route. I1 = int_0^x dx'/T(x') is integrated by intnum
   at 60 digits, not taken from Maxima's closed form, and d ln rho/d T∞ is a central difference of step 1e-20 in
   ln T∞, not the closed form Maxima proves. Checked against Maxima's printed values: F127's bands (their least
   and greatest r and where), the table of r against T∞, the mass fractions and one-species ratios, the pinned
   values of tools/test_post_storm_anatomy.py; and items 5 and 7's limits on one species. Prints `PASS` lines;
   a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/post_storm_height_ratio.gp </dev/null                                */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*abs(b);
R = 6356766; z0 = 120000; g0 = 980665/100000*(R/(R + z0))^2; kB = 1380649/10^29; amu = 166053906892/10^38;
TB = 380;
sgR1 = 33370562963336444/10^21; sgBase = 3341439818644104/10^20; sgWind = 3260713128312733/10^20;
sp = [[280134/10^4, 4*10^17, 0], [319988/10^4, 75*10^15, 0], [159994/10^4, 76*10^15, 0], \
      [39948/10^3, 18*10^14, 0], [40026/10^4, 34*10^12, -38/100]];
geo(z) = (z - z0)*(R + z0)/(R + z);
temp(t, s, x) = t - (t - TB)*exp(-s*x);
i1(t, s, h) = intnum(x = 0, h, 1/temp(t, s, x));
lnparts(t, s, h) = {
  my(i = i1(t, s, h), tt = temp(t, s, h));
  vector(5, k, log(sp[k][1]*amu*sp[k][2]) + (1 + sp[k][3])*log(TB/tt) - sp[k][1]*amu*g0/kB*i);
}
lse(v) = my(m = vecmax(v)); m + log(sum(k = 1, #v, exp(v[k] - m)));
lnrho(t, s, h) = lse(lnparts(t, s, h));
/* d ln rho/d T∞ (per kelvin), by a central difference in ln T∞. */
E = 10^-20;
dln(t, s, h) = (lnrho(t*exp(E), s, h) - lnrho(t*exp(-E), s, h))/(2*E*t);
dlnone(k, t, s, h) = (lnparts(t*exp(E), s, h)[k] - lnparts(t*exp(-E), s, h)[k])/(2*E*t);
w(k, t, s, h) = my(v = lnparts(t, s, h)); exp(v[k] - lse(v));
r(t, s, za, zb) = dln(t, s, geo(zb))/dln(t, s, geo(za));

/* F127's bands on T∞ 800-1300 K: Maxima's least and greatest r on its 1 K grid, and where. The least lies at
   1300 K and the greatest at 870 K (Swarm: 800 K and 1010 K); here r at those points, and r on a 10 K grid and
   on the 1 K grid within 10 K of the interior extreme, never outside Maxima's range. */
{
  my(cases = [[sgR1, 400900, 490500, 1.2201062899800503, 1300, 1.262090258447582, 870],
              [sgR1, 482500, 518100, 1.0603478817308385, 800, 1.079825413321246, 1010],
              [sgBase, 400900, 490500, 1.22008347512018, 1300, 1.2620678956454559, 870],
              [sgBase, 482500, 518100, 1.060358845872689, 800, 1.079821770975314, 1010],
              [sgWind, 400900, 490500, 1.2205140559838117, 1300, 1.2624873828624412, 871],
              [sgWind, 482500, 518100, 1.060150816371774, 800, 1.0798900451544386, 1012]], ok = 1, c, v);
  for (j = 1, #cases, c = cases[j];
    ok = ok && near(r(c[5], c[1], c[2], c[3]), c[4], 1e-13) && near(r(c[7], c[1], c[2], c[3]), c[6], 1e-13);
    forstep (t = 800, 1300, 10, v = r(t, c[1], c[2], c[3]); ok = ok && v >= c[4]*(1 - 1e-13) && v <= c[6]*(1 + 1e-13));
    for (t = c[7] - 10, c[7] + 10, v = r(t, c[1], c[2], c[3]); ok = ok && v <= c[6]*(1 + 1e-13)));
  check("F127's bands, 1.22-1.26 and 1.06-1.08 at three sigmas: the extremes and a 10 K grid against Maxima to 1e-13", ok);
}

/* The table of r against T∞ at R1's sigma. */
{
  my(pairs = [[400900, 490500], [430000, 500000], [350000, 470000], [300000, 450000], [482500, 518100], [460000, 520000]],
     temps = [600, 700, 800, 1000, 1300, 1600, 2000],
     maxr = [[1.0518124201201235, 1.2076423470794604, 1.2559494945594807, 1.251713501586483, 1.2201062899800503, 1.2191957383108685, 1.246089947839874],
             [0.9685857113894931, 1.1179893901772864, 1.1718787270242683, 1.181961460960384, 1.1585486911584535, 1.1526917274991606, 1.1676329904153195],
             [1.2884115960429858, 1.4130820915564133, 1.430672243447927, 1.3918935915827222, 1.359982875901336, 1.3815259697343691, 1.4408966152347449],
             [1.6310204032934021, 1.691802457340425, 1.6695628490924124, 1.6097822935586688, 1.6096541506409918, 1.6773947503385969, 1.7956880809465114],
             [0.912903991789007, 1.0152582136801556, 1.0603478817308385, 1.0798027134999462, 1.0720239780139722, 1.066146999477451, 1.0691150862751448],
             [0.8907313823459218, 1.048163434979163, 1.1164147091916123, 1.1428918155920347, 1.127028460917424, 1.1180552426001997, 1.1253683587516412]],
     ok = 1);
  for (i = 1, #pairs, for (j = 1, #temps,
    ok = ok && near(r(temps[j], sgR1, pairs[i][1], pairs[i][2]), maxr[i][j], 1e-13)));
  check("r against T_inf, six height pairs and seven temperatures, against Maxima to 1e-13", ok);
}

/* The composition at R1's sigma: N2, O, He mass fractions, and at 1000 K the one-species and oxygen-change ratios. */
{
  my(z = [400900, 490500, 482500, 518100], ok = 1,
     maxw = [[[0.03154092752124101, 0.9318778777940934, 0.03552874178612706], [0.005822908582337062, 0.8385725740228132, 0.15548968637466698],
              [0.006828339983811476, 0.8551228138804615, 0.13790779486912938], [0.0032971200667005246, 0.7670473621909137, 0.22960006426784574]],
             [[0.13380008292252082, 0.8507473343485823, 0.008011163409493031], [0.04794351658654127, 0.9238868491504362, 0.026325766847446235],
              [0.0527260862557563, 0.9213682488478911, 0.023810849080581176], [0.03440371538125302, 0.9274598024616454, 0.03695301948572387]],
             [[0.2641932035789731, 0.7130996825926784, 0.0031532545246591367], [0.13413990144659432, 0.8495852742221575, 0.008804800198913455],
              [0.14310084058667186, 0.8406463083338974, 0.008081546791804605], [0.10682751012502545, 0.8759648015005043, 0.011748805606289867]]],
     temps = [700, 1000, 1300], ks = [1, 3, 5], h1, h2);
  for (i = 1, 3, for (j = 1, 4, for (k = 1, 3,
    ok = ok && near(w(ks[k], temps[i], sgR1, geo(z[j])), maxw[i][j][k], 1e-13))));
  h1 = geo(400900); h2 = geo(490500);
  ok = ok && near(dlnone(1, 1000, sgR1, h2)/dlnone(1, 1000, sgR1, h1), 1.3429759289297745, 1e-13)
          && near(dlnone(3, 1000, sgR1, h2)/dlnone(3, 1000, sgR1, h1), 1.3809151612152846, 1e-13)
          && near(dlnone(5, 1000, sgR1, h2)/dlnone(5, 1000, sgR1, h1), 1.6156900231976785, 1e-13)
          && near(w(3, 1000, sgR1, h2)/w(3, 1000, sgR1, h1), 1.0859709009348315, 1e-13);
  h1 = geo(482500); h2 = geo(518100);
  ok = ok && near(dlnone(5, 700, sgR1, h2)/dlnone(5, 700, sgR1, h1), 1.134468510265656, 1e-13)
          && near(w(3, 700, sgR1, h2)/w(3, 700, sgR1, h1), 0.8970025705549007, 1e-13);
  check("mass fractions, one-species ratios and the oxygen-change ratio against Maxima to 1e-13", ok);
}

/* The pinned values, against Maxima's 40-digit bfloats. */
{
  my(ok = 1);
  ok = ok && near(r(1000, sgR1, 400900, 490500), 1.251713501586483233050657142155439980247, 1e-35);
  ok = ok && near(r(700, sgR1, 482500, 518100), 1.015258213680155265789782857666606185442, 1e-35);
  ok = ok && near((lnrho(900, sgR1, geo(490500)) - lnrho(1000, sgR1, geo(490500)))
                  /(lnrho(900, sgR1, geo(400900)) - lnrho(1000, sgR1, geo(400900))), 1.257271721617262178506329336229799100322, 1e-35);
  ok = ok && near(lnrho(1000, sgR1, geo(450000)), -27.12188506201398961575875163268658205096, 1e-38);
  check("the pinned r, finite R and ln(rho/s) against Maxima's 40 digits to 1e-35", ok);
}

/* Items 5 and 7 on one species (O, alpha 0) at T∞ 1000 K: far above, T∞ d ln f/d T∞ - beta x/T∞ -> K; and with
   sigma 1e3 times R1's, the isothermal limit beta x/T∞ - 1. */
{
  my(b = sp[3][1]*amu*g0/kB, t = 1000, x = 10^7, K, c, ok = 1);
  K = -1 + b*(log(t/TB) - 1)/(sgR1*t);
  c = t*dlnone(3, t, sgR1, x);
  ok = ok && near(c - b*x/t, K, 1e-30);
  c = t*dlnone(3, t, 1000*sgR1, 200000);
  ok = ok && abs(c - (b*200000/t - 1)) < 1e-2;
  check("items 5 and 7: the far-above constant K to 1e-30, and the isothermal limit at 1000 sigma to 1e-2", ok);
}
