/* Second engine for derivations/sdtm_two_scale_excess.mac: the two-time-scale flux excess at 60 digits.
   The trailing mean M_W is taken here as the exact integral of the held daily flux over the last W days,
   piece by piece, not through the .mac's closed form. Prints `PASS` lines; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/sdtm_two_scale_excess.gp </dev/null                                 */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
near(a, b, tol) = abs(a - b) <= tol*max(1, abs(b));

/* A synthetic daily F10.7, x[1] the row's day and x[k] k - 1 days before it: 120 days of a 27-day rotation
   on a slow decline, with a flare on day 5, at 60 digits. */
x = vector(120, k, 150 - k/4 + 30*sin(2*Pi*k/27) + if (k == 5, 90, 0));
/* The held flux's integral over [-W, 0]: day k covers [-k, -k + 1]. */
held_mean(W) = {
  my(s = 0, k = 1);
  while (k - 1 < W, s += x[k]*min(1, W - (k - 1)); k++);
  s/W;
}
closed(W) = my(n = floor(W)); (sum(k = 1, n, x[k]) + (W - n)*if (W > n, x[n + 1], 0))/W;
{
  my(M81 = held_mean(81), Fb81 = M81 + 7/10, F = x[2], Wt = 13/2, Fw, df, ds, d);
  Fw = Fb81 + held_mean(81) - M81;
  check("1 at W = 81 the slow part vanishes", Fw - Fb81 == 0);
  check("2 and the fast part is the shipped excess", (F - Fw)/100 == (F - Fb81)/100);
  Fw = Fb81 + held_mean(Wt) - M81; df = (F - Fw)/100; ds = (Fw - Fb81)/100; d = (F - Fb81)/100;
  check("3 the two parts add to the shipped excess", near(df + ds, d, 1e-55));
}
{
  my(ok = 1);
  for (i = 1, 200, my(W = 1 + 80*i/200.); ok = ok && near(held_mean(W), closed(W), 1e-50));
  check("5 the closed form is the held flux's mean over the last W days", ok);
}
{
  my(ok = 1);
  for (n = 1, 80, ok = ok && near(held_mean(n - 1e-40), held_mean(n), 1e-35));
  check("6 continuous at every whole W", ok);
}
{
  my(save = x);
  x = vector(120, k, 1234/10);
  check("7 a constant flux is its own mean", near(held_mean(17/3), 1234/10, 1e-55) && held_mean(81) == 1234/10);
  x = save;
}
{
  my(W = 657/100, h = 1e-25, n = floor(W), slope);
  slope = (held_mean(W + h) - held_mean(W - h))/(2*h);
  check("8 dM_W/dW = (x_{n+1} - M_W)/W inside a day", near(slope, (x[n + 1] - held_mean(W))/W, 1e-40));
}
