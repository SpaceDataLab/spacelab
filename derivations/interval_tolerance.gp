/* Second engine for derivations/interval_tolerance.mac (plans/20 §5.11 W3, docs/verification.md §10.70), at
   60 digits by another route: the normal quantiles as roots of erfc; Student's t quantiles the tool takes
   from scipy, from the quadrature of the density; the Bonferroni normal quantiles of the joint coverage
   test; the block sandwich's expectation by enumeration of a binomial; and the tool's family-robust scale at
   an exact input, rounded to binary64 for tools/test_interval_tolerance.py. Prints `PASS` lines and the
   numbers; a failed check prints `FAIL`.

       timeout 300 gp -q -f derivations/interval_tolerance.gp </dev/null                                    */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);
check(name, ok) = print(name, if (ok, ": PASS", ": FAIL"));
Phi(t) = erfc(-t/sqrt(2))/2;
q = solve(x = 1, 2, Phi(x) - 95/100);
q95 = solve(x = 1, 3, Phi(x) - 975/1000);
check("q is the f64 the generator ships, 1.6448536269514727", f64(q) == f64(1.6448536269514727));
check("q agrees with Maxima's 45 digits", abs(q - 1.64485362695147271486384890799163213608319574) < 1e-44);
check("q95 is the f64 the crate ships, 1.959963984540054", f64(q95) == f64(1.9599639845400543));
check("q95 agrees with Maxima's pinned 30 digits", abs(q95 - 1.95996398454005423552459443052) < 1e-29);
check("1 a scale at the family's own covers erf(q/sqrt 2) = 0.9", abs(1 - erfc(q/sqrt(2)) - 9/10) < 1e-55);

/* Student's t: F(x) = 1/2 + int_0^x f. */
tdens(t, nu) = gamma((nu + 1)/2)/(sqrt(nu*Pi)*gamma(nu/2))*(1 + t^2/nu)^(-(nu + 1)/2);
tq(nu, p) = solve(x = 0, 40, 1/2 + intnum(t = 0, x, tdens(t, nu)) - p);
{
  foreach([90, 95, 99], g,
    for (nu = 4, 30,
      printf("t nu %d gamma 0.%d: %.25g\n", nu, g, tq(nu, g/100))));
  check("t at nu = 2 has the closed form x = (2p - 1) sqrt(2/(1 - (2p - 1)^2)), p = 0.95",
    abs(tq(2, 95/100) - (9/10)*sqrt(2/(1 - 81/100))) < 1e-40);
  check("t's 0.95 quantile tends to q", abs(tq(10^8, 95/100) - q) < 1e-7);
}

/* Bonferroni: the joint test of K pairs at 95 % puts 0.025/K in the lower tail of each. */
zK(K) = solve(x = 0, 10, Phi(x) - (1 - 1/(40*K)));
{
  for (K = 1, 60, printf("z K %d: %.25g\n", K, zK(K)));
  check("z at K = 1 is q95", abs(zK(1) - q95) < 1e-50);
}

/* The sandwich's expectation, enumerated: B blocks of m rows, each block's covered count binomial(m, p0),
   independent. E[(B/(B - 1)) sum (S_b - p_hat m)^2/(B m)^2] against Var(p_hat) = m p0 (1 - p0)/(B m^2). */
sandwich_mean(B, m, p0) = {
  my(total = 0, S, w, ph, v);
  forvec(x = vector(B, i, [0, m]),
    w = prod(i = 1, B, binomial(m, x[i])*p0^x[i]*(1 - p0)^(m - x[i]));
    ph = vecsum(x)/(B*m);
    v = (B/(B - 1))*sum(i = 1, B, (x[i] - ph*m)^2)/(B*m)^2;
    total += w*v);
  total
}
{
  my(ok = 1);
  foreach([[2, 3], [3, 2], [3, 4], [4, 3], [5, 2]], bm,
    my(B = bm[1], m = bm[2], p0 = 9/10);
    ok = ok && sandwich_mean(B, m, p0) == m*p0*(1 - p0)/(B*m^2));
  check("7 the sandwich is unbiased for equal blocks, by enumeration, in exact rationals", ok);
  my(S = [3, 5, 2, 7, 9], n = [4, 6, 3, 8, 10], ph = vecsum(S)/vecsum(n));
  check("6 the residuals S_b - p_hat n_b sum to 0, exactly", sum(i = 1, #S, S[i] - ph*n[i]) == 0);
}

/* The tool's scale at an exact input: three cells, J = 3, 4, 2 families, log scales l in each. The
   cell's factor is exp(mean(l) + t_nu(0.95) w sqrt(1 + 1/J)), w^2 = sum (l - mean)^2/nu, nu = sum(J - 1). */
{
  my(cells = [[-3/10, 1/20, 1/5], [-1/10, 1/5, 1/4, -1/5], [3/100, -1/50]], nu = 0, ss = 0, t, w, f);
  for (c = 1, #cells, my(l = cells[c], mu = vecsum(l)/#l);
    nu += #l - 1; ss += sum(i = 1, #l, (l[i] - mu)^2));
  w = sqrt(ss/nu);
  t = tq(nu, 95/100);
  printf("sample nu %d omega %.25g t %.25g\n", nu, w, t);
  for (c = 1, #cells, my(l = cells[c], mu = vecsum(l)/#l);
    f = exp(mu + t*w*sqrt(1 + 1/#l));
    printf("sample factor %d: %.25g f64 %.17g\n", c, f, f64(f)));
  check("the sample's nu is 6", nu == 6);
}
