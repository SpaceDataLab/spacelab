/* Second engine for derivations/footprint_ngon_sag.mac: the dip of a footprint's drawn N-gon inside
   its cap, from the vectors, at 60 digits.

   For each cap radius theta and vertex count N: two neighbours V1, V2 on the cap's boundary about
   C = (0, 0, 1), the chord's points P(s) = (1 - s) V1 + s V2 at 2001 values of s, and the largest
   angle-deficit theta - angle(C, P(s)) among them, which must be the midpoint's and equal the closed
   form theta - atan(cos(pi/N) tan(theta)). Then, over a grid of theta, the largest dip, which must
   not exceed atan((1 - c)/(2 sqrt(c))) and must come within the grid's resolution of it, at
   tan(theta) = 1/sqrt(c). Prints the maximum at N = 360 in radians and in metres on a = 6378137 m.

       gp -q -f derivations/footprint_ngon_sag.gp </dev/null                                   */

default(path, "derivations:."); read("binary64.gp");
default(realprecision, 60);

ang(u, v) = arg(u * v~ + I * sqrt(norml2([u[2]*v[3] - u[3]*v[2], u[3]*v[1] - u[1]*v[3], u[1]*v[2] - u[2]*v[1]])));
C = [0, 0, 1];
dip_vectors(th, N) = {
  my(ph = Pi/N, v1 = [sin(th)*cos(ph), -sin(th)*sin(ph), cos(th)], v2 = [sin(th)*cos(ph), sin(th)*sin(ph), cos(th)],
     best = -1, at = -1);
  for (k = 0, 2000, my(s = k/2000, p = (1 - s)*v1 + s*v2, d = th - ang(C, p)); if (d > best, best = d; at = s));
  [best, at]
};
dip_closed(th, N) = th - atan(cos(Pi/N)*tan(th));
sag_max(N) = my(c = cos(Pi/N)); atan((1 - c)/(2*sqrt(c)));

worst = 0;
{
foreach ([12, 72, 360], N,
  foreach ([1/100, 3/10, 1, 3/2, atan(1/sqrt(cos(Pi/N)))], th,
    my(r = dip_vectors(th, N), e = abs(r[1] - dip_closed(th, N)));
    if (r[2] != 1/2, print("FAIL: the deepest point is not the midpoint at N = ", N, ", theta = ", th));
    worst = max(worst, e)));
if (worst > 1e-50, print("FAIL: vectors and closed form differ by ", worst), print("closed form matches the vectors: ", worst < 1e-50));
}
{
foreach ([12, 72, 360], N,
  my(grid = 0, m = sag_max(N));
  for (k = 1, 20000, my(th = k/20000 * Pi/2 * (1 - 1/10^9)); grid = max(grid, dip_closed(th, N)));
  if (grid > m * (1 + 1e-40) || m - grid > m * 1e-6,
      print("FAIL: the grid maximum ", grid, " is not the closed form ", m, " at N = ", N),
      print("N = ", N, ": maximum dip ", m, " rad, grid within ", (m - grid)/m)));
}
print("sag_max_rad_at_360 = ", sag_max(360));
print("sag_max_m_at_360 = ", 6378137 * sag_max(360));
