/* The S2 sample of the calendar model (plans/18 F132, Ф32.O): days since 1970-01-01, the date and
   its leap flag, for named dates and for 40 days spread over the whole i32 calendar. The count here
   is independent of Hinnant's eras: whole years of 365 days plus F(y), the leap years before y, then
   whole months; the inverse searches for the year. calendar_model_sample.txt is this file's output.
   verify.sh regenerates it and diffs it, calendar_inverse_exhaustion.gp checks its own model on it,
   the SMT files' definitions are evaluated on it, and calendar.rs's test reads it.

       gp -q -f derivations/calendar_model_sample.gp </dev/null > derivations/calendar_model_sample.txt */

default(path, "derivations:."); read("binary64.gp");

leap(y) = (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0));
dim(y, m) = if(m == 2, if(leap(y), 29, 28), if(m == 4 || m == 6 || m == 9 || m == 11, 30, 31));
F(y) = floor((y - 1) / 4) - floor((y - 1) / 100) + floor((y - 1) / 400);
jan1(y) = 365 * (y - 1970) + F(y) - F(1970);
count(y, m, d) = jan1(y) + sum(k = 1, m - 1, dim(y, k)) + d - 1;
date(z) = {
  my(y = 1970 + floor(z * 400 / 146097), m = 1);
  while (jan1(y) > z, y--); while (jan1(y + 1) <= z, y++);
  my(r = z - jan1(y)); while (r >= dim(y, m), r -= dim(y, m); m++); [y, m, r + 1]
};
line(y, m, d) = print(count(y, m, d), " ", y, " ", m, " ", d, " ", leap(y) * 1);

lo = -2^31; hi = 2^31 - 1;
{ named = [[lo, 1, 1], [lo, 12, 31], [-4713, 11, 24], [-401, 2, 28], [-400, 2, 29], [-400, 3, 1],
  [-100, 2, 28], [-100, 3, 1], [-1, 12, 31], [0, 1, 1], [0, 2, 29], [0, 3, 1], [1, 1, 1],
  [1600, 2, 29], [1858, 11, 17], [1900, 2, 28], [1900, 3, 1], [1969, 12, 31], [1970, 1, 1],
  [1972, 6, 30], [2000, 1, 1], [2000, 2, 29], [2016, 12, 31], [2100, 2, 28], [2100, 3, 1],
  [9999, 12, 31], [hi, 1, 1], [hi, 12, 31]]; }
for (i = 1, #named, line(named[i][1], named[i][2], named[i][3]));
first = jan1(lo); last = jan1(hi + 1) - 1; span = last - first + 1;
for (k = 1, 40, my(c = date(first + (k * 11400714819323198485) % span)); line(c[1], c[2], c[3]));
