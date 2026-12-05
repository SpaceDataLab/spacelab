/* The calendar's inverse round trip, by exhaustion over two 400-year eras (plans/18 F132, Ф32.O).

   civil_from_days(days_from_civil(y, m, d)) = (y, m, d) for every valid date of the March-based
   eras starting -0400-03-01 and 0000-03-01: 2 x 146097 dates. With the era-shift lemmas of both
   maps (calendar_era_shift_dfc.smt2, calendar_era_shift_cfd.smt2) and the 400-year period of the
   leap rule (calendar_leap_period.smt2), every valid date of every era follows: (y, m, d) =
   (y' + 400k, m, d) with (y', m, d) valid in the era of 0000, and
   cfd(dfc(y, m, d)) = cfd(dfc(y', m, d) + 146097k) = cfd(dfc(y', m, d)) + (400k, 0, 0) = (y, m, d).
   The forward round trip over the same days and the era shift of civil_from_days on a sample are
   checked as well; both are proved for all integers by the SMT files, so here they test the model.

   The model is crates/spacelab-core/src/calendar.rs; tdiv is Rust's truncating `/`. The planted
   defect, Hinnant's 146096 for 146097 in civil_from_days, must fail the exhaustion.

       gp -q -f derivations/calendar_inverse_exhaustion.gp </dev/null                              */

default(path, "derivations:."); read("binary64.gp");

leap(y) = (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0));
dim(y, m) = if(m == 2, if(leap(y), 29, 28), if(m == 4 || m == 6 || m == 9 || m == 11, 30, 31));
tdiv(a, b) = if(a >= 0, a \ b, -((-a) \ b));
dfc(y, m, d) = { my(y2 = y - (m <= 2), era = tdiv(if(y2 >= 0, y2, y2 - 399), 400), yoe = y2 - era * 400,
                   doy = tdiv(153 * if(m > 2, m - 3, m + 9) + 2, 5) + d - 1,
                   doe = yoe * 365 + tdiv(yoe, 4) - tdiv(yoe, 100) + doy); era * 146097 + doe - 719468 };
cfd_with(days, cyc) = { my(z = days + 719468, era = tdiv(if(z >= 0, z, z - (cyc - 1)), cyc), doe = z - era * cyc,
                yoe = tdiv(doe - tdiv(doe, 1460) + tdiv(doe, 36524) - tdiv(doe, 146096), 365), y = yoe + era * 400,
                doy = doe - (365 * yoe + tdiv(yoe, 4) - tdiv(yoe, 100)), mp = tdiv(5 * doy + 2, 153),
                d = doy - tdiv(153 * mp + 2, 5) + 1, m = if(mp < 10, mp + 3, mp - 9)); [if(m <= 2, y + 1, y), m, d] };
cfd(days) = cfd_with(days, 146097);

/* Inverse failures over the two eras for a given civil_from_days, and the number of dates. */
inverse_failures(f) = {
  my(n = 0, bad = 0);
  for (shift = -1, 0,
    for (y = 400 * shift, 400 * shift + 400,
      for (m = 1, 12,
        if ((y == 400 * shift && m <= 2) || (y == 400 * shift + 400 && m > 2), next);
        for (d = 1, dim(y, m),
          n++;
          if (f(dfc(y, m, d)) != [y, m, d], bad++)))));
  [n, bad]
};

check(name, ok) = if (ok, print(name, ": ok"), print("FAIL: ", name));
r = inverse_failures(cfd);
check(Str("inverse round trip on all ", r[1], " valid dates of two eras"), r == [2 * 146097, 0]);
bad = 0; for (z = -146097 - 719468, 146096 - 719468, my(c = cfd(z)); if (dfc(c[1], c[2], c[3]) != z, bad++));
check("forward round trip on the same 292194 days", bad == 0);
{ bad = 0; cnt = 0;
  forstep (e = -1000000, 1000000, 99991, forstep (z = -719468, -719468 + 146096, 911,
    cnt++; my(a = cfd(z), b = cfd(z + 146097 * e)); if (b != [a[1] + 400 * e, a[2], a[3]], bad++))); }
check(Str("era shift of civil_from_days on ", cnt, " samples"), bad == 0);
planted = inverse_failures(z -> cfd_with(z, 146096));
check("planted: a 146096-day era is caught by the exhaustion", planted[2] > 0);
{ bad = 0; rows = readstr("calendar_model_sample.txt");
  for (i = 1, #rows, my(v = apply(eval, strsplit(rows[i], " ")));
    if (dfc(v[2], v[3], v[4]) != v[1] || cfd(v[1]) != v[2..4] || leap(v[2]) != v[5], bad++)); }
check(Str("the model agrees with calendar_model_sample.txt on all ", #rows, " rows"), bad == 0 && #rows == 68);
