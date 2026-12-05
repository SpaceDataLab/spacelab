/* Second engine for derivations/epoch_range.mac: the range an Epoch holds (plans/18 D-57, Ф32.O).

   The calendar's ends are counted a second way: whole 400-year cycles of 146097 days, then the
   remaining years summed one by one with the Gregorian rule. From them the four ends of the range
   in nanoseconds since J2000, which must equal the literals time.rs's test holds; the 32.184 s
   headroom inside i128; the i64 and f64 facts the code relies on.

   Two planted defects must be caught: a calendar without the 400-year rule moves the first day,
   and a TAI range equal to TT's (no 32.184 s shift) lets tai_to_tt leave TT's range at the top.

       gp -q -f derivations/epoch_range.gp </dev/null                                             */

default(path, "derivations:."); read("binary64.gp");

leap(y) = (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0));
leap_no400(y) = (y % 4 == 0) && (y % 100 != 0);
/* Days from 1970-01-01 to 1 January of year y: whole cycles, then year by year. */
jan1(y, isleap) = {
  my(q = (y - 1970) \ 400, base = 1970 + 400 * q, cycle = 0, n);
  for (k = 1970, 2369, cycle += 365 + isleap(k));
  n = q * cycle;
  for (k = base, y - 1, n += 365 + isleap(k));
  n
};

ymin = -2^31; ymax = 2^31 - 1;
first = jan1(ymin, leap); last = jan1(ymax + 1, leap) - 1;
D = 86400 * 10^9; noon = 43200 * 10^9; c = 32184 * 10^6;
tt_lo = (first - 10957) * D - noon;
tt_hi = (last + 1 - 10957) * D - noon - 1;
tai_lo = tt_lo - c; tai_hi = tt_hi - c;

check(name, ok) = if (ok, print(name, ": ok"), print("FAIL: ", name));
check("first day is days_from_civil(i32::MIN, 1, 1)", first == -784353015833);
check("last day is days_from_civil(i32::MAX, 12, 31)", last == 784351576776);
check("TT range", [tt_lo, tt_hi] == [-67768101514699200000000000, 67767975286804799999999999]);
check("TAI range", [tai_lo, tai_hi] == [-67768101514699232184000000, 67767975286804767815999999]);
check("32.184 s inside i128", tai_lo - c >= -2^127 && tt_hi + c <= 2^127 - 1);
check("i64 inside both ranges", tai_lo <= -2^63 && 2^63 - 1 <= tai_hi);
check("day numbers below 2^40 and 2^53", vecmax(apply(x -> abs(floor(x / D)), [tt_lo, tt_hi, tai_lo, tai_hi])) < 2^40);
/* tai_to_tt maps TAI's range onto TT's exactly. */
onto(lo, hi) = [lo + c, hi + c] == [tt_lo, tt_hi];
check("tai_to_tt is onto", onto(tai_lo, tai_hi));

/* Planted defects. */
planted_first = jan1(ymin, leap_no400);
check("planted: a calendar without the 400-year rule is caught", planted_first != first);
check("planted: an unshifted TAI range is caught", !onto(tt_lo, tt_hi));
