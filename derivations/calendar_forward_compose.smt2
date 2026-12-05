; Forward round trip, step 5 of 5 (plans/18 F132, Ф32.O): the composition. Claim, for every integer
; day `days`: civil_from_days(days) = (year, m, d) has 1 <= m <= 12 and 1 <= d <= the days of month
; m of year, its intermediates doe, yoe, doy, mp lie in [0, 146096], [0, 399], [0, 365], [0, 11],
; and days_from_civil(year, m, d) = days. The model is crates/spacelab-core/src/calendar.rs over
; unbounded integers, without the range check of civil_from_days; Kani's proofs exclude every i64
; overflow, so the model is the code.
;
; Here era, yoe, mp are free and doe, doy, d are bound to them by calendar.rs's own lines. The steps
; are the facts civil_from_days's values have, each proved in its own file for every value of its
; inputs, so they hold here at the values the code computes:
;   1 calendar_forward_era.smt2         doe in [0, 146096] for every days;
;   2 calendar_forward_year_of_era.smt2 at that doe: yoe in [0, 399], doy in [0, 365], and
;                                        doy = 365 only if yoe + 1 is a leap year of the era;
;   3 calendar_forward_month_day.smt2   at that doy: mp in [0, 11], 1 <= d <= the month's length
;                                        (February 29), d = 29 in February only at doy = 365;
;   4 calendar_forward_recovery.smt2    at that era, yoe, mp: days_from_civil's y2, era and month
;                                        index are yoe + 400 era, era and mp.
; Given them, the rest is the claim above: `unsat` of its negation proves it. With the bounds of
; steps 1-3 the intermediates' ranges are those steps' own conclusions.
;
;   timeout 60 z3 -T:50 calendar_forward_compose.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_forward_compose.smt2 -> unsat
; Planted twin (verify.sh): 719469 for 719468 in days_from_civil's epoch shift -> sat.
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
; model begin
(define-fun fw_m ((mp Int)) Int (ite (< mp 10) (+ mp 3) (- mp 9)))
(define-fun fw_year ((era Int) (yoe Int) (mp Int)) Int
  (ite (<= (fw_m mp) 2) (+ yoe (* era 400) 1) (+ yoe (* era 400))))
(define-fun fw_back ((era Int) (yoe Int) (mp Int) (d Int)) Int
  (let ((m (fw_m mp)))
  (let ((y2 (- (fw_year era yoe mp) (ite (<= m 2) 1 0))))
  (let ((era2 (tdiv (ite (>= y2 0) y2 (- y2 399)) 400)))
  (let ((yoe2 (- y2 (* era2 400))))
  (let ((doy2 (+ (tdiv (+ (* 153 (ite (> m 2) (- m 3) (+ m 9))) 2) 5) (- d 1))))
  (let ((doe2 (+ (- (+ (* yoe2 365) (tdiv yoe2 4)) (tdiv yoe2 100)) doy2)))
  (- (+ (* era2 146097) doe2) 719468))))))))
(define-fun fw_leap ((y Int)) Bool
  (and (= (mod y 4) 0) (or (not (= (mod y 100) 0)) (= (mod y 400) 0))))
(define-fun fw_dim ((y Int) (m Int)) Int
  (ite (= m 2) (ite (fw_leap y) 29 28) (ite (or (= m 4) (= m 6) (= m 9) (= m 11)) 30 31)))
; model end
(define-fun leap_in_era ((k Int)) Bool
  (and (= (mod k 4) 0) (or (not (= (mod k 100) 0)) (= (mod k 400) 0))))
(define-fun len_from_march ((mp Int)) Int
  (ite (= mp 11) 29 (ite (or (= mp 1) (= mp 3) (= mp 6) (= mp 8)) 30 31)))
(declare-const days Int)
(declare-const era Int)
(declare-const yoe Int)
(declare-const mp Int)
(declare-const doe Int)
(declare-const doy Int)
(declare-const d Int)
; calendar.rs's lines binding doe, doy and d.
(assert (= doe (- (+ days 719468) (* era 146097))))
(assert (= doy (- doe (- (+ (* 365 yoe) (tdiv yoe 4)) (tdiv yoe 100)))))
(assert (= d (+ (- doy (tdiv (+ (* 153 mp) 2) 5)) 1)))
; Steps 1-4.
(assert (and (<= 0 doe) (<= doe 146096)))
(assert (and (<= 0 yoe) (<= yoe 399) (<= 0 doy) (<= doy 365) (=> (= doy 365) (leap_in_era (+ yoe 1)))))
(assert (and (<= 0 mp) (<= mp 11) (<= 1 d) (<= d (len_from_march mp))
             (=> (and (= mp 11) (= d 29)) (= doy 365))))
(assert (let ((m (fw_m mp)))
        (let ((y2 (- (fw_year era yoe mp) (ite (<= m 2) 1 0))))
          (and (= y2 (+ yoe (* era 400)))
               (= (tdiv (ite (>= y2 0) y2 (- y2 399)) 400) era)
               (= (ite (> m 2) (- m 3) (+ m 9)) mp)))))
(assert (not (and (= (fw_back era yoe mp d) days)
                  (<= 1 (fw_m mp)) (<= (fw_m mp) 12)
                  (<= d (fw_dim (fw_year era yoe mp) (fw_m mp))))))
(check-sat)
