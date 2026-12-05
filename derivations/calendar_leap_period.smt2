; The leap rule has period 400 (plans/18 F132, Ф32.O): for every integer y, m, d, the date (y, m, d)
; is valid exactly when (y + 400, m, d) is. This is the step that carries the PARI exhaustion of
; calendar_inverse_exhaustion.gp, over the era starting 0000-03-01, to every era: a valid date is
; (y' + 400k, m, d) with (y', m, d) valid and inside the exhausted era. The model is
; crates/spacelab-core/src/calendar.rs::is_leap_year and days_in_month; trem is Rust's `%`, whose
; sign follows the dividend. `unsat` of the negation proves it.
;
;   timeout 60 z3 -T:50 calendar_leap_period.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_leap_period.smt2 -> unsat
; Planted twin (verify.sh): a period of 100 for 400 -> sat (1900 is not a leap year, 2000 is).
(set-logic ALL)
(define-fun trem ((a Int) (b Int)) Int (ite (>= a 0) (mod a b) (- (mod (- a) b))))
(define-fun leap ((y Int)) Bool
  (and (= (trem y 4) 0) (or (not (= (trem y 100) 0)) (= (trem y 400) 0))))
(define-fun dim ((y Int) (m Int)) Int
  (ite (= m 2) (ite (leap y) 29 28) (ite (or (= m 4) (= m 6) (= m 9) (= m 11)) 30 31)))
(define-fun valid ((y Int) (m Int) (d Int)) Bool
  (and (<= 1 m) (<= m 12) (<= 1 d) (<= d (dim y m))))
(declare-const y Int)
(declare-const m Int)
(declare-const d Int)
(assert (not (= (valid y m d) (valid (+ y 400) m d))))
(check-sat)
