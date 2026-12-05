; Era-shift lemma of the forward map (plans/18 F132, Ф32.O): days_from_civil(y + 400, m, d) =
; days_from_civil(y, m, d) + 146097 for every integer y, m, d, no validity hypothesis needed. The
; model is crates/spacelab-core/src/calendar.rs::days_from_civil; tdiv is Rust's `/`. `unsat` of the
; negation proves it.
;
;   timeout 60 z3 -T:50 calendar_era_shift_dfc.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_era_shift_dfc.smt2 -> unsat
; Planted twin (verify.sh): 146096 in the claim -> sat.
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
(define-fun dfc ((year Int) (m Int) (d Int)) Int
  (let ((y2 (- year (ite (<= m 2) 1 0))))
  (let ((era2 (tdiv (ite (>= y2 0) y2 (- y2 399)) 400)))
  (let ((yoe2 (- y2 (* era2 400))))
  (let ((doy2 (+ (tdiv (+ (* 153 (ite (> m 2) (- m 3) (+ m 9))) 2) 5) (- d 1))))
  (let ((doe2 (+ (- (+ (* yoe2 365) (tdiv yoe2 4)) (tdiv yoe2 100)) doy2)))
  (- (+ (* era2 146097) doe2) 719468)))))))
(declare-const year Int)
(declare-const m Int)
(declare-const d Int)
(assert (not (= (dfc (+ year 400) m d) (+ (dfc year m d) 146097))))
(check-sat)
