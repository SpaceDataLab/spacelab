; Calendar round trip, forward direction (plans/18 F132, Ф32.O): for every integer day `days`,
; civil_from_days gives fields in range, a day no later than the month's last, and days_from_civil
; of them gives `days` back. The model is crates/spacelab-core/src/calendar.rs's two functions over
; unbounded integers, without the range check of civil_from_days; tdiv is Rust's truncating `/` for
; a positive divisor. The negation is asserted, so `unsat` proves the claim. Kani holds the i64
; range; the S2 sample of verify.sh evaluates these same definitions at calendar_model_sample.txt.
;
;   timeout 900 z3 -T:880 calendar_roundtrip_forward.smt2      -> unsat (Z3 4.16.0: most of 880 s)
;   timeout 1000 cvc5 --no-arith-brab --tlimit-per=900000 calendar_roundtrip_forward.smt2 -> unsat
; Planted twin (verify.sh): 719469 for 719468 in the inverse map's epoch shift -> sat.
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
(declare-const days Int)
(define-fun z () Int (+ days 719468))
(define-fun era () Int (tdiv (ite (>= z 0) z (- z 146096)) 146097))
(define-fun doe () Int (- z (* era 146097)))
(define-fun yoe () Int (tdiv (- (+ (- doe (tdiv doe 1460)) (tdiv doe 36524)) (tdiv doe 146096)) 365))
(define-fun y0 () Int (+ yoe (* era 400)))
(define-fun doy () Int (- doe (- (+ (* 365 yoe) (tdiv yoe 4)) (tdiv yoe 100))))
(define-fun mp () Int (tdiv (+ (* 5 doy) 2) 153))
(define-fun d () Int (+ (- doy (tdiv (+ (* 153 mp) 2) 5)) 1))
(define-fun m () Int (ite (< mp 10) (+ mp 3) (- mp 9)))
(define-fun year () Int (ite (<= m 2) (+ y0 1) y0))
(define-fun y2 () Int (- year (ite (<= m 2) 1 0)))
(define-fun era2 () Int (tdiv (ite (>= y2 0) y2 (- y2 399)) 400))
(define-fun yoe2 () Int (- y2 (* era2 400)))
(define-fun doy2 () Int (+ (tdiv (+ (* 153 (ite (> m 2) (- m 3) (+ m 9))) 2) 5) (- d 1)))
(define-fun doe2 () Int (+ (- (+ (* yoe2 365) (tdiv yoe2 4)) (tdiv yoe2 100)) doy2))
(define-fun back () Int (- (+ (* era2 146097) doe2) 719468))
(define-fun leap () Bool (and (= (mod year 4) 0) (or (not (= (mod year 100) 0)) (= (mod year 400) 0))))
(define-fun dim () Int (ite (= m 2) (ite leap 29 28) (ite (or (= m 4) (= m 6) (= m 9) (= m 11)) 30 31)))
(assert (not (and (= back days)
                  (<= 0 doe) (<= doe 146096) (<= 0 yoe) (<= yoe 399) (<= 0 doy) (<= doy 365)
                  (<= 0 mp) (<= mp 11) (<= 1 m) (<= m 12) (<= 1 d) (<= d dim))))
(check-sat)
