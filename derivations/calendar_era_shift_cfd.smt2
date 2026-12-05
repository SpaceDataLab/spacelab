; Era-shift lemma of the inverse map (plans/18 F132, Ф32.O): civil_from_days(n + 146097) =
; civil_from_days(n) + (400, 0, 0) for every integer n. The model is
; crates/spacelab-core/src/calendar.rs::civil_from_days without its range check. Only the era's
; division is arithmetic (tdiv is Rust's `/`); every later division acts on a term that depends on the
; day only through doe, so it is an uninterpreted function q: `unsat` proves the lemma for every q,
; Rust's `/` among them. (With every division interpreted, both solvers reach 380 s undecided.)
;
;   timeout 60 z3 -T:50 calendar_era_shift_cfd.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_era_shift_cfd.smt2 -> unsat
; Planted twin (verify.sh): n + 146096 for n + 146097 -> sat.
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
(declare-fun q (Int Int) Int)
(define-fun era ((n Int)) Int (let ((z (+ n 719468))) (tdiv (ite (>= z 0) z (- z 146096)) 146097)))
(define-fun doe ((n Int)) Int (- (+ n 719468) (* (era n) 146097)))
(define-fun yoe ((n Int)) Int
  (let ((e (doe n))) (q (- (+ (- e (q e 1460)) (q e 36524)) (q e 146096)) 365)))
(define-fun y0 ((n Int)) Int (+ (yoe n) (* (era n) 400)))
(define-fun doy ((n Int)) Int (- (doe n) (- (+ (* 365 (yoe n)) (q (yoe n) 4)) (q (yoe n) 100))))
(define-fun mp ((n Int)) Int (q (+ (* 5 (doy n)) 2) 153))
(define-fun dd ((n Int)) Int (+ (- (doy n) (q (+ (* 153 (mp n)) 2) 5)) 1))
(define-fun mm ((n Int)) Int (ite (< (mp n) 10) (+ (mp n) 3) (- (mp n) 9)))
(define-fun yy ((n Int)) Int (ite (<= (mm n) 2) (+ (y0 n) 1) (y0 n)))
(declare-const n Int)
(assert (not (and (= (yy (+ n 146097)) (+ (yy n) 400))
                  (= (mm (+ n 146097)) (mm n))
                  (= (dd (+ n 146097)) (dd n)))))
(check-sat)
