; Forward round trip, step 2 of 5 (plans/18 F132, Ф32.O): the year of the era. For every day of the
; era doe in [0, 146096], civil_from_days's year of the era yoe lies in [0, 399] and its day of the
; March-based year doy in [0, 365]; doy reaches 365, a 29 February, only when the year that
; February falls in, yoe + 1 of the era, is a leap year. The model lines are calendar.rs's; tdiv is
; Rust's `/`. `unsat` of the negation proves it.
;
;   timeout 60 z3 -T:50 calendar_forward_year_of_era.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_forward_year_of_era.smt2 -> unsat
; Planted twin (verify.sh): doe / 1461 for doe / 1460 -> sat.
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
; model begin
(define-fun fw_yoe ((doe Int)) Int
  (tdiv (- (+ (- doe (tdiv doe 1460)) (tdiv doe 36524)) (tdiv doe 146096)) 365))
(define-fun fw_doy ((doe Int)) Int
  (let ((yoe (fw_yoe doe))) (- doe (- (+ (* 365 yoe) (tdiv yoe 4)) (tdiv yoe 100)))))
; model end
(define-fun leap_in_era ((k Int)) Bool
  (and (= (mod k 4) 0) (or (not (= (mod k 100) 0)) (= (mod k 400) 0))))
(declare-const doe Int)
(assert (and (<= 0 doe) (<= doe 146096)))
(assert (not (and (<= 0 (fw_yoe doe)) (<= (fw_yoe doe) 399)
                  (<= 0 (fw_doy doe)) (<= (fw_doy doe) 365)
                  (=> (= (fw_doy doe) 365) (leap_in_era (+ (fw_yoe doe) 1))))))
(check-sat)
