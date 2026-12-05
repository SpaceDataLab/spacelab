; Forward round trip, step 1 of 5 (plans/18 F132, Ф32.O): the era split of civil_from_days. For
; every integer `days`, z = days + 719468 and era = z / 146097 rounded towards minus infinity, the
; day of the era doe = z - 146097 era lies in [0, 146096]. tdiv is Rust's truncating `/`; the model
; lines are crates/spacelab-core/src/calendar.rs's, over unbounded integers. `unsat` of the negation
; proves it. How the five steps compose: calendar_forward_compose.smt2.
;
;   timeout 60 z3 -T:50 calendar_forward_era.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_forward_era.smt2 -> unsat
; Planted twin (verify.sh): z - 146095 for z - 146096 on the negative branch -> sat (days = -719469).
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
; model begin
(define-fun fw_era ((days Int)) Int
  (let ((z (+ days 719468))) (tdiv (ite (>= z 0) z (- z 146096)) 146097)))
(define-fun fw_doe ((days Int)) Int (- (+ days 719468) (* (fw_era days) 146097)))
; model end
(declare-const days Int)
(assert (not (and (<= 0 (fw_doe days)) (<= (fw_doe days) 146096))))
(check-sat)
