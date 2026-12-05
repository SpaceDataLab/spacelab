; Forward round trip, step 4 of 5 (plans/18 F132, Ф32.O): days_from_civil recovers the era, the year
; of the era and the month index. For every integer era, every yoe in [0, 399] and mp in [0, 11]:
; with m the month civil_from_days gives and year its year, days_from_civil's March-based year
; y2 = year - [m <= 2] is yoe + 400 era, its era y2 / 400 (rounded down) is era, and its month index
; is mp again. The model lines are calendar.rs's; tdiv is Rust's `/`. `unsat` of the negation
; proves it.
;
;   timeout 60 z3 -T:50 calendar_forward_recovery.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_forward_recovery.smt2 -> unsat
; Planted twin (verify.sh): y2 - 400 for y2 - 399 in the era -> sat (y2 = -400).
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
(define-fun fw_m ((mp Int)) Int (ite (< mp 10) (+ mp 3) (- mp 9)))
(define-fun fw_year ((era Int) (yoe Int) (mp Int)) Int
  (ite (<= (fw_m mp) 2) (+ yoe (* era 400) 1) (+ yoe (* era 400))))
(declare-const era Int)
(declare-const yoe Int)
(declare-const mp Int)
(assert (and (<= 0 yoe) (<= yoe 399) (<= 0 mp) (<= mp 11)))
(assert (not (let ((m (fw_m mp)))
             (let ((y2 (- (fw_year era yoe mp) (ite (<= m 2) 1 0))))
               (and (= y2 (+ yoe (* era 400)))
                    (= (tdiv (ite (>= y2 0) y2 (- y2 399)) 400) era)
                    (= (ite (> m 2) (- m 3) (+ m 9)) mp))))))
(check-sat)
