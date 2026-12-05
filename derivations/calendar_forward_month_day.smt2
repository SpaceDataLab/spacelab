; Forward round trip, step 3 of 5 (plans/18 F132, Ф32.O): the month and the day. For every day of
; the March-based year doy in [0, 365], civil_from_days's month index mp (0 = March) lies in
; [0, 11] and its day d in [1, the month's length], February counted at 29; d = 29 in February only
; at doy = 365. The model lines are calendar.rs's; tdiv is Rust's `/`. `unsat` of the negation
; proves it.
;
;   timeout 60 z3 -T:50 calendar_forward_month_day.smt2 -> unsat
;   ulimit -c 0; timeout 60 cvc5 --no-arith-brab --tlimit-per=50000 calendar_forward_month_day.smt2 -> unsat
; Planted twin (verify.sh): 5 doy + 3 for 5 doy + 2 in the month index -> sat.
(set-logic ALL)
(define-fun tdiv ((a Int) (b Int)) Int (ite (>= a 0) (div a b) (- (div (- a) b))))
; model begin
(define-fun fw_mp ((doy Int)) Int (tdiv (+ (* 5 doy) 2) 153))
(define-fun fw_d ((doy Int)) Int (+ (- doy (tdiv (+ (* 153 (fw_mp doy)) 2) 5)) 1))
; model end
(define-fun len_from_march ((mp Int)) Int
  (ite (= mp 11) 29 (ite (or (= mp 1) (= mp 3) (= mp 6) (= mp 8)) 30 31)))
(declare-const doy Int)
(assert (and (<= 0 doy) (<= doy 365)))
(assert (not (and (<= 0 (fw_mp doy)) (<= (fw_mp doy) 11)
                  (<= 1 (fw_d doy)) (<= (fw_d doy) (len_from_march (fw_mp doy)))
                  (=> (and (= (fw_mp doy) 11) (= (fw_d doy) 29)) (= doy 365)))))
(check-sat)
