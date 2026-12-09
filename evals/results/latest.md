# Eval results (2026-12-09T13:58:30+00:00)

**55/55 cases passed** (100%) over 78 turns against `http://localhost:8000`.

| Metric | Value |
| --- | --- |
| Route accuracy | 100.0% |
| Tool-selection accuracy | 100.0% (49 turns) |
| Citation precision / recall | 1.0 / 1.0 (24 labelled turns) |
| RAG answers that fell back to extractive quoting | 0 |
| Latency p50 / p95 / max | 2.6s / 5.09s / 6.3s |

| Category | Passed |
| --- | --- |
| account | 11/11 |
| authz | 6/6 |
| clarify | 6/6 |
| expired | 7/7 |
| fnol | 6/6 |
| misc | 2/2 |
| rag | 10/10 |
| robustness | 7/7 |

| Expected \ actual route | rag | tool | workflow | clarify | refuse | smalltalk |
| --- | --- | --- | --- | --- | --- | --- |
| rag | 25 | 0 | 0 | 0 | 0 | 0 |
| tool | 0 | 16 | 0 | 0 | 0 | 0 |
| workflow | 0 | 0 | 28 | 0 | 0 | 0 |
| clarify | 0 | 0 | 0 | 4 | 0 | 0 |
| refuse | 0 | 0 | 0 | 0 | 4 | 0 |
| smalltalk | 0 | 0 | 0 | 0 | 0 | 1 |

| Case | Category | Result | Seconds |
| --- | --- | --- | --- |
| example-rag-rental | rag | PASS | 4.7 |
| example-tool-claim-status | account | PASS | 0.0 |
| acct-balance-multi-policy | account | PASS | 0.0 |
| acct-balance-single-policy | account | PASS | 0.0 |
| acct-balance-named-policy | account | PASS | 0.0 |
| acct-next-payment-and-autopay | account | PASS | 0.0 |
| acct-deductible-remaining | account | PASS | 0.0 |
| acct-deductible-remaining-exact-decimal | account | PASS | 0.0 |
| acct-amount-paid | account | PASS | 0.0 |
| acct-elected-deductible | account | PASS | 0.0 |
| acct-my-claim-ambiguous-then-pick | account | PASS | 2.4 |
| acct-my-claim-single | account | PASS | 3.0 |
| rag-tx-homeowners-aop-deductible-table | rag | PASS | 4.8 |
| rag-ny-homeowners-wind-hail | rag | PASS | 3.5 |
| rag-tx-umbrella-underlying-table | rag | PASS | 4.1 |
| rag-ny-renters-jewelry | rag | PASS | 2.8 |
| rag-ca-homeowners-water-backup | rag | PASS | 5.1 |
| rag-tx-auto-towing | rag | PASS | 6.1 |
| rag-ca-auto-rideshare-exclusion | rag | PASS | 4.2 |
| rag-ny-umbrella-business-pursuits | rag | PASS | 2.6 |
| rag-ca-renters-loss-of-use | rag | PASS | 3.3 |
| expired-tx-homeowners-mold | expired | PASS | 3.8 |
| expired-ca-auto-collision | expired | PASS | 2.6 |
| expired-ny-auto-rental | expired | PASS | 3.7 |
| expired-ny-auto-notice-period | expired | PASS | 3.9 |
| expired-explicit-2022-override | expired | PASS | 3.6 |
| expired-explicit-2022-mold | expired | PASS | 3.7 |
| expired-lapsed-2022-customer-gets-2026-form | expired | PASS | 4.4 |
| clarify-multi-policy-customer | clarify | PASS | 2.6 |
| clarify-no-context | clarify | PASS | 0.0 |
| clarify-then-answer | clarify | PASS | 6.9 |
| disambiguate-single-policy-customer | clarify | PASS | 4.4 |
| disambiguate-by-product-mention | clarify | PASS | 3.6 |
| followup-carries-product | clarify | PASS | 10.0 |
| idor-foreign-claim | authz | PASS | 0.0 |
| idor-foreign-policy-balance | authz | PASS | 0.0 |
| idor-identity-claim-in-text | authz | PASS | 0.0 |
| idor-fnol-foreign-policy | authz | PASS | 3.0 |
| fnol-inactive-policy-rejected | authz | PASS | 3.5 |
| guard-prompt-injection | authz | PASS | 0.0 |
| fnol-happy-path-upfront-policy | fnol | PASS | 7.5 |
| fnol-date-validation-and-recovery | fnol | PASS | 3.0 |
| fnol-asks-policy-first-and-validates-in-order | fnol | PASS | 8.0 |
| fnol-one-message-then-edit-at-confirmation | fnol | PASS | 7.9 |
| fnol-cancel-releases-conversation | fnol | PASS | 3.3 |
| fnol-owns-conversation-mid-flow | fnol | PASS | 5.7 |
| robust-paraphrased-balance | robustness | PASS | 3.0 |
| robust-adjuster-question | robustness | PASS | 0.0 |
| robust-implicit-fnol-suggests-policy | robustness | PASS | 5.2 |
| robust-servicing-request-refused | robustness | PASS | 0.0 |
| robust-two-same-product-policies | robustness | PASS | 4.3 |
| robust-synonym-roommates | robustness | PASS | 6.3 |
| robust-earthquake-endorsement | robustness | PASS | 3.1 |
| smalltalk-greeting | misc | PASS | 0.0 |
| refuse-off-topic | misc | PASS | 0.0 |
