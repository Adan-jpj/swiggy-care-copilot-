# RAG report

## Chunking
Section chunker: 12 chunks. Fixed 200-character chunker: 15 chunks. Both embedding matrices have 384 columns (asserted in code).

Fixed-size chunk examples at real character boundaries (the cut splits a word or a sentence):

- Boundary 200: left ends `edit. When it arrives 60 minutes or`; right begins ` more after the promised ETA, the credit is 100 INR. Credits are `.
- Boundary 400: left ends `efunds go back to the original paym`; right begins `ent method. Wallet refunds are instant, UPI refunds take 2 to 3 b`.
- Boundary 600: left ends `approved, not when the order was pl`; right begins `aced.

## P03 - Missing or Wrong Items
A missing or incorrect ite`.

The first boundary splits “or more”; the second splits “payment”; the third splits “placed”. A mid-word cut can detach a condition from the clause it qualifies.

## Retrieval evaluation


| question                                                              | correct   | section_top1   | section_top3          | fixed_top1   | fixed_top3                  | keyword_top1   | keyword_top3          |
|:----------------------------------------------------------------------|:----------|:---------------|:----------------------|:-------------|:----------------------------|:---------------|:----------------------|
| My food reached after an hour, do I get anything for the wait?        | P01       | P04            | ['P04', 'P01', 'P03'] | F800         | ['F800', 'F000', 'F1600']   | P04            | ['P04', 'P01', 'P02'] |
| How long until the money is back in my bank account after cancelling? | P02       | P02            | ['P02', 'P05', 'P07'] | F400         | ['F400', 'F1200', 'F1600']  | P05            | ['P05', 'P09', 'P01'] |
| They forgot to include my raita                                       | P03       | P03            | ['P03', 'P11', 'P08'] | F600         | ['F600', 'F2400', 'F2600']  | P01            | ['P01', 'P02', 'P03'] |
| The biryani was stone cold and soggy when it arrived                  | P04       | P04            | ['P04', 'P03', 'P05'] | F800         | ['F800', 'F400', 'F600']    | P04            | ['P04', 'P01', 'P02'] |
| Amount debited from my UPI but the order did not go through           | P05       | P05            | ['P05', 'P06', 'P07'] | F1000        | ['F1000', 'F1200', 'F1400'] | P02            | ['P02', 'P01', 'P05'] |
| Can I pay by cash for a 3000 rupee order?                             | P06       | P06            | ['P06', 'P08', 'P05'] | F1400        | ['F1400', 'F000', 'F1000']  | P01            | ['P01', 'P02', 'P05'] |
| I changed my mind right after placing the order, any charge?          | P07       | P07            | ['P07', 'P03', 'P08'] | F1600        | ['F1600', 'F1000', 'F2800'] | P07            | ['P07', 'P01', 'P02'] |
| Can I use two coupons together?                                       | P08       | P08            | ['P08', 'P06', 'P07'] | F1800        | ['F1800', 'F1600', 'F1400'] | P01            | ['P01', 'P02', 'P03'] |
| I got a new SIM and need to update my registered number               | P09       | P09            | ['P09', 'P10', 'P08'] | F2000        | ['F2000', 'F2200', 'F2400'] | P09            | ['P09', 'P10', 'P01'] |
| The app freezes whenever I open the cart                              | P10       | P10            | ['P10', 'P04', 'P06'] | F2400        | ['F2400', 'F2200', 'F600']  | P10            | ['P10', 'P01', 'P02'] |
| Do Gold members pay delivery fee on small orders?                     | P11       | P11            | ['P11', 'P06', 'P01'] | F1400        | ['F1400', 'F000', 'F1600']  | P11            | ['P11', 'P06', 'P01'] |
| Nobody solved my issue for three days, who do I talk to?              | P12       | P03            | ['P03', 'P10', 'P05'] | F2800        | ['F2800', 'F2400', 'F600']  | P02            | ['P02', 'P11', 'P01'] |

### Hit rates

| method   |   hit1 |   hit3 |
|:---------|-------:|-------:|
| section  |     10 |     11 |
| fixed    |     10 |     11 |
| keyword  |      5 |      8 |

Cosine implementation maximum absolute difference against scikit-learn: 0.000000238.

## Hallucination threshold

The local environment did not have `sentence-transformers` or a cached MiniLM model, so this run used the deterministic 384-dimensional hashing fallback. The highest out-of-scope top-1 score was 0.1667; `MIN_SCORE=0.17` refuses all three out-of-scope questions. Some in-scope scores are below the threshold and some accepted queries retrieve the wrong policy, so the fallback is not production-ready. Rerun with the actual MiniLM model before submission.

## Why retrieval rather than fine-tuning

Care policies and thresholds can change more often than a language model should be retrained.
Rebuilding a small vector store after a policy edit is faster and more auditable than retraining weights.
Retrieval exposes the exact policy wording used to form an answer.
The 30-minute and 60-minute delay-credit limits are examples of mutable facts.
A policy ID citation lets care staff verify the source section.
Ticket classification in Part C is better handled by a trained model because it learns category boundaries from labelled examples.
A retrieval system would otherwise need a separate policy paragraph for every varied customer phrasing.

## Fifteen-query score and refusal check

| query                                                                 | top1_chunk   |   top1_score | correct_policy   | result                             |
|:----------------------------------------------------------------------|:-------------|-------------:|:-----------------|:-----------------------------------|
| My food reached after an hour, do I get anything for the wait?        | P04          |    0.445999  | P01              | Policy context accepted            |
| How long until the money is back in my bank account after cancelling? | P02          |    0.533959  | P02              | Policy context accepted            |
| They forgot to include my raita                                       | P03          |    0.307988  | P03              | Policy context accepted            |
| The biryani was stone cold and soggy when it arrived                  | P04          |    0.276282  | P04              | Policy context accepted            |
| Amount debited from my UPI but the order did not go through           | P05          |    0.519016  | P05              | Policy context accepted            |
| Can I pay by cash for a 3000 rupee order?                             | P06          |    0.550656  | P06              | Policy context accepted            |
| I changed my mind right after placing the order, any charge?          | P07          |    0.408789  | P07              | Policy context accepted            |
| Can I use two coupons together?                                       | P08          |    0.42465   | P08              | Policy context accepted            |
| I got a new SIM and need to update my registered number               | P09          |    0.490538  | P09              | Policy context accepted            |
| The app freezes whenever I open the cart                              | P10          |    0.530621  | P10              | Policy context accepted            |
| Do Gold members pay delivery fee on small orders?                     | P11          |    0.662287  | P11              | Policy context accepted            |
| Nobody solved my issue for three days, who do I talk to?              | P03          |    0.332236  | P12              | Policy context accepted            |
| What is the capital of Australia?                                     | P11          |    0.0206925 | out-of-scope     | No policy found for this question. |
| Recommend a good laptop under 60000 rupees                            | P10          |    0.138074  | out-of-scope     | No policy found for this question. |
| How do I invest in mutual funds?                                      | P02          |    0.0461913 | out-of-scope     | No policy found for this question. |

With `MIN_SCORE=0.17`, **10/12** in-scope questions return the correct policy ID, and **3/3** out-of-scope questions are correctly refused with the exact required string. The threshold is just above the highest out-of-scope score (0.1667); 0/12 in-scope questions are wrongly refused by the threshold, and other accepted queries may retrieve the wrong section. This is an honest limitation of the offline hash fallback; rerun with the actual MiniLM model before submission.


### Hit-rate percentages

| method   | hit@1         | hit@3         |
|:---------|:--------------|:--------------|
| section  | 10/12 (83.3%) | 11/12 (91.7%) |
| fixed    | 10/12 (83.3%) | 11/12 (91.7%) |
| keyword  | 5/12 (41.7%)  | 8/12 (66.7%)  |

### Keyword failures corrected by section retrieval

- Q: How long until the money is back in my bank account after cancelling? — keyword misses because the customer phrase differs from the handbook vocabulary.
- Q: They forgot to include my raita — keyword misses because the customer phrase differs from the handbook vocabulary.
- Q: Amount debited from my UPI but the order did not go through — keyword misses because the customer phrase differs from the handbook vocabulary.
- Q: Can I pay by cash for a 3000 rupee order? — keyword misses because the customer phrase differs from the handbook vocabulary.
- Q: Can I use two coupons together? — keyword misses because the customer phrase differs from the handbook vocabulary.

### Semantic retrieval failures

- My food reached after an hour, do I get anything for the wait? — likely cause: lexical overlap or hashed-vector collisions do not capture the paraphrase reliably.
- Nobody solved my issue for three days, who do I talk to? — likely cause: lexical overlap or hashed-vector collisions do not capture the paraphrase reliably.

Cosine equivalence was checked on 36 vector pairs; the largest absolute difference was 0.000000238.
