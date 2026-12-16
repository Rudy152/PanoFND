"""PanoAgent v3: masked-question cross-source verification.

Pipeline (3-5 model calls per item, v2 media/client/cache/scorer reused unchanged):
  1. single call          - identical to v2 (same prompt, same cache fingerprint)
  2. questions            - text only: checkable facts from title/article become questions
                            whose answer is withheld from the other sources
  3. answer (per source)  - each media source answers alone, and reports its own integrity
  4. compare              - text only: withheld answers vs. the answers each source gave
  5. scorer               - v2 logistic regression over a handful of features

Nothing in v2 is modified, so v2 and v3 can be scored on the same items.
"""
