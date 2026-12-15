# Dynasty 433-user submission method freeze

Chosen before running the 433-user evaluator: `dynasty_qwen_require_two`, the
published HW3 two-required-tag Qwen profile selector. We use the same observed
Buy-tag tables, template anchors, prompt, Qwen checkpoint and greedy decoding,
exact-match validator, fallback, and tag TF-IDF ranker as in HW3. We also
generate its fixed deterministic template control, which uses the same source
features, ranker and candidate universe. Only the Qwen method is a submission.

The teaching-cohort nDCG@10 scores for 100 users were 0.0142325403 for the
two-required-tag Qwen selector, 0.0057053105 for the one-required-tag ablation,
and 0.0270807329 for the matched template. We selected the stronger of the two
validated LLM tag selectors. The earlier seven-field prose experiment used
manual grounding review, so it remains supporting development evidence. The
centroid from the former 500-user submission is a deterministic comparator.
The instructor's update requires an LLM-based final method.

Qwen/Qwen3-1.7B, revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, no
fine-tuning, thinking disabled, greedy generation, at most 256 new tokens.
Use Apple MPS FP16 where available. On a host where MPS is unavailable use
CPU float32, eager attention, preserving the model, prompt and decoding. The
backend is chosen before inference and recorded with the result.

Use the 433-user archive list without modifying it. Eight IDs also appeared on
the earlier June development cohort. The development outcome window ends
before the 433-user official window begins. We did not use any September or
October evaluation labels to generate rankings or choose the method.
