# FinPersuasion annotation guidelines (draft)

Annotate each segment in conversational context, independent of speaker role. Assign 1 only when the feature is supported by the text; 0 when assessably absent; null when corruption or ambiguity prevents reliable assessment. Positive labels require at least one exact supporting span; overlapping spans are allowed. Evidence indices are Python Unicode character indices (start inclusive, end exclusive). Multiple occurrences need not all be marked. The following is a reconstructed operational guide for the existing silver labels, not an independently validated codebook.

| Family | Label | Positive criterion | Illustrative boundary |
|---|---|---|---|
| Lexical | direct_address | Explicit second-person reference or recipient vocative | आप, you; not first-person self-reference |
| Lexical | technical_terminology | Specialized domain vocabulary | mutual fund, term insurance; not every money amount |
| Lexical | necessity_modality | Explicit obligation, requirement or necessity | करना चाहिए, must; not any imperative or future prediction |
| Rhetorical | numerical_reasoning | Quantities used to calculate, compare or substantiate a relationship | Monthly savings multiplied to annual total; not mere salary disclosure |
| Rhetorical | risk_framing | Highlights potential adverse consequences of an option or action | Risk of debt burden; not merely reporting an existing debt |
| Rhetorical | benefit_framing | Highlights desirable consequences of an option or action | Avoiding future borrowing; not merely naming an asset |
| Rhetorical | contrast | Meaningful juxtaposition of alternatives or opposing conditions | Paying debt versus accumulating savings; not ordinary conjunction |
| Rhetorical | empathy | Explicit recognition or validation of another person's feelings or circumstances | Acknowledging hardship; not routine yes/okay |
| Epistemic | hedging | Reduces commitment to the truth of a claim | शायद, might; not simple quantity approximation alone |
| Epistemic | high_certainty | Explicit strong commitment to a claim | निश्चित रूप से, definitely; not every declarative sentence |
| Epistemic | knowledge_limitation | Explicit acknowledgement of limited knowledge or expertise | I am not an expert; not merely asking a question |
| Epistemic | scenario_assumption | Posits a hypothetical premise or scenario for reasoning | Suppose you save X per month; not every conditional construction |

In v2 storage, `labels` lists the positive feature names and `uncertain_labels` lists the null feature names. All vocabulary entries absent from both lists are 0. The vocabulary is defined in `label_vocab.json`. This changes representation only, not annotation decisions.

`advice` captures recommendations of actionable conduct, not factual descriptions or questions alone. It is not one of the 12 feature targets. Mark ambiguous speaker roles unknown; do not infer missing speech or change financial figures based on plausibility. Do not treat positive rhetorical labels as evidence that persuasion succeeded.
