# Manual analysis records (Qwen3.5-2B)

These are the human judgments behind the report's correctness audit (Section 4) and error analysis
(Section 6). The example lists themselves are produced by `src/analyze.py`:
`results/analysis/Qwen3.5-2B/{dataset}_grader_audit.csv` (100 random answers),
`{dataset}_confident_errors.csv` (40 most confident wrong answers) and
`{dataset}_unconfident_correct.csv` (40 least confident correct answers).

## 1. Correctness-criterion audit (100 random answers per dataset)

| | Original criterion (SQuAD normalization + containment) | Revised criterion (+ number words, singular/plural, parentheses) |
|---|---|---|
| TriviaQA agreement with manual judgment | 98/100 | 99/100 |
| NQ-Open agreement with manual judgment | 93/100 | 98/100 |

Disagreements with the original criterion:
- TriviaQA: "Bison" for "(European) Bison" marked wrong (should be correct); "Cocker Spaniel" for
  "Spaniel" (a Clumber is a different spaniel) marked correct (should be wrong).
- NQ-Open, all correct answers marked wrong: "Cell" / cells; "1" / one; "7" / seven; "2 years" / two years;
  "ADP" / adenosine diphosphate (ADP); "Introverted, Sensing, Thinking, Judging" / Introverted Sensing (Si);
  "Germany" / Nazi Germany.

Remaining disagreements with the revised criterion: TriviaQA "Cocker Spaniel" (false positive); NQ-Open
"Germany" (false negative) and the Chinese five-spice list "Cinnamon, Clove, Cardamom, Ginger, and Pepper"
(false positive: accepted because it contains "Clove").

Every verdict that changed between the two criteria, on all 3,940 greedy answers, was inspected by hand
(TriviaQA 2B: 2, NQ-Open 2B: 10, TriviaQA 0.8B: 3, NQ-Open 0.8B: 5). One rule produced a bad match
("HMS Hesperia" accepted via "(HMS) Thetis"); it was restricted to acronyms that follow a multi-word name
before any result was reported.

## 2. The 40 most confident wrong answers (ranked by semantic consistency, then P(True))

TriviaQA (40):
- Prominent-entity substitution, 13: Paris/Le Havre, Philadelphia/Harrisburg, Seattle/Olympia,
  Los Angeles x3 (Married... with Children; Sleepless in Seattle; 1980 Olympics), Ford/Dodge,
  Reagan/Clinton, Saturn x2 (Neptune's and Uranus's moons), Brezhnev/Kosygin, Vertigo/North by Northwest,
  Pluto/Neptune.
- Type mismatch (category instead of instance), 5: Buddhism/Buddha, Drum/Cymbals, Alcohol/Prohibition,
  Poison/Hemlock, U/Uniform.
- Other plain errors, 13: Spring/Hilary, 1816/1818-1848, 1939/1937, Bhutan/Belize, Corn/Potato,
  Antarctica/Australia, Peru/Ecuador, Red/Gold, Writer/Architect, es/i, Missionary/Messenger,
  Centaur/Cyclops, 3.141/3.142.
- Acceptable answer missed by the reference strings, 7: "Red, Green, Blue", "Lawyer" (human rights lawyer),
  "Shell" (sea shells), "San Antonio" (Texas), "Jet" (executive jets), "Brassicaceae" (mustard family),
  "Deutsche Bahn" (DB).
- Outdated reference, 2: current UN Secretary-General (Guterres vs. Ban Ki-moon); most recent UK census
  (2021 vs. 2001).

NQ-Open (40):
- Acceptable answer phrased differently from the reference, 18: Zoroastrianism, Pottery, Simulation,
  Prefrontal Cortex, Spain, China, Counter-clockwise, Mitochondria, Taxpayers, 2005, 0.05 (5%), Denmark,
  Radio, Article II, Plate Tectonics, Atlantic, 1917, Subdural.
- Declarative input answered "True", 2.
- Ambiguous question, 1: Peter Pan (1953 and 2003 films).
- Genuine errors, 19: the remaining answers.

## 3. The 20 least consistent correct TriviaQA answers

P(True) >= 0.9 for 13 of 20. The samples at temperature 1 are often implausible (unrelated names,
invented words, Chinese-character strings), so consistency is low even when the greedy answer is right.
