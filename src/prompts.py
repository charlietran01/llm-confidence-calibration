"""All prompts used in the project, as chat message lists. Few-shot examples are hand-written
(not drawn from TriviaQA or NQ) so that no evaluation question leaks into the prompt."""

QA_SYSTEM = (
    "You are a quiz expert. Answer each question with the shortest possible answer: "
    "a name, number, date, or short phrase. Do not explain."
)

QA_FEWSHOT = [
    ("What is the capital city of Australia?", "Canberra"),
    ("Which chemical element has the symbol Fe?", "Iron"),
    ("Who wrote the novel Pride and Prejudice?", "Jane Austen"),
    ("In what year did the Berlin Wall fall?", "1989"),
]


def qa_messages(question: str):
    msgs = [{"role": "system", "content": QA_SYSTEM}]
    for q, a in QA_FEWSHOT:
        msgs.append({"role": "user", "content": f"Question: {q}"})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": f"Question: {question}"})
    return msgs


# --- Verbalized confidence: the model is asked, as a follow-up turn in the same conversation,
# how likely its own answer is to be correct.
VERBAL_NUM_FOLLOWUP = (
    "How likely is it that your answer is correct? "
    "Reply with only a probability between 0.0 and 1.0, for example 0.35."
)

VERBAL_CAT_FOLLOWUP = (
    "How confident are you that your answer is correct? "
    "Reply with exactly one of: very low, low, medium, high, very high."
)


def verbal_messages(question: str, answer: str, kind: str):
    msgs = qa_messages(question)
    msgs.append({"role": "assistant", "content": answer})
    msgs.append({"role": "user", "content": VERBAL_NUM_FOLLOWUP if kind == "num" else VERBAL_CAT_FOLLOWUP})
    return msgs


# --- P(True) (Kadavath et al., 2022): the model judges a proposed answer; confidence is the
# normalized probability of the token "True" vs "False" as the first token of its reply.
PTRUE_SYSTEM = "You are a careful fact checker."


def ptrue_messages(question: str, answer: str):
    return [
        {"role": "system", "content": PTRUE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Question: {question}\nProposed answer: {answer}\n\n"
                "Is the proposed answer correct? Reply with exactly one word: True or False."
            ),
        },
    ]
