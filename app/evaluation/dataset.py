"""Evaluation questions for "The Love Hypothesis" (the PDF used while building this).

Reference answers are short paraphrases written from the book, not quotes.
Pages are PDF page numbers (the ones the app shows), checked against the PDF.
To evaluate another book, replace DATASET with your own questions.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    reference: str = ""
    pages: tuple[int, ...] = ()
    answerable: bool = True
    evidence: tuple[str, ...] = ()    # short phrases; any one in a chunk proves it was found


DATASET = [
    EvalItem("research", "What is Olive's research about?",
             "Pancreatic cancer: finding noninvasive, affordable detection tools, "
             "using blood biomarkers, that allow early treatment.", (26,), evidence=("early treatment",)),
    EvalItem("email", "Who does Olive email to ask about joining his lab, and at which university?",
             "Tom Benton, an associate professor at Harvard University.", (25, 26), evidence=("tom benton, ph.d.",)),
    EvalItem("why_anh", "Why did Olive tell Anh she was on a date?",
             "Anh liked Olive's ex Jeremy but would not date him out of loyalty, so Olive "
             "lied that she was seeing someone else to make Anh feel free to date him.",
             (21,), evidence=("girl code",)),
    EvalItem("why_adam", "Why does Adam agree to fake date Olive?",
             "The department thinks he is a flight risk who will leave Stanford and has "
             "frozen part of his research funds; being in a relationship would make him "
             "look settled.", (45, 46), evidence=("considered a flight risk", "put down roots")),
    EvalItem("flight_risk", "Why is Adam considered a flight risk?",
             "He was awarded a big grant with a scientist at another institution that had "
             "tried to recruit him, and he has no roots in the area: no family, no spouse "
             "or children, and he rents his home.", (45, 46), evidence=("put down roots", "freeze my research funds")),
    EvalItem("deadline", "What deadline do Olive and Adam set for the fake relationship, and why?",
             "September 29, the day after the department's final budget review; if the "
             "funds are not released by then they will not be released at all.", (55,), evidence=("final budget review",)),
    EvalItem("birthplace", "Where was Adam born?", "The Hague.", (66,), evidence=("the hague",)),
    EvalItem("drink", "Which drink does Adam dislike?",
             "Olive's pumpkin spice latte; he hates the smell.", (73, 74), evidence=("stench",)),
    EvalItem("order", "What does Olive order for herself and for Adam at the coffee shop "
             "on the second fake-dating Wednesday?",
             "Olive orders a pumpkin spice latte and a cream cheese danish for herself "
             "and a chamomile tea for Adam.", (71,), evidence=("cream cheese danish",)),
    EvalItem("unanswerable", "Who won the 2011 Cricket World Cup?", answerable=False),
]
