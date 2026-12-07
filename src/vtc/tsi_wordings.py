"""Stage 27 (TSI-W): question wordings for TSI's two-option order question.

Only the first line of the question changes; the options ("x, then y" / "y, then x"), the letter instruction and
the label stay the same. Fixed on 2026-12-07 before any stage-27 training. No wording may equal or nearly repeat (word Jaccard >= 0.6) a question line of
an evaluation benchmark (scripts/check_wordings.py); tsdq.py's "How does this video change?" is left out on purpose
and serves as a held-out wording."""
DEFAULT = "Which option describes the order of events in this video?"     # the only wording of stages <= 26
STEMS = [
    DEFAULT,
    "Which option matches what happens in this video?",
    "Which option gets the timing of this video right?",
    "Which of these two sentences is true of this video?",
    "Which statement about this video is correct?",
    "Which sequence of events does this video show?",
    "How do the events in this video unfold?",
    "Which option is the right summary of this video?",
    "Watch the video and pick the correct option.",
    "Choose the option that agrees with the video.",
    "One option has the events in the wrong order. Which option is correct?",
    "What is shown first, and what is shown next?",
    "Which timeline fits this video?",
    "Select the sentence that fits this video.",
    "Which of the following is an accurate account of this video?",
    "Which option keeps the events as they happen?",
    "Which option tells the story of this video correctly?",
    "From beginning to end, what does this video show?",
    "Based on the video, which option is right?",
    "Pick the option that a person who watched this video would agree with.",
]
