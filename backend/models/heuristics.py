import numpy as np
import re

def burstiness_score(text: str):
    sentences = re.split(r'[.!?]', text)
    lengths = [len(s.split()) for s in sentences if len(s.split()) > 3]

    if len(lengths) < 3:
        return 0.5  # unknown

    std = np.std(lengths)

    if std < 5:
        return 0.8   # AI-like
    elif std < 10:
        return 0.6
    else:
        return 0.3   # Human-like
