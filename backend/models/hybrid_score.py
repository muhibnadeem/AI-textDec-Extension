def hybrid_ai_score(
    roberta_prob,
    perplexity_prob,
    burstiness_prob,
    repetition_prob
):
    return (
        0.45 * roberta_prob +
        0.25 * perplexity_prob +
        0.15 * burstiness_prob +
        0.15 * repetition_prob
    )
