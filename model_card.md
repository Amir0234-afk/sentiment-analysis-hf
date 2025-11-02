# Model Card — Sentiment Analysis (IMDB/SST-2)

## Intended Use
Binary sentiment classification of short reviews or sentences.

## Datasets
- IMDB (review-level, train/test)
- GLUE/SST-2 (single-sentence, train/validation/test*)

## Metrics
Accuracy and macro-F1 on held-out splits.

## Risks and Limitations
- Domain shift from movie reviews to other domains can degrade performance.
- Sarcasm, negation scope, and cultural references remain error-prone.
