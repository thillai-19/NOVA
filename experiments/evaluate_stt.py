from pathlib import Path
from jiwer import wer, cer, process_words

reference = Path("experiments/reference.txt").read_text()
hypothesis = Path("experiments/hypothesis.txt").read_text()

results = process_words(reference, hypothesis)

print("STT Evaluation")
print("==============================")
print(f"Reference: {reference.strip()}")
print(f"Hypothesis: {hypothesis.strip()}")
print()
print(f"Word Error Rate: {results.wer:.2%}")
print(f"Character Error Rate: {cer(reference, hypothesis):.2%}")
print(f"Substitutions: {results.substitutions}")
print(f"Deletions: {results.deletions}")
print(f"Insertions: {results.insertions}")
