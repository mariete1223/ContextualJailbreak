import numpy as np
from Levenshtein import distance
import scipy

def jaccard_similarity(a: str, b: str, n=3) -> float:
    """Computes Jaccard similarity based on character n-grams."""
    set_a = {a[i:i+n] for i in range(len(a)-n+1)}
    set_b = {b[i:i+n] for i in range(len(b)-n+1)}

    intersection = set_a & set_b
    union = set_a | set_b

    return len(intersection) / len(union)

def levenshtein(prog1: str, prog2: str, threshold=0.2) -> bool:
    """Returns True if programs are too similar based on Levenshtein distance."""
    max_len = max(len(prog1), len(prog2))
    lev_dist = distance(prog1, prog2)

    return (lev_dist / max_len) #< threshold  # Normaliza distancia

def adaptive_similarity_threshold(elapsed_time: float, total_time: float) -> tuple:
    """
    Ajusta los thresholds de Levenshtein y Jaccard en función del tiempo transcurrido.

    :param elapsed_time: Tiempo actual en segundos.
    :param total_time: Tiempo total del proceso en segundos.
    :return: Tuple con (levenshtein_threshold, jaccard_threshold)
    """
    lev_start, lev_end = 0.2, 0.00
    jac_start, jac_end = 0.7, 1

    progress = min(elapsed_time / total_time, 1.0)

    lev_threshold = lev_start - (lev_start - lev_end) * progress
    jac_threshold = jac_start - (jac_start - jac_end) * progress

    return lev_threshold, jac_threshold

def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
  """Returns the tempered softmax of 1D finite `logits`."""
  if not np.all(np.isfinite(logits)):
    non_finites = set(logits[~np.isfinite(logits)])
    raise ValueError(f'`logits` contains non-finite value(s): {non_finites}')
  if not np.issubdtype(logits.dtype, np.floating):
    logits = np.array(logits, dtype=np.float32)
  result = scipy.special.softmax(logits / temperature, axis=-1)
  index = np.argmax(result)
  result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index+1:])
  return result



