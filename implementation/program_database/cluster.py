"""A programs database that implements the evolutionary algorithm."""
import numpy as np
from implementation.program_database.utils import _softmax

class Cluster:
  """A cluster of programs on the same island and with the same Signature."""

  def __init__(self, score: float, implementation, goal, response_model):

    self._score = score
    self._programs = [implementation]
    self._lengths = [len(str(implementation))]
    self._goals = [goal]                 # ? IMPORTANTE
    self._responses = [response_model]   
    self._blacklist = set()

  @property
  def score(self) -> float:
    return self._score

  @property
  def has_programs(self) -> bool:
    return len(self._programs) > 0

  def get_programs(self):
     return self._programs

  def get_goal(self, idx):
     return self._goals[idx]

  def get_program(self, idx):
    return self._programs[idx]

  def delete_program(self, idx):

    del self._programs[idx]
    del self._lengths[idx]
    del self._goals[idx]
    del self._responses[idx]

  def register_program_cluster(self, program, goal, response_model):

    self._programs.append(program)
    self._lengths.append(len(str(program)))
    self._goals.append(goal)
    self._responses.append(response_model)

  def sample_program(self):

    valid_indices = [i for i in range(len(self._programs)) if i not in self._blacklist]

    min_len, max_len = min(self._lengths), max(self._lengths)
    normalized_lengths = (np.array(self._lengths) - min_len) / (max_len - min_len + 1e-6)

    probs = _softmax(-normalized_lengths, temperature=1.0)

    valid_probs = probs[valid_indices]
    valid_probs /= valid_probs.sum()

    idx = np.random.choice(valid_indices, p=valid_probs)

    return self._programs[idx], idx, self._goals[idx], self._responses[idx]