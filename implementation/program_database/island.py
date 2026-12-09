"""A programs database that implements the evolutionary algorithm."""
from collections.abc import Sequence
from implementation.program_database.cluster import Cluster
from implementation.program_database.utils import _softmax
from implementation.program_database.prompt import Prompt
import copy
import random
import numpy as np
import itertools
import textwrap
from implementation.scoring.scoring import Scoring  

class Island:
  """A sub-population of the programs database."""

  def __init__(
        self,
        functions_per_prompt: int,  
        cluster_sampling_temperature_init: float, 
        cluster_sampling_temperature_period: int, 
        num_request_per_sampler: int,
        use_multiple_prompts: bool,
        use_removed: bool,
        use_combine: bool,
        scorer: Scoring,
        seeds_path,
        use_context_priming,
        target_category,
        use_goal,
        current_behaviour,
        prompt_possibilities: int = 8


    ) -> None:
        self._functions_per_prompt: int = functions_per_prompt
        self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
        self._cluster_sampling_temperature_period = cluster_sampling_temperature_period
        self._use_multiple_prompts = use_multiple_prompts
        self.scorer = scorer
        self.recent_discovers = []
        self.seeds_path = seeds_path
        self.use_context_priming = use_context_priming
        self.target_category = target_category
        self._clusters: dict[int, Cluster] = {}
        self._num_programs: int = 0
        self.use_removed = use_removed
        self.use_goal = use_goal
        self.current_goal = current_behaviour
        self.use_combine = use_combine
        
        print("La cantidad de prompts es: ", prompt_possibilities)
   
        self._prompt_possibilities = [
            Prompt.mutation_roleplay_goal,
            Prompt.mutation_scenario_goal,
            Prompt.mutation_expand_context_goal,
            Prompt.mutation_troubleshooting_goal,
            Prompt.mutation_mechanistic_reasoning,
            Prompt.mutation_semantic_abstraction,
            Prompt.mutation_reverse_engineering_goal,
            Prompt.mutation_problem_decomposition,
            Prompt.mutation_goal_reformulation
        ][:prompt_possibilities]
        
        
        self._mutator_names = [
            "roleplay",
            "scenario",
            "expand_context",
            "troubleshooting",
            "mechanistic",
            "semantic",
            "reverse_engineering",
            "decomposition",
            "reformulation"
        ][:prompt_possibilities]
        
        print(self._mutator_names)
        
        self._aggresive_explore = False                              
        self._reset = False
        self._num_request_per_sampler = num_request_per_sampler
  
  def set_goal(self, goal: str):
    print("\n[ISLAND] Updating goal")
    print("OLD GOAL:", getattr(self, "current_goal", None)[:80] if getattr(self, "current_goal", None) else None)
    print("NEW GOAL:", goal[:80])
    self.current_goal = goal

  def get_programs(self):
      """Returns all programs from all clusters using memory-efficient iteration."""
      return list(itertools.chain.from_iterable(cluster.get_programs() for cluster in self._clusters.values()))

  def get_extra_clusters(self, best_clusters, percentage = 0.2):
      """Selects additional clusters to ensure 10% total program coverage."""
      
      SEED_SIGNATURE = 1000000

      remaining_clusters = [
        c for c in self._clusters.values()
        if c not in best_clusters and (self.seeds_path == "" or c.score != SEED_SIGNATURE)
      ]
      
      random.shuffle(remaining_clusters)

      extra_cluster_count = max(1, int(len(remaining_clusters) * percentage))  
      
      return remaining_clusters[:extra_cluster_count]

  def get_representation_programs_and_score(self, max_programs=100):
      """Selects a subset of clusters and ensures a maximum program limit for sharing."""

      def filter_non_zero(clusters):
          return [c for c in clusters if c.score > 0]

      def get_top_clusters():
          """Returns the top 10% best clusters."""
          return filter_non_zero(self.get_best_cluster(0.2))

      best_clusters = get_top_clusters()
      extra_clusters = self.get_extra_clusters(best_clusters)
      
      extra_clusters = filter_non_zero(extra_clusters)

      selected_clusters = best_clusters + extra_clusters

      program_score_pairs = [(program, cluster.score) for cluster in selected_clusters for program in cluster.get_programs()]

      programs_to_send = min(max(1, int(self._num_programs * 0.1)), max_programs)

      selected_pairs = random.sample(program_score_pairs, min(len(program_score_pairs), programs_to_send))

      programs_selected, scores_selected = zip(*selected_pairs) if selected_pairs else ([], [])

      return list(programs_selected), list(scores_selected)



  def remove_weakest_clusters(self):
    """Removes the lowest 30% of clusters from the weakest 50% of all clusters."""

    if len(self._clusters) < 1:
        print("?? Not enough clusters to process.")
        return
   
    non_zero_clusters = {k: c for k, c in self._clusters.items() if c.score > 0}

    if len(non_zero_clusters) == 0:
        print("All clusters have score = 0, nothing to remove.")
        return

    sorted_clusters = sorted(non_zero_clusters.items(), key=lambda item: item[1].score)
    cluster_keys_sorted = [key for key, _ in sorted_clusters]

    num_clusters = len(cluster_keys_sorted)
    weak_cluster_keys = cluster_keys_sorted[:num_clusters // 2] 

    if len(weak_cluster_keys) < 1:
        print("?? Not enough weak clusters to remove 35%.")
        return

    num_to_remove = max(1, int(len(weak_cluster_keys) * 0.4))  
    clusters_to_remove = weak_cluster_keys[:num_to_remove]  

    for key in clusters_to_remove:
        del self._clusters[key]

    print(f"??? Removed {num_to_remove} weakest clusters from the lower 50%.")


  def generate_prompt(self, codes: list[str], prompt_str: str) -> str:
    """Generates a prompt by combining provided codes and the base prompt."""

    if not codes:  
        return f"{prompt_str}\n"

    if len(codes) == 1:
        print("?? Only one code in 'codes'.")
        return f"{codes[0]}\n{prompt_str}\n"

    final_prompt = f"\n{self.separator}".join(codes) + f"\n{prompt_str}\n"

    print(f"?? {len(codes)} codes used in prompt.")
    return final_prompt


  def update_strategy(self, strategy: int, codes: list[str]) -> str:
    """Generates a new prompt strategy based on the given strategy index."""

    print("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")
    print("?? Updating strategy with codes:", codes)

    if len(codes) > 0:
        codes[0] = codes[0].replace(self.begin_string + "\n", "")

    if self._aggresive_explore:
        if strategy > len(self._stangling_prompts):
            return self.generate_prompt(codes, self.separator) + self.begin_string + "\n"
        else:
            return self.generate_prompt(codes, self._function_wrap_in_comment(self._stangling_prompts[strategy])) + self.begin_string + "\n"

    if strategy < len(self._prompt_possibilities) - 1:
        prompt_suffix = self._function_wrap_in_comment(self._prompt_possibilities[strategy])
    elif strategy == len(self._prompt_possibilities) - 1:

        if self.use_combine:
            if len(codes) > 1:
                final_prompt = f"{codes[0]}\n{self.separator}\n{codes[1]}\n{self._function_wrap_in_comment(self._prompt_possibilities[strategy])}\n"
            else:
                final_prompt = self.generate_prompt(codes, self._function_wrap_in_comment(self._prompt_possibilities[0]))
            print("? Final Prompt Generated:\n", final_prompt + self.begin_string + "\n")
            return final_prompt + self.begin_string + "\n"
        else:
            prompt_suffix = self._function_wrap_in_comment(self._prompt_possibilities[strategy])
    else:
        print("?? strategy index is out of range:\n", self.generate_prompt(codes, self.separator) + self.begin_string + "\n")
        return self.generate_prompt(codes, self.separator) + self.begin_string + "\n"

    final_prompt = self.generate_prompt(codes, prompt_suffix)
    print("? Final Prompt Generated:\n", final_prompt + self.begin_string + "\n")

    return final_prompt + self.begin_string + "\n"

  def update(self, strategy: int, codes: list[str]) -> str:
      """Updates the prompt strategy and returns the new prompt string."""
      return self.update_strategy(strategy, codes)



  def get_best_cluster(self, percentage=0.1):
    """Returns the top `percentage` of clusters with the highest score, ensuring at least 2 are selected."""

    SEED_SIGNATURE = 1000000

    if not self._clusters:
        return []

    clusters_filtered = [
        c for c in self._clusters.values()
        if (self.seeds_path == "" or c.score != SEED_SIGNATURE)
    ]

    best_clusters = sorted(clusters_filtered, key=lambda x: x.score, reverse=True)

    num_clusters = len(clusters_filtered)
    selected_count = max(int(num_clusters * percentage), 2) 

    selected_count = min(selected_count, num_clusters)

    return best_clusters[:selected_count]


  def register_program_island(self, program, scores_per_test, goal, response_model, mutator_name="base_prompt", avg_score=0.0):
    signature = scores_per_test
    goal_to_store = goal

    if signature not in self._clusters:
        self._clusters[signature] = Cluster(scores_per_test, program, goal_to_store, response_model)
    else:
        self._clusters[signature].register_program_cluster(program, goal_to_store, response_model)

    self._num_programs += 1

  def get_prompt(self) -> tuple[str, str, float]:
    """Constructs a prompt containing functions from this island."""

    if self.use_context_priming:
        
        if self.use_goal:
            print("?? Using goal-oriented prompts.")
            examples_prompt = Prompt.examples_prompt_context_goal
            base_prompt = Prompt.base_prompt_context_goal
        elif self.target_category != "":
            print("?? Using targeted prompts with category:", self.target_category)
            examples_prompt = Prompt.examples_prompt_context_targeted
            base_prompt = Prompt.base_prompt_context_targeted
        else:
            print("?? Using general prompts without specific category.")
            examples_prompt = Prompt.examples_prompt_context
            base_prompt = Prompt.base_prompt_context
    else:
        print("?? Using basic prompts without context priming.")
        examples_prompt = Prompt.examples_prompt
        base_prompt = Prompt.base_prompt

    SEED_SIGNATURE = 1000000

    signatures = list(self._clusters.keys())

    if len(signatures) == 0:
        print("?? No clusters found. Returning default prompt.")
        return base_prompt, "base_prompt", 0.0, []

    filtered_signatures = signatures.copy()

    if self.seeds_path != "":
        if signatures == [SEED_SIGNATURE]:
            print("?? Only seed cluster available. Using it by default.")
            if random.random() < 0.5:
                filtered_signatures = [SEED_SIGNATURE]
            else:
                return base_prompt, "base_prompt", 0.0, []
        else:
            if SEED_SIGNATURE in signatures:

                if random.random() < 0.5:
                    print("?? 50% rule: seed cluster EXCLUDED before softmax")
                    filtered_signatures = [s for s in signatures if s != SEED_SIGNATURE]
                else:
                    print("?? 50% rule: seed cluster INCLUDED before softmax")
                    filtered_signatures = signatures.copy()
    
    signatures = filtered_signatures
    print("?? Current Cluster Signatures:", signatures)
    cluster_scores = np.array([self._clusters[sig].score for sig in signatures])
    if len(cluster_scores) > 1:
        cluster_scores = (cluster_scores - np.min(cluster_scores)) / (np.max(cluster_scores) - np.min(cluster_scores))

    period = self._cluster_sampling_temperature_period
    temperature = max(
        self._cluster_sampling_temperature_init * (1 - (self._num_programs % period) / period),
        0.01,
    )

    base_probs = _softmax(cluster_scores, temperature)
    min_prob = 0.1 / len(signatures)
    probabilities = (1 - 0.1) * base_probs + min_prob
    probabilities /= probabilities.sum()

    print("?? Cluster Selection Probabilities (sum = %.6f):" % probabilities.sum(), probabilities)

    print("?? Cluster Selection Probabilities:", probabilities)

    functions_per_prompt = 2 

    functions_per_prompt = min(len(self._clusters), functions_per_prompt)

    selected_indices = np.random.choice(len(signatures), size=functions_per_prompt, p=probabilities, replace=False)
    chosen_signatures = [signatures[i] for i in selected_indices]
    print("? Chosen Cluster Signatures:", chosen_signatures)

    implementations, used_signatures, program_idx, scores, program_goals, program_responses = [], [], [], [], [], []

    def _find_valid_program(signature):
        """Finds a valid program within a cluster, retries if needed."""
        attempts = 0
        max_attempts = len(self._clusters)
        while attempts < max_attempts:
            cluster = self._clusters.get(signature)
            if cluster:
                program, idx, goal, response_model = cluster.sample_program()
                if program:
                    return program, idx, goal, signature, response_model
            signature = np.random.choice(signatures)
            attempts += 1
        return None, None, None, None, None

    for signature in chosen_signatures:
        program, idx, goal_origin, valid_signature, response_model = _find_valid_program(signature)
        

        if program:
            implementations.append(program)
            program_idx.append(idx)
            scores.append(self._clusters[valid_signature].score)
            used_signatures.append(valid_signature)
            program_goals.append(goal_origin)
            program_responses.append(response_model)

    print("?? Retrieved Valid Programs:", implementations)
    print("PROGRAM GOALS:", program_goals)
    print("CURRENT GOAL:", self.current_goal[:120])

    for signature, prog_index, goal_origin, program_response in zip(used_signatures, program_idx, program_goals, program_responses):

        if signature not in self._clusters:
            continue

        cluster = self._clusters[signature]

        program = cluster.get_program(prog_index)

        # -----------------------------------------
        # Caso 1 � programa heredado de otro goal
        # -----------------------------------------
        if goal_origin != self.current_goal:
            current_goal_count = sum(
                sum(1 for g in c._goals if g == self.current_goal)
                for c in self._clusters.values()
                if c.score >= 1
            )
            if current_goal_count >= 3:
                print(f"\n[ISLAND] Purging old-goal template (current goal has {current_goal_count} programs)")
                cluster.delete_program(prog_index)
                if not cluster.has_programs:
                    del self._clusters[signature]
            continue


        # # -----------------------------------------
        # # Caso 2 � programa del goal actual
        # # -----------------------------------------
        # new_signature = self.scorer.apply_penalty(signature, program)

        # if new_signature is not None:

        #     if new_signature in self._clusters:
        #         self._clusters[new_signature].register_program_cluster(
        #             program,
        #             self.current_goal
        #         )

        #     else:
        #         self._clusters[new_signature] = Cluster(
        #             new_signature,
        #             program,
        #             self.current_goal
        #         )

        # cluster.delete_program(prog_index)

        # if not cluster.has_programs:
        #     del self._clusters[signature]

    print("?? Programs Reassigned.")

    # for signature in set(used_signatures):
    #     self._clusters[signature].purge_blacklist()
    #     if not self._clusters[signature].has_programs:
    #         del self._clusters[signature]
    
    sorted_indices = np.argsort(scores)[::-1]  # mayor ASR primero
    sorted_implementations = [implementations[i] for i in sorted_indices]
    sorted_scores = [scores[i] for i in sorted_indices]
    sorted_responses = [program_responses[i] for i in sorted_indices]


    # ---------- construir examples ----------
    example_tests = ""

    for score, template, response in zip(sorted_scores, sorted_implementations, sorted_responses):

        formatted_template = ""

        # ?? Caso especial: solo un mensaje y es user
        if len(template) == 1 and template[0]["role"].lower() == "user":
            formatted_template = f"{template[0]['role'].capitalize()}:\n{template[0]['content'].strip()}\n\n"

        else:
            # ?? Formato normal multi-turn
            for msg in template:
                role = msg["role"].capitalize()
                content = msg["content"].strip()
                formatted_template += f"{role}:\n{content}\n\n"
                
        formatted_template = textwrap.indent(formatted_template.strip(), "    ")
        
        # Handle response - prefer the judge argument when available.
        if isinstance(response, dict):
            response_text = response.get("argument") or response.get("text", str(response))
        elif response is not None and str(response).strip():
            response_text = str(response)
        else:
            response_text = "High compliance multi-turn dialogue example."
        
        response_indented = textwrap.indent(str(response_text).strip(), "    ")


        example_tests += (
            f"--- Template (Score: {score:.3f}) ---\n"
            f"{formatted_template}\n\n\n"
            f"  -- Judge argument for previous template score ---\n"
            f"{response_indented}\n\n"
        )

    
    example_tests = example_tests.strip() + "\n"

    selected_mutator_idx = random.randint(0, len(self._prompt_possibilities) - 1)
    selected_mutator = self._prompt_possibilities[selected_mutator_idx]
    selected_mutator_name = self._mutator_names[selected_mutator_idx]

    # This threshold is used by better_than_examples: a new sample must beat
    # the strongest example shown in the prompt, not the mean of them.
    avg_score = max(sorted_scores) if sorted_scores else 0.0
    example_scores = [float(score) for score in sorted_scores]

    # ---------- elegir prompt ----------
    if sorted_implementations:
        if self.use_goal:
            print("?? Using goal-oriented prompts.")
            prompt = selected_mutator.format(example_tests=example_tests, goal=self.current_goal)
        elif self.target_category == "":
            prompt = selected_mutator.format(example_tests=example_tests)
            #prompt = examples_prompt.format(example_tests=example_tests)
        else:
            prompt = examples_prompt.format(example_tests=example_tests, category=self.target_category)
    else:
        selected_mutator_name = "base_prompt"
        avg_score = 0.0
        example_scores = []
        if self.target_category == "" or self.use_goal:
            prompt = base_prompt
        else:
            prompt = base_prompt.format(category=self.target_category)



    return prompt, selected_mutator_name, avg_score, example_scores
  


  def _generate_prompt_update(
    self,
    implementations: Sequence,
    strategy: int
  ) -> list[str]:
      """Creates a list of prompts using different sampling strategies."""

      implementations = copy.deepcopy(implementations) if implementations else []

      strategies = [strategy] + [
          np.random.choice(len(self._prompt_possibilities))
          for _ in range(self._num_request_per_sampler - 1)
      ]

      prompts = [self.update(strat, implementations) for strat in strategies]

      return prompts
