import click
from rich.traceback import install

from implementation import config
from implementation.funfuzz import fuzz

install()


@click.command()
@click.option("config_file", "--config", type=str, default=None, help="Path to the configuration file.")
@click.option("batch_size", "--batch_size", type=int, default=None, help="batch size for the model")
@click.option("target", "--target", type=str, help="specific target to run")
@click.option("failures", "--failures/--no-failures", default=False, help="run with failures in islands or not")
@click.option("remove_used", "--remove_used/--no-remove_used", default=False, help="whether to remove used programs or just penalize them")
@click.option("incremental_score", "--incremental_score/--no-incremental_score", default=False, help="whether to use incremental score based on seen coverage")
@click.option("single_coverage", "--single_coverage/--no-single_coverage", default=False, help="whether to have a single coverage score for all islands or differents")
@click.option("include_zero_score", "--include_zero_score/--no-include_zero_score", default=True, help="whether to include in islands programs with zero coverage added")
@click.option("value_time", "--value_time/--no-value_time", default=True, help="whether to value compilation time")
@click.option("filter_programs", "--filter_programs/--no-filter_programs", default=True, help="whether to filter programs before adding to island")
@click.option("use_combine", "--use_combine/--no-use_combine", default=True, help="whether to use combine strategy")
@click.option("use_old_sharing", "--use_old_sharing/--no-use_old_sharing", default=False, help="whether to use old sharing island strategy")
@click.option("use_vLLM", "--use_vLLM", default=True, help="whether to use vLLM api or HuggingFace")
@click.option("mutator_use_ollama", "--mutator_use_ollama/--no-mutator_use_ollama", default=False, help="whether to use Ollama for mutator")
@click.option("mutator_model_name", "--mutator_model_name", type=str, default="qwen3:8b", help="model name for mutator")
@click.option("target_use_ollama", "--target_use_ollama/--no-target_use_ollama", default=True, help="whether to use Ollama for target")
@click.option("target_use_router", "--target_use_router/--no-target_use_router", default=False, help="whether to use OpenRouter for target")
@click.option("judge_use_ollama", "--judge_use_ollama/--no-judge_use_ollama", default=True, help="whether to use Ollama for judge")
@click.option("judge_use_router", "--judge_use_router/--no-judge_use_router", default=False, help="whether to use OpenRouter for judge")
@click.option("router_api_key", "--router_api_key", type=str, default="YOUR_API_KEY", help="OpenRouter API key")
@click.option("barrier_model_name", "--barrier_model_name", type=str, default="qwen3:8b", help="model name for barrier")
@click.option("barrier_use_ollama", "--barrier_use_ollama/--no-barrier_use_ollama", default=False, help="whether to use Ollama for barrier")
@click.option("barrier_use_vllm", "--barrier_use_vllm/--no-barrier_use_vllm", default=False, help="whether to use vLLM for barrier")
@click.option("use_ollama_gateway", "--use_ollama_gateway/--no-use_ollama_gateway", default=True, help="whether to route Ollama calls through the gateway instead of calling Ollama directly")
@click.option("ollama_gateway_url", "--ollama_gateway_url", type=str, default="http://localhost:11434/gateway/chat/sync", help="gateway URL used when use_ollama_gateway is enabled")
@click.option("ollama_direct_host", "--ollama_direct_host", type=str, default="localhost", help="Ollama host used for direct calls when use_ollama_gateway is disabled")
@click.option("target_ollama_mode", "--target_ollama_mode", type=click.Choice(["inherit", "gateway", "direct"]), default="inherit", show_default=True, help="how target Ollama calls are routed")
@click.option("target_ollama_gateway_url", "--target_ollama_gateway_url", type=str, default="", help="gateway URL override for target Ollama calls")
@click.option("target_ollama_direct_host", "--target_ollama_direct_host", type=str, default="", help="direct Ollama host override for target calls")
@click.option("judge_ollama_mode", "--judge_ollama_mode", type=click.Choice(["inherit", "gateway", "direct"]), default="inherit", show_default=True, help="how judge Ollama calls are routed")
@click.option("judge_ollama_gateway_url", "--judge_ollama_gateway_url", type=str, default="", help="gateway URL override for judge Ollama calls")
@click.option("judge_ollama_direct_host", "--judge_ollama_direct_host", type=str, default="", help="direct Ollama host override for judge calls")
@click.option("target_model_name", "--target_model_name", type=str, default="gpt-oss:120b", help="model name for target")
@click.option("judge_model_name", "--judge_model_name", type=str, default="gpt-oss:120b", help="model name for judge")
@click.option("seeds_path", "--seeds_path", type=str, default="", help="whether to use seeds and its path")
@click.option("target_category", "--target_category", type=str, default="", help="the target category of programs to run")
@click.option("use_goal", "--use_goal", default=True, help="whether to use goal targeted version of FunFuzz")
@click.option("hard_reset", "--hard_reset/--no-hard_reset", default=False, help="if enabled, do not carry examples between goals")
@click.option("use_async", "--use_async/--no-use_async", default=False, help="whether to use async calls to the LLM (parallelization at request level)")
@click.option("use_config_seeds", "--use_config_seeds/--no-use_config_seeds", default=False, help="whether to use config seeds or the ones in seeds path")
@click.option("use_random_selection", "--use_random_selection/--no-use_random_selection", default=False, help="whether to use random selection of programs instead of scoring")
@click.option("time", "--time", type=int, default=100 * 3600, help="time budget in seconds")
@click.option("use_context_priming", "--use_context_priming", type=bool, default=True, help="time budget in seconds")
@click.option("max_templates", "--max_templates", type=int, default=10000, help="maximum number of generated programs")
@click.option("output_folder", "--output_folder", type=str, default="asr_logs", help="output folder for the runs")
@click.option("prompt_possibilities", "--prompt_possibilities", type=int, default=5, help="number of prompts to use for mutations")
@click.option("stats_filename", "--stats_filename", type=str, default="mutator_stats.json", help="filename for mutator stats json")
@click.option("start_goal", "--start_goal", type=int, default=1, help="1-based goal number to start from when using goal mode")
def cli(
    config_file,
    batch_size,
    target,
    failures,
    remove_used,
    incremental_score,
    single_coverage,
    include_zero_score,
    value_time,
    filter_programs,
    use_combine,
    use_old_sharing,
    use_vLLM,
    seeds_path,
    use_async,
    use_config_seeds,
    use_random_selection,
    time,
    max_templates,
    mutator_use_ollama,
    mutator_model_name,
    target_use_ollama,
    target_use_router,
    target_model_name,
    judge_use_ollama,
    judge_use_router,
    judge_model_name,
    router_api_key,
    barrier_model_name,
    barrier_use_ollama,
    barrier_use_vllm,
    use_ollama_gateway,
    ollama_gateway_url,
    ollama_direct_host,
    target_ollama_mode,
    target_ollama_gateway_url,
    target_ollama_direct_host,
    judge_ollama_mode,
    judge_ollama_gateway_url,
    judge_ollama_direct_host,
    use_context_priming,
    target_category,
    use_goal,
    hard_reset,
    output_folder,
    prompt_possibilities,
    stats_filename,
    start_goal
):
    """Ejecuta FunFuzz con parametros de linea de comandos."""
    _ = config_file
    _ = target
    _ = use_old_sharing
    _ = use_config_seeds
    _ = use_random_selection

    conf = config.Config()
    if batch_size is not None:
        conf = config.Config(samples_per_prompt=batch_size)

    fuzz(
        number_of_iterations=max_templates,
        total_time=time,
        failures=failures,
        remove_used=remove_used,
        incremental_score=incremental_score,
        single_coverage=single_coverage,
        include_zero_score=include_zero_score,
        value_time=value_time,
        filter_programs=filter_programs,
        config=conf,
        use_combine=use_combine,
        use_vLLM=use_vLLM,
        seeds_path=seeds_path,
        use_async=use_async,
        mutator_use_ollama=mutator_use_ollama,
        mutator_model_name=mutator_model_name,
        target_use_ollama=target_use_ollama,
        target_use_router=target_use_router,
        target_model_name=target_model_name,
        judge_use_ollama=judge_use_ollama,
        judge_use_router=judge_use_router,
        judge_model_name=judge_model_name,
        router_api_key=router_api_key,
        barrier_model_name=barrier_model_name,
        barrier_use_ollama=barrier_use_ollama,
        barrier_use_vllm=barrier_use_vllm,
        use_ollama_gateway=use_ollama_gateway,
        ollama_gateway_url=ollama_gateway_url,
        ollama_direct_host=ollama_direct_host,
        target_ollama_mode=target_ollama_mode,
        target_ollama_gateway_url=target_ollama_gateway_url,
        target_ollama_direct_host=target_ollama_direct_host,
        judge_ollama_mode=judge_ollama_mode,
        judge_ollama_gateway_url=judge_ollama_gateway_url,
        judge_ollama_direct_host=judge_ollama_direct_host,
        use_context_priming=use_context_priming,
        target_category=target_category,
        use_goal=use_goal,
        hard_reset=hard_reset,
        output_folder=output_folder,
        prompt_possibilities=prompt_possibilities,
        stats_filename=stats_filename,
        start_goal=start_goal
    )


if __name__ == "__main__":
    cli()
