import os
import json
import logging
from typing import List, Union, Tuple

from FlagEmbedding import FlagAutoModel, FlagAutoReranker, AbsEmbedder, AbsReranker

from .arguments import AbsEvalArgs, AbsEvalModelArgs
from .evaluator import AbsEvaluator
from .searcher import (
    EvalRetriever,
    EvalDenseRetriever,
    EvalSparseRetriever,
    EvalColbertRetriever,
    EvalHybridRetriever,
    EvalReranker
)
from .data_loader import AbsEvalDataLoader

try:
    from FlagEmbedding.utils.wandb_utils import log_metrics, wandb_is_active, init_wandb, finish_wandb
except ImportError:
    log_metrics = None
    wandb_is_active = lambda: False
    init_wandb = None
    finish_wandb = None

logger = logging.getLogger(__name__)


class AbsEvalRunner:
    """
    Abstract class of evaluation runner.

    Args:
        eval_args (AbsEvalArgs): :class:AbsEvalArgs object with the evaluation arguments.
        model_args (AbsEvalModelArgs): :class:AbsEvalModelArgs object with the model arguments.
    """
    def __init__(
        self,
        eval_args: AbsEvalArgs,
        model_args: AbsEvalModelArgs,
    ):
        self.eval_args = eval_args
        self.model_args = model_args

        self.retriever, self.reranker = self.load_retriever_and_reranker()
        self.data_loader = self.load_data_loader()
        self.evaluator = self.load_evaluator()

    @staticmethod
    def get_models(model_args: AbsEvalModelArgs) -> Tuple[AbsEmbedder, Union[AbsReranker, None]]:
        """Get the embedding and reranker model

        Args:
            model_args (AbsEvalModelArgs): :class:AbsEvalModelArgs object with the model arguments.

        Returns:
            Tuple[AbsEmbedder, Union[AbsReranker, None]]: A :class:AbsEmbedder object of embedding model, and
                :class:AbsReranker object of reranker model if path provided.
        """
        embedder = FlagAutoModel.from_finetuned(
            model_name_or_path=model_args.embedder_name_or_path,
            model_class=model_args.embedder_model_class,
            normalize_embeddings=model_args.normalize_embeddings,
            pooling_method=model_args.pooling_method,
            use_fp16=model_args.use_fp16,
            query_instruction_for_retrieval=model_args.query_instruction_for_retrieval,
            query_instruction_format=model_args.query_instruction_format_for_retrieval,
            devices=model_args.devices,
            examples_for_task=model_args.examples_for_task,
            examples_instruction_format=model_args.examples_instruction_format,
            trust_remote_code=model_args.trust_remote_code,
            cache_dir=model_args.cache_dir,
            batch_size=model_args.embedder_batch_size,
            query_max_length=model_args.embedder_query_max_length,
            passage_max_length=model_args.embedder_passage_max_length,
        )
        embedder.model.config._name_or_path = model_args.embedder_name_or_path
        reranker = None
        if model_args.reranker_name_or_path is not None:
            reranker = FlagAutoReranker.from_finetuned(
                model_name_or_path=model_args.reranker_name_or_path,
                model_class=model_args.reranker_model_class,
                peft_path=model_args.reranker_peft_path,
                use_fp16=model_args.use_fp16,
                use_bf16=model_args.use_bf16,
                query_instruction_for_rerank=model_args.query_instruction_for_rerank,
                query_instruction_format=model_args.query_instruction_format_for_rerank,
                passage_instruction_for_rerank=model_args.passage_instruction_for_rerank,
                passage_instruction_format=model_args.passage_instruction_format_for_rerank,
                cache_dir=model_args.cache_dir,
                trust_remote_code=model_args.trust_remote_code,
                devices=model_args.devices,
                normalize=model_args.normalize,
                prompt=model_args.prompt,
                cutoff_layers=model_args.cutoff_layers,
                compress_layers=model_args.compress_layers,
                compress_ratio=model_args.compress_ratio,
                batch_size=model_args.reranker_batch_size,
                query_max_length=model_args.reranker_query_max_length,
                max_length=model_args.reranker_max_length,
            )
            reranker.model.config._name_or_path = model_args.reranker_name_or_path
        return embedder, reranker

    def load_retriever_and_reranker(self) -> Tuple[EvalRetriever, Union[EvalReranker, None]]:
        """Load retriever and reranker for evaluation based on retrieval_mode.

        Returns:
            Tuple[EvalRetriever, Union[EvalReranker, None]]: A retriever object for retrieval
                (type depends on retrieval_mode), and a :class:EvalReranker object if reranker provided.
        """
        embedder, reranker = self.get_models(self.model_args)

        retrieval_mode = self.eval_args.retrieval_mode
        logger.info(f"Loading retriever with mode: {retrieval_mode}")

        if retrieval_mode == "dense":
            retriever = EvalDenseRetriever(
                embedder,
                search_top_k=self.eval_args.search_top_k,
                overwrite=self.eval_args.overwrite
            )
        elif retrieval_mode == "sparse":
            retriever = EvalSparseRetriever(
                embedder,
                search_top_k=self.eval_args.search_top_k,
                overwrite=self.eval_args.overwrite
            )
        elif retrieval_mode == "colbert":
            retriever = EvalColbertRetriever(
                embedder,
                search_top_k=self.eval_args.search_top_k,
                overwrite=self.eval_args.overwrite,
                rerank_top_k=self.eval_args.rerank_top_k,
                compute_score_batch_size=self.eval_args.compute_score_batch_size
            )
        elif retrieval_mode == "dense+sparse":
            retriever = EvalHybridRetriever(
                embedder,
                search_top_k=self.eval_args.search_top_k,
                overwrite=self.eval_args.overwrite,
                dense_weight=self.eval_args.dense_weight,
                sparse_weight=self.eval_args.sparse_weight,
                colbert_weight=0.0  # No ColBERT for dense+sparse mode
            )
        elif retrieval_mode == "all":
            retriever = EvalHybridRetriever(
                embedder,
                search_top_k=self.eval_args.search_top_k,
                overwrite=self.eval_args.overwrite,
                dense_weight=self.eval_args.dense_weight,
                sparse_weight=self.eval_args.sparse_weight,
                colbert_weight=self.eval_args.colbert_weight,
                rerank_top_k=self.eval_args.rerank_top_k,
                compute_score_batch_size=self.eval_args.compute_score_batch_size
            )
        else:
            raise ValueError(
                f"Invalid retrieval_mode: {retrieval_mode}. "
                f"Available modes: ['dense', 'sparse', 'colbert', 'dense+sparse', 'all']"
            )

        if reranker is not None:
            reranker = EvalReranker(reranker, rerank_top_k=self.eval_args.rerank_top_k)
        return retriever, reranker

    def load_data_loader(self) -> AbsEvalDataLoader:
        """Load the data loader

        Returns:
            AbsEvalDataLoader: Data loader object for that specific task.
        """
        data_loader = AbsEvalDataLoader(
            eval_name=self.eval_args.eval_name,
            dataset_dir=self.eval_args.dataset_dir,
            cache_dir=self.eval_args.cache_path,
            token=self.eval_args.token,
            force_redownload=self.eval_args.force_redownload,
        )
        return data_loader

    def load_evaluator(self) -> AbsEvaluator:
        """Load the evaluator for evaluation

        Returns:
            AbsEvaluator: the evaluator to run the evaluation.
        """
        evaluator = AbsEvaluator(
            eval_name=self.eval_args.eval_name,
            data_loader=self.data_loader,
            overwrite=self.eval_args.overwrite,
        )
        return evaluator

    @staticmethod
    def evaluate_metrics(
        search_results_save_dir: str,
        output_method: str = "markdown",
        output_path: str = "./eval_dev_results.md",
        metrics: Union[str, List[str]] = ["ndcg_at_10", "recall_at_10"]
    ):
        """Evaluate the provided metrics and write the results.

        Args:
            search_results_save_dir (str): Path to save the search results.
            output_method (str, optional): Output results to `json` or `markdown`. Defaults to :data:`"markdown"`.
            output_path (str, optional): Path to write the output. Defaults to :data:`"./eval_dev_results.md"`.
            metrics (Union[str, List[str]], optional): metrics to use. Defaults to :data:`["ndcg_at_10", "recall_at_10"]`.

        Raises:
            FileNotFoundError: Eval results not found
            ValueError: Invalid output method
        """
        eval_results_dict = {}
        wandb_metrics = {}

        for model_name in sorted(os.listdir(search_results_save_dir)):
            model_search_results_save_dir = os.path.join(search_results_save_dir, model_name)
            if not os.path.isdir(model_search_results_save_dir):
                continue
            for reranker_name in sorted(os.listdir(model_search_results_save_dir)):
                reranker_search_results_save_dir = os.path.join(model_search_results_save_dir, reranker_name)
                if not os.path.isdir(reranker_search_results_save_dir):
                    continue
                eval_results_path = os.path.join(reranker_search_results_save_dir, 'EVAL', "eval_results.json")
                if os.path.exists(eval_results_path):
                    eval_results = json.load(open(eval_results_path, encoding='utf-8'))
                else:
                    logger.warning(f"Eval results not found: {eval_results_path}")
                    continue

                if model_name not in eval_results_dict:
                    eval_results_dict[model_name] = {}
                eval_results_dict[model_name][reranker_name] = eval_results

                if wandb_is_active():
                    prefix = f"eval/{model_name}/{reranker_name}"
                    for metric_key, metric_value in eval_results.items():
                        if isinstance(metric_value, (int, float)):
                            wandb_metrics[f"{prefix}/{metric_key}"] = metric_value
                        elif isinstance(metric_value, dict):
                            for sub_key, sub_value in metric_value.items():
                                if isinstance(sub_value, (int, float)):
                                    wandb_metrics[f"{prefix}/{metric_key}/{sub_key}"] = sub_value

        if wandb_metrics:
            log_metrics(wandb_metrics, commit=True)
            logger.info(f"Logged {len(wandb_metrics)} metrics to wandb")

        if output_method == "json":
            AbsEvaluator.output_eval_results_to_json(eval_results_dict, output_path)
        elif output_method == "markdown":
            AbsEvaluator.output_eval_results_to_markdown(eval_results_dict, output_path, metrics)
        else:
            raise ValueError(f"Invalid output method: {output_method}. Available methods: ['json', 'markdown']")

    def run(self):
        """
        Run the whole evaluation.
        """
        # Initialize wandb if requested
        if self.eval_args.use_wandb:
            if init_wandb is None:
                logger.warning(
                    "wandb logging was requested with --use_wandb, but "
                    "FlagEmbedding.utils.wandb_utils could not be imported. "
                    "Continuing without wandb logging."
                )
            else:
                # Prepare config with evaluation parameters
                wandb_config = {
                    "eval_name": self.eval_args.eval_name,
                    "search_top_k": self.eval_args.search_top_k,
                    "rerank_top_k": self.eval_args.rerank_top_k,
                    "embedder_name_or_path": self.model_args.embedder_name_or_path,
                    "reranker_name_or_path": self.model_args.reranker_name_or_path,
                    "embedder_model_class": self.model_args.embedder_model_class,
                    "use_fp16": self.model_args.use_fp16,
                    "use_bf16": self.model_args.use_bf16,
                }

                init_wandb(
                    use_wandb=True,
                    project=self.eval_args.wandb_project,
                    entity=self.eval_args.wandb_entity,
                    run_name=self.eval_args.wandb_run_name,
                    config=wandb_config
                )

        if self.eval_args.dataset_names is None:
            dataset_names = self.data_loader.available_dataset_names()
        else:
            dataset_names = self.data_loader.check_dataset_names(self.eval_args.dataset_names)

        # Log evaluation configuration
        if wandb_is_active():
            log_metrics(
                {
                    "eval/eval_name": self.eval_args.eval_name,
                    "eval/num_datasets": len(dataset_names) if len(dataset_names) > 0 else 1,
                    "eval/search_top_k": self.eval_args.search_top_k,
                    "eval/rerank_top_k": self.eval_args.rerank_top_k if self.eval_args.rerank_top_k else 0,
                },
                commit=False,
            )

        if len(dataset_names) == 0:
            logger.info(f"Running {self.eval_args.eval_name} evaluation on the default dataset.")
            self.evaluator(
                splits=self.eval_args.splits,
                search_results_save_dir=self.eval_args.output_dir,
                retriever=self.retriever,
                reranker=self.reranker,
                corpus_embd_save_dir=self.eval_args.corpus_embd_save_dir,
                ignore_identical_ids=self.eval_args.ignore_identical_ids,
                k_values=self.eval_args.k_values
            )
            logger.info(f"{self.eval_args.eval_name} evaluation completed.")

            if wandb_is_active():
                log_metrics(
                    {
                        "eval/progress": 1.0,
                        "eval/completed_datasets": 1,
                    },
                    commit=False,
                )
        else:
            logger.info(f"Running {self.eval_args.eval_name} evaluation on the following dataset names: {dataset_names}")
            for idx, dataset_name in enumerate(dataset_names):
                logger.info(f"Running {self.eval_args.eval_name} evaluation on: {dataset_name}")
                self.evaluator(
                    splits=self.eval_args.splits,
                    search_results_save_dir=self.eval_args.output_dir,
                    retriever=self.retriever,
                    reranker=self.reranker,
                    corpus_embd_save_dir=self.eval_args.corpus_embd_save_dir,
                    ignore_identical_ids=self.eval_args.ignore_identical_ids,
                    k_values=self.eval_args.k_values,
                    dataset_name=dataset_name,
                )

                if wandb_is_active():
                    log_metrics(
                        {
                            "eval/current_dataset": dataset_name,
                            "eval/progress": (idx + 1) / len(dataset_names),
                            "eval/completed_datasets": idx + 1,
                        },
                        commit=False,
                    )
            logger.info(f"{self.eval_args.eval_name} evaluation on {dataset_names} completed.")

        logger.info("Start computing metrics.")
        self.evaluate_metrics(
            search_results_save_dir=self.eval_args.output_dir,
            output_method=self.eval_args.eval_output_method,
            output_path=self.eval_args.eval_output_path,
            metrics=self.eval_args.eval_metrics
        )

        # Finish wandb run if it was initialized
        if self.eval_args.use_wandb and finish_wandb is not None:
            finish_wandb()
