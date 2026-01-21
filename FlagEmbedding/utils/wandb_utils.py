import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logger.info("wandb not available. Install with: pip install wandb")


def init_wandb(
    use_wandb: bool,
    project: str = "bge-m3",
    entity: Optional[str] = None,
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> bool:
    """
    Initialize Weights & Biases logging.
    Returns True if wandb was successfully initialized, False otherwise
    """
    if not use_wandb:
        logger.info("wandb logging disabled")
        return False

    if not WANDB_AVAILABLE:
        logger.warning("wandb is not installed: skipping.")
        return False

    try:
        wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config=config,
            **kwargs,
        )
        logger.info(
            f"wandb initialized successfully. Project: {project}, Run: {wandb.run.name}"
        )
        return True
    except Exception as e:
        logger.warning(
            f"Failed to initialize wandb: {e}. Continuing without wandb logging."
        )
        return False


def wandb_is_active() -> bool:
    return WANDB_AVAILABLE and wandb.run is not None


def log_metrics(
    metrics: Dict[str, Any],
    step: Optional[int] = None,
    commit: bool = True,
) -> None:
    if not wandb_is_active():
        return

    try:
        wandb.log(
            metrics,
            step=step,
            commit=commit,
        )
    except Exception as e:
        logger.warning(f"Failed to log metrics to wandb: {e}")


def finish_wandb() -> None:
    if wandb_is_active():
        try:
            wandb.finish()
            logger.info("wandb run finished successfully")
        except Exception as e:
            logger.warning(f"Error finishing wandb run: {e}")
