from transformers import HfArgumentParser

from FlagEmbedding.evaluation.nanobeir import (
    NanobeirEvalArgs, NanobeirEvalModelArgs,
    NanobeirEvalRunner
)


def main():
    parser = HfArgumentParser((
        NanobeirEvalArgs,
        NanobeirEvalModelArgs
    ))

    eval_args, model_args = parser.parse_args_into_dataclasses()
    eval_args: NanobeirEvalArgs
    model_args: NanobeirEvalModelArgs

    runner = NanobeirEvalRunner(
        eval_args=eval_args,
        model_args=model_args
    )

    runner.run()


if __name__ == "__main__":
    main()
