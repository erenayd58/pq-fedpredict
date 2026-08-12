"""
Hyperparameter tuning with Optuna for PQ-FedPredict.

This module provides automated hyperparameter optimization using Optuna,
with support for distributed tuning, pruning, and visualization.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import optuna
from optuna.pruners import HyperbandPruner, MedianPruner
from optuna.samplers import RandomSampler, TPESampler
from optuna.visualization import (
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
)

from src.train.config import TrainingConfig
from src.train.trainer import Trainer
from src.utils.log import get_logger

logger = get_logger(__name__)


class HyperparameterTuner:
    """
    Hyperparameter tuning orchestrator using Optuna.

    Automatically searches for optimal hyperparameters by training
    multiple model configurations and comparing performance.

    Args:
        base_config: Base training configuration
        n_trials: Number of trials to run
        study_name: Name for Optuna study
        storage: Database URL for distributed tuning (optional)
        direction: Optimization direction ("minimize" or "maximize")
        pruner: Pruning algorithm ("median" or "hyperband")
        sampler: Sampling algorithm ("tpe" or "random")
        seed: Random seed
    """

    def __init__(
        self,
        base_config: TrainingConfig,
        n_trials: int = 50,
        study_name: str = "pq-fedpredict-tuning",
        storage: Optional[str] = None,
        direction: str = "minimize",
        pruner: str = "median",
        sampler: str = "tpe",
        seed: int = 42,
    ):
        """Initialize hyperparameter tuner."""
        self.base_config = base_config
        self.n_trials = n_trials
        self.study_name = study_name
        self.storage = storage
        self.direction = direction
        self.seed = seed

        # Create pruner
        if pruner == "median":
            self.pruner = MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=10,
                interval_steps=1,
            )
        elif pruner == "hyperband":
            self.pruner = HyperbandPruner(
                min_resource=1,
                max_resource=base_config.epochs,
                reduction_factor=3,
            )
        else:
            raise ValueError(f"Unknown pruner: {pruner}")

        # Create sampler
        if sampler == "tpe":
            self.sampler = TPESampler(seed=seed)
        elif sampler == "random":
            self.sampler = RandomSampler(seed=seed)
        else:
            raise ValueError(f"Unknown sampler: {sampler}")

        logger.info(f"Initialized HyperparameterTuner: {study_name}")
        logger.info(f"  Trials: {n_trials}")
        logger.info(f"  Direction: {direction}")
        logger.info(f"  Pruner: {pruner}")
        logger.info(f"  Sampler: {sampler}")

    def _create_objective(
        self,
        search_space: Dict[str, Any],
        metric: str = "val_loss",
    ) -> Callable:
        """
        Create objective function for Optuna.

        Args:
            search_space: Hyperparameter search space definition
            metric: Metric to optimize

        Returns:
            Objective function
        """

        def objective(trial: optuna.Trial) -> float:
            """Objective function for single trial."""
            # Sample hyperparameters
            config = self._sample_hyperparameters(trial, search_space)

            # Create trainer with sampled config
            trainer = Trainer(config=config)

            try:
                # Train model
                history = trainer.fit()

                # Get final metric value
                if hasattr(history, "history"):
                    metric_values = history.history.get(metric, [])
                    if metric_values:
                        final_value = metric_values[-1]
                    else:
                        logger.warning(f"Metric {metric} not found in history")
                        final_value = float("inf")
                else:
                    final_value = float("inf")

                # Log trial results
                trial.set_user_attr(
                    "train_samples", len(trainer.data_loader.index_entries)
                )
                trial.set_user_attr("model_params", trainer.model.count_params())

                return final_value

            except optuna.exceptions.TrialPruned:
                logger.info(f"Trial {trial.number} pruned")
                raise

            except Exception as e:
                logger.error(f"Trial {trial.number} failed: {e}")
                return float("inf")

        return objective

    def _sample_hyperparameters(
        self,
        trial: optuna.Trial,
        search_space: Dict[str, Any],
    ) -> TrainingConfig:
        """
        Sample hyperparameters from search space.

        Args:
            trial: Optuna trial
            search_space: Search space definition

        Returns:
            Training configuration with sampled parameters
        """
        config = self.base_config

        # Optimizer hyperparameters
        if "learning_rate" in search_space:
            config.optimizer.learning_rate = trial.suggest_float(
                "learning_rate",
                search_space["learning_rate"]["low"],
                search_space["learning_rate"]["high"],
                log=search_space["learning_rate"].get("log", True),
            )

        if "batch_size" in search_space:
            config.data.batch_size = trial.suggest_categorical(
                "batch_size",
                search_space["batch_size"]["choices"],
            )

        if "optimizer" in search_space:
            config.optimizer.name = trial.suggest_categorical(
                "optimizer",
                search_space["optimizer"]["choices"],
            )

        # Model hyperparameters
        if "cnn_filters" in search_space:
            n_layers = trial.suggest_int(
                "n_cnn_layers",
                search_space["cnn_filters"]["min_layers"],
                search_space["cnn_filters"]["max_layers"],
            )

            filters = []
            for i in range(n_layers):
                f = trial.suggest_categorical(
                    f"cnn_filters_{i}",
                    search_space["cnn_filters"]["choices"],
                )
                filters.append(f)

            # Update model config (will be passed to trainer)
            trial.set_user_attr("cnn_filters", filters)

        if "bilstm_units" in search_space:
            bilstm_units = trial.suggest_categorical(
                "bilstm_units",
                search_space["bilstm_units"]["choices"],
            )
            trial.set_user_attr("bilstm_units", bilstm_units)

        if "dropout" in search_space:
            dropout = trial.suggest_float(
                "dropout",
                search_space["dropout"]["low"],
                search_space["dropout"]["high"],
            )
            trial.set_user_attr("dropout", dropout)

        # Regularization
        if "l2_reg" in search_space:
            l2_reg = trial.suggest_float(
                "l2_reg",
                search_space["l2_reg"]["low"],
                search_space["l2_reg"]["high"],
                log=True,
            )
            trial.set_user_attr("l2_reg", l2_reg)

        # Augmentation
        if "jitter_std" in search_space:
            config.augmentation.jitter_std = trial.suggest_float(
                "jitter_std",
                search_space["jitter_std"]["low"],
                search_space["jitter_std"]["high"],
            )

        if "scaling_range" in search_space:
            scaling_min = trial.suggest_float(
                "scaling_min",
                search_space["scaling_range"]["low"],
                search_space["scaling_range"]["high"],
            )
            scaling_max = 2.0 - scaling_min  # Symmetric around 1.0
            config.augmentation.scaling_range = [scaling_min, scaling_max]

        # Loss hyperparameters
        if "focal_gamma" in search_space:
            config.loss.focal_gamma = trial.suggest_float(
                "focal_gamma",
                search_space["focal_gamma"]["low"],
                search_space["focal_gamma"]["high"],
            )

        if "rul_weight" in search_space:
            config.loss.rul_weight = trial.suggest_float(
                "rul_weight",
                search_space["rul_weight"]["low"],
                search_space["rul_weight"]["high"],
            )

        # Update run name to include trial number
        config.run_name = f"{config.experiment_name}_trial_{trial.number}"

        return config

    def optimize(
        self,
        search_space: Dict[str, Any],
        metric: str = "val_loss",
        timeout: Optional[int] = None,
    ) -> optuna.Study:
        """
        Run hyperparameter optimization.

        Args:
            search_space: Hyperparameter search space
            metric: Metric to optimize
            timeout: Time limit in seconds (optional)

        Returns:
            Completed Optuna study
        """
        logger.info("=" * 80)
        logger.info(f"Starting hyperparameter optimization: {self.study_name}")
        logger.info(f"  Trials: {self.n_trials}")
        logger.info(f"  Metric: {metric}")
        logger.info(f"  Direction: {self.direction}")
        logger.info("=" * 80)

        # Create or load study
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            direction=self.direction,
            pruner=self.pruner,
            sampler=self.sampler,
            load_if_exists=True,
        )

        # Create objective
        objective = self._create_objective(search_space, metric)

        # Optimize
        study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=timeout,
            show_progress_bar=True,
        )

        # Print results
        logger.info("=" * 80)
        logger.info("Optimization completed!")
        logger.info(f"  Number of finished trials: {len(study.trials)}")
        logger.info(f"  Best trial: {study.best_trial.number}")
        logger.info(f"  Best value: {study.best_value:.6f}")
        logger.info("  Best params:")
        for key, value in study.best_params.items():
            logger.info(f"    {key}: {value}")
        logger.info("=" * 80)

        return study

    def save_study(
        self,
        study: optuna.Study,
        output_dir: Union[str, Path],
    ) -> None:
        """
        Save study results.

        Args:
            study: Completed study
            output_dir: Output directory
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save best parameters
        best_params_path = output_dir / "best_params.json"
        with open(best_params_path, "w") as f:
            json.dump(study.best_params, f, indent=2)
        logger.info(f"Saved best parameters: {best_params_path}")

        # Save trials dataframe
        trials_df = study.trials_dataframe()
        trials_csv_path = output_dir / "trials.csv"
        trials_df.to_csv(trials_csv_path, index=False)
        logger.info(f"Saved trials data: {trials_csv_path}")

        # Save visualizations
        try:
            # Optimization history
            fig = plot_optimization_history(study)
            fig.write_html(str(output_dir / "optimization_history.html"))
            logger.info("Saved optimization history plot")

            # Parameter importance
            fig = plot_param_importances(study)
            fig.write_html(str(output_dir / "param_importances.html"))
            logger.info("Saved parameter importance plot")

            # Parallel coordinate
            fig = plot_parallel_coordinate(study)
            fig.write_html(str(output_dir / "parallel_coordinate.html"))
            logger.info("Saved parallel coordinate plot")

        except Exception as e:
            logger.warning(f"Could not save visualizations: {e}")

    def create_best_config(
        self,
        study: optuna.Study,
    ) -> TrainingConfig:
        """
        Create configuration with best parameters.

        Args:
            study: Completed study

        Returns:
            Training configuration with best parameters
        """
        # Create dummy trial with best params
        best_trial = study.best_trial

        # Create config by applying best params
        config = self.base_config

        for key, value in best_trial.params.items():
            if key == "learning_rate":
                config.optimizer.learning_rate = value
            elif key == "batch_size":
                config.data.batch_size = value
            elif key == "optimizer":
                config.optimizer.name = value
            elif key == "dropout":
                config.model.dropout = value
            elif key == "focal_gamma":
                config.loss.focal_gamma = value
            elif key == "rul_weight":
                config.loss.rul_weight = value
            elif key == "jitter_std":
                config.augmentation.jitter_std = value
            # Add more parameters as needed

        # Update from user attributes
        if "cnn_filters" in best_trial.user_attrs:
            config.model.cnn_filters = best_trial.user_attrs["cnn_filters"]

        if "bilstm_units" in best_trial.user_attrs:
            config.model.bilstm_units = best_trial.user_attrs["bilstm_units"]

        return config


def create_default_search_space() -> Dict[str, Any]:
    """
    Create default hyperparameter search space.

    Returns:
        Search space dictionary
    """
    return {
        "learning_rate": {
            "low": 1e-5,
            "high": 1e-2,
            "log": True,
        },
        "batch_size": {
            "choices": [16, 32, 64, 128],
        },
        "optimizer": {
            "choices": ["adam", "adamw"],
        },
        "cnn_filters": {
            "min_layers": 2,
            "max_layers": 4,
            "choices": [32, 64, 128, 256, 512],
        },
        "bilstm_units": {
            "choices": [64, 128, 256],
        },
        "dropout": {
            "low": 0.1,
            "high": 0.5,
        },
        "l2_reg": {
            "low": 1e-6,
            "high": 1e-3,
            "log": True,
        },
        "jitter_std": {
            "low": 0.001,
            "high": 0.05,
        },
        "focal_gamma": {
            "low": 1.0,
            "high": 3.0,
        },
        "rul_weight": {
            "low": 0.1,
            "high": 1.0,
        },
    }


def tune_from_config(
    config_path: Union[str, Path],
    n_trials: int = 50,
    search_space: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    **kwargs,
) -> optuna.Study:
    """
    Run hyperparameter tuning from configuration file.

    Args:
        config_path: Path to base configuration
        n_trials: Number of trials
        search_space: Custom search space (uses default if None)
        output_dir: Output directory for results
        **kwargs: Additional arguments for HyperparameterTuner

    Returns:
        Completed study
    """
    # Load base configuration
    if str(config_path).endswith(("model_config_v2.yaml", "model_config_v2.yml")):
        from src.train.config import TrainingConfig

        base_config = TrainingConfig.from_yaml_config(config_path)
    else:
        from src.train.config import TrainingConfig

        base_config = TrainingConfig.from_file(config_path)

    # Use default search space if not provided
    if search_space is None:
        search_space = create_default_search_space()

    # Create tuner
    tuner = HyperparameterTuner(base_config=base_config, n_trials=n_trials, **kwargs)

    # Run optimization
    study = tuner.optimize(search_space)

    # Save results
    if output_dir:
        tuner.save_study(study, output_dir)

        # Save best config
        best_config = tuner.create_best_config(study)
        best_config_path = Path(output_dir) / "best_config.yaml"
        best_config.save(best_config_path)
        logger.info(f"Saved best configuration: {best_config_path}")

    return study


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hyperparameter tuning with Optuna")
    parser.add_argument("--config", type=str, required=True, help="Path to base config")
    parser.add_argument("--trials", type=int, default=50, help="Number of trials")
    parser.add_argument(
        "--output", type=str, default="experiments/tuning", help="Output directory"
    )
    parser.add_argument(
        "--study-name", type=str, default="pq-fedpredict-tuning", help="Study name"
    )
    parser.add_argument("--timeout", type=int, help="Timeout in seconds")

    args = parser.parse_args()

    # Run tuning
    study = tune_from_config(
        config_path=args.config,
        n_trials=args.trials,
        output_dir=args.output,
        study_name=args.study_name,
    )

    logger.info("Hyperparameter tuning completed successfully!")
