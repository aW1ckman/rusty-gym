"""Presents a batch as a Gymnasium vector environment. Needs Gymnasium installed."""

import os
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import Batch, BatchStep, Space, Token

if TYPE_CHECKING:
    from .numba import Environment as NumbaEnvironment

try:
    from gymnasium import spaces, vector
    from gymnasium.vector.utils import batch_space
except ImportError as err:
    raise ImportError(
        "rusty_gym.gymnasium needs Gymnasium; install rusty-gym with the gymnasium extra"
    ) from err

__all__ = ["VectorEnv"]

Observation = NDArray[Any] | dict[str, NDArray[Any]]


def _space_to_gymnasium(space: Space) -> spaces.Space[Any]:
    if space.kind == "real":
        assert space.low is not None and space.high is not None
        return spaces.Box(space.low, space.high, shape=space.shape, dtype=np.float32)
    if space.kind == "byte":
        assert space.low is not None and space.high is not None
        return spaces.Box(space.low, space.high, shape=space.shape, dtype=np.uint8)
    if space.kind == "discrete":
        assert space.n is not None
        return spaces.Discrete(space.n)
    raise NotImplementedError(f"unsupported space kind {space.kind!r}; upgrade rusty_gym")


def _to_gymnasium_space(space: Space | dict[str, Space]) -> spaces.Space[Any]:
    if isinstance(space, dict):
        return spaces.Dict({name: _space_to_gymnasium(part) for name, part in space.items()})
    return _space_to_gymnasium(space)


class VectorEnv(vector.VectorEnv[Observation, ArrayLike, NDArray[Any]]):
    """Steps many copies of one environment through Gymnasium's vector interface.

    `env` may be a built-in or served environment name, or a `rusty_gym.numba.Environment`
    (which runs in this process only, with `address=None`). The arguments and errors are those of
    `Batch`, except that `autoreset` defaults to "next_step", as in Gymnasium's own vector
    environments. Every environment setting is optional and passed by keyword, `settings` shows
    them all with their values, and `VectorEnv(env, num_envs, **other.settings)` opens a batch
    like another one. A finished environment then returns its last observation, and restarts on
    the following step. That step ignores the action and gives a reward of 0 and no flags, so
    training must skip its row.

    When an episode ends, in both modes, `infos` holds `episode_return` (float32) and
    `episode_length` (int64) with a value for each environment, 0 where none ended, and the masks
    `_episode_return` and `_episode_length`.

    With "same_step", the last observations are also in `infos["final_obs"]`, as Gymnasium defines.
    Several of its wrappers, such as NormalizeObservation, refuse that mode, and it is slower.
    Before Gymnasium 1.4, RecordEpisodeStatistics miscounts episodes in that mode.
    """

    def __init__(
        self,
        env: "str | NumbaEnvironment",
        num_envs: int,
        *,
        address: str | None = None,
        timeout: float = 30.0,
        tls: bool | str | os.PathLike[str] = False,
        token: Token | None = None,
        autoreset: Literal["next_step", "same_step"] = "next_step",
        **settings: Any,
    ) -> None:
        self._batch = Batch(
            env,
            num_envs,
            address=address,
            timeout=timeout,
            tls=tls,
            token=token,
            autoreset=autoreset,
            **settings,
        )
        self.num_envs = self._batch.env_count
        mode = (
            vector.AutoresetMode.NEXT_STEP
            if autoreset == "next_step"
            else vector.AutoresetMode.SAME_STEP
        )
        self.metadata = {"autoreset_mode": mode}
        self.single_observation_space = _to_gymnasium_space(self._batch.observation_space)
        self.single_action_space = _space_to_gymnasium(self._batch.action_space)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    @property
    def settings(self) -> dict[str, Any]:
        """Every setting of the environment with its value, as a new dictionary."""
        return self._batch.settings

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """Starts a new episode in every environment and returns the first observations.

        One seed covers the whole batch. Raises ValueError if `options` holds anything, because
        no environment has any and a batch cannot reset only some environments.
        """
        if options:
            raise ValueError(f"reset options {sorted(options)} are not supported; pass none")
        observations = self._batch.reset(seed)
        # Gymnasium takes only Python's own integers, and `Batch` takes NumPy's as well.
        super().reset(seed=None if seed is None else int(seed))
        return observations, {}

    def step(
        self, actions: ArrayLike
    ) -> tuple[
        Observation,
        NDArray[np.float32],
        NDArray[np.bool_],
        NDArray[np.bool_],
        dict[str, Any],
    ]:
        """Steps every environment with the matching action."""
        step = self._batch.step(np.asarray(actions))
        infos: dict[str, Any] = {}
        if len(step.final_indices):
            infos = self._episode_infos(step)
        return step.observations, step.rewards, step.terminated, step.truncated, infos

    def close_extras(self, **kwargs: Any) -> None:
        """Ends the batch. Call `close`, which calls this once."""
        # Gymnasium before 1.3 also closes an environment whose constructor failed.
        if hasattr(self, "_batch"):
            self._batch.close()

    def _episode_infos(self, step: BatchStep) -> dict[str, Any]:
        finished = step.terminated | step.truncated
        episode_return = np.zeros(self.num_envs, dtype=np.float32)
        episode_return[step.final_indices] = step.final_returns
        episode_length = np.zeros(self.num_envs, dtype=np.int64)
        episode_length[step.final_indices] = step.final_lengths
        # Leave `episode` unused, because Gymnasium's RecordEpisodeStatistics fails if it is taken.
        infos: dict[str, Any] = {
            "episode_return": episode_return,
            "_episode_return": finished.copy(),
            "episode_length": episode_length,
            "_episode_length": finished.copy(),
        }
        if self._batch.autoreset == "same_step":
            final_obs = np.full(self.num_envs, None, dtype=object)
            if isinstance(step.final_observations, dict):
                for pos, index in enumerate(step.final_indices):
                    final_obs[index] = {
                        name: values[pos] for name, values in step.final_observations.items()
                    }
            else:
                for index, observation in zip(
                    step.final_indices, step.final_observations, strict=True
                ):
                    final_obs[index] = observation
            infos.update(
                {
                    "final_obs": final_obs,
                    "_final_obs": finished.copy(),
                    "final_info": {},
                    "_final_info": finished.copy(),
                }
            )
        return infos
