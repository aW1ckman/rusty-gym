import os
from collections.abc import Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Self, final

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from .numba import Environment as NumbaEnvironment

MAX_OBSERVATION_PARTS: int

Observation = NDArray[Any] | dict[str, NDArray[Any]]

@final
class Space:
    @staticmethod
    def real(
        shape: tuple[int, ...],
        low: float | ArrayLike,
        high: float | ArrayLike,
        *,
        labels: Sequence[str] = (),
    ) -> Space: ...
    @staticmethod
    def byte(
        shape: tuple[int, ...],
        low: int | ArrayLike = 0,
        high: int | ArrayLike = 255,
    ) -> Space: ...
    @staticmethod
    def discrete(n: int) -> Space: ...
    @property
    def kind(self) -> Literal["real", "byte", "discrete"]: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...
    @property
    def n(self) -> int | None: ...
    @property
    def low(self) -> NDArray[Any] | None: ...
    @property
    def high(self) -> NDArray[Any] | None: ...
    @property
    def labels(self) -> list[str]: ...

@final
class CompiledEnvironment:
    def __new__(
        cls,
        *,
        name: str,
        version: int,
        reset_address: int,
        step_address: int,
        state_size: int,
        settings_record: bytes,
        settings: dict[str, Any],
        observation_parts: list[tuple[str, Space]],
        action_space: Space,
        code: object,
    ) -> Self: ...
    def broken_rule(self) -> tuple[str, str] | None: ...

@final
class EnvInfo:
    @property
    def name(self) -> str: ...
    @property
    def version(self) -> int: ...
    @property
    def settings(self) -> dict[str, Any]: ...
    @property
    def descriptions(self) -> dict[str, str]: ...

@final
class Token:
    def __new__(cls, text: str) -> Self: ...
    @staticmethod
    def from_env(name: str) -> Token: ...
    @staticmethod
    def from_file(path: str | os.PathLike[str]) -> Token: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...

def environments(
    *,
    address: str | None = None,
    timeout: float = 30.0,
    tls: bool | str | os.PathLike[str] = False,
    token: Token | None = None,
) -> dict[str, EnvInfo]: ...
def run_program(args: Sequence[str]) -> bool: ...

@final
class Batch:
    def __new__(
        cls,
        env: str | NumbaEnvironment,
        count: int,
        *,
        address: str | None = None,
        timeout: float = 30.0,
        tls: bool | str | os.PathLike[str] = False,
        token: Token | None = None,
        autoreset: Literal["same_step", "next_step"] = "same_step",
        **settings: Any,
    ) -> Self: ...
    @property
    def env(self) -> str: ...
    @property
    def env_version(self) -> int: ...
    @property
    def env_count(self) -> int: ...
    @property
    def observation_space(self) -> Space | dict[str, Space]: ...
    @property
    def action_space(self) -> Space: ...
    @property
    def autoreset(self) -> Literal["same_step", "next_step"]: ...
    @property
    def settings(self) -> dict[str, Any]: ...
    def reset(self, seed: int | None = None) -> Observation: ...
    def step(self, actions: NDArray[np.integer[Any] | np.floating[Any]]) -> BatchStep: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...

@final
class BatchStep:
    @property
    def observations(self) -> Observation: ...
    @property
    def rewards(self) -> NDArray[np.float32]: ...
    @property
    def terminated(self) -> NDArray[np.bool_]: ...
    @property
    def truncated(self) -> NDArray[np.bool_]: ...
    @property
    def final_indices(self) -> NDArray[np.int64]: ...
    @property
    def final_observations(self) -> Observation: ...
    @property
    def final_returns(self) -> NDArray[np.float32]: ...
    @property
    def final_lengths(self) -> NDArray[np.int64]: ...
