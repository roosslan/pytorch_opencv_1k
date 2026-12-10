"""Фоновый поток: свежий кадр -> детектор с трекером -> реестр целей."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

from rectrack.capture import Frame, LatestFrameReader
from rectrack.detector import Observation
from rectrack.tracks import TrackRegistry, TrackView

log = logging.getLogger(__name__)


class Tracker(Protocol):
    def track(self, frame_bgr: Any) -> list[Observation]:
        """Что обработка ждёт от детектора (реализация - YoloTracker.track): найти и сопроводить
        цели на одном кадре.

        Args:
            frame_bgr: кадр: массив numpy в порядке каналов BGR.

        Returns:
            список Observation для целей на этом кадре.
        """

    def reset(self) -> None:
        """Что обработка ждёт от детектора (реализация - YoloTracker.reset): забыть все цели,
        чтобы нумерация и сопоставление начались заново.
        """


class TrackingWorker:
    def __init__(
        self,
        reader: LatestFrameReader,
        detector: Tracker,
        registry: TrackRegistry,
        reset_gap: float = 5.0,
        stats_interval: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Создаёт фоновый обработчик кадров, но не запускает его (для запуска есть start()).

        Args:
            reader: источник кадров; обработчик всегда берёт самый свежий кадр.
            detector: детектор с трекером (YoloTracker или заглушка в тестах).
            registry: реестр целей, которому передаётся результат каждого кадра.
            reset_gap: если камера не выдавала новых кадров дольше этого времени, цели
                закрываются с причиной 'gap', а трекер сбрасывается; по умолчанию 5 с.
            stats_interval: как часто (в секундах) писать в журнал статистику: кадры в секунду,
                время обработки кадра, число сопровождаемых целей; 0 - не писать.
            clock: монотонные часы для замера пауз и статистики; по умолчанию time.monotonic, в
                тестах подменяются.
        """
        self._reader = reader
        self._detector = detector
        self._registry = registry
        self._reset_gap = reset_gap
        self._stats_interval = stats_interval
        self._clock = clock
        self._preview: tuple[Frame, list[TrackView]] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="tracking", daemon=True)

    def start(self) -> None:
        """Запускает фоновый поток обработки кадров. Поток фоновый (daemon), поэтому не мешает
        завершению программы.
        """
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Просит поток обработки остановиться и ждёт его завершения. Кадр, который уже
        обрабатывается, будет обработан до конца.

        Args:
            timeout: сколько секунд ждать завершения потока; по умолчанию 10 с (с запасом на
                медленный прогон нейросети на процессоре).
        """
        self._stop.set()
        self._thread.join(timeout)

    def latest_preview(self) -> tuple[Frame, list[TrackView]] | None:
        """Последний обработанный кадр и рамки, вычисленные для него."""
        return self._preview

    def _run(self) -> None:
        last_seq = 0
        last_frame_at: float | None = None
        frames, busy, stats_since = 0, 0.0, self._clock()
        while not self._stop.is_set():
            frame = self._reader.wait_for_new(last_seq, timeout=0.5)
            frame_at = frame.timestamp if frame is not None else self._clock()
            if last_frame_at is not None and frame_at - last_frame_at > self._reset_gap:
                log.info("Разрыв в потоке больше %.1f с: сбрасываю трекер", self._reset_gap)
                self._registry.close_all("gap")
                self._detector.reset()
                self._preview = None
                last_frame_at = None
            if frame is None:
                continue
            last_seq = frame.seq
            last_frame_at = frame.timestamp

            started = self._clock()
            try:
                observations = self._detector.track(frame.image)
            except Exception:
                log.exception("Ошибка детектора")
                self._stop.wait(1.0)
                continue
            # время кадра, а не конца обработки: метки в базе не запаздывают на время нейросети
            if self._stop.is_set():
                break
            views = self._registry.update(observations, frame.image, now=frame.timestamp)
            self._preview = frame, views
            last_done = self._clock()

            frames += 1
            busy += last_done - started
            if self._stats_interval and last_done - stats_since >= self._stats_interval:
                span = last_done - stats_since
                log.info(
                    "Статистика: %.1f кадр/с, %.0f мс на кадр, целей в сопровождении: %d",
                    frames / span,
                    busy / frames * 1000,
                    self._registry.active_count(),
                )
                frames, busy, stats_since = 0, 0.0, last_done
