"""
   Copyright (c) 2025, UChicago Argonne, LLC
   All Rights Reserved

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

from dlio_benchmark.common.constants import MODULE_AI_FRAMEWORK
from dlio_benchmark.common.enumerations import DatasetType, Model
from dlio_benchmark.data_loader.data_loader_factory import DataLoaderFactory
from dlio_benchmark.storage.storage_factory import StorageFactory
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DFTRACER_ENABLE, Profile, sleep

dlp = Profile(MODULE_AI_FRAMEWORK)

class DummyTraceObject(object):
    def __init__(self, string, step, r):
        pass

    def __enter__(self):
        return 1

    def __exit__(self, string, step, r):
        pass


class Framework(ABC):
    # True once the backend synchronizes gradients inside its train step (DDP).
    # DLIO then skips the per-step barrier that stands in for the all-reduce.
    gradient_sync = False

    @staticmethod
    def _check_reuse(instance, model, communication):
        """Refuse to hand out the singleton for a different model or communication mode.

        ``None`` means the caller does not care (storage asks this way), so it
        always reuses the instance. An explicit mode is compared with the mode
        the instance was requested with, not the effective one: a one-rank run
        turns communication off but still serves a matching request.
        """
        name = type(instance).__name__
        if model is not None and not Framework._models_match(instance.model_type, model):
            raise ValueError(
                f"{name} is already initialized with {instance.model_type}; "
                f"cannot reuse it with {model}."
            )
        if communication is not None:
            existing = getattr(
                instance, "_communication_requested",
                getattr(instance, "communication", False),
            )
            if bool(existing) != bool(communication):
                raise ValueError(
                    f"{name} is already initialized with communication={bool(existing)}; "
                    f"cannot reuse it with communication={bool(communication)}."
                )

    @staticmethod
    def _models_match(existing, requested):
        """Whether a framework built for ``existing`` can serve ``requested``.

        The framework is a singleton that builds its model once, so a different
        native model must not silently reuse it. Sleep and default both
        simulate compute and are interchangeable.
        """
        if existing == requested:
            return True
        simulated = (Model.DEFAULT, Model.SLEEP)
        return existing in simulated and requested in simulated

    def __init__(self):
        self.args = ConfigArguments.get_instance()
        self.output_folder = self.args.output_folder
        # Native backends set this to their model; None means simulated compute.
        self._model = None


    @abstractmethod
    def init_loader(self, format_type, epoch, data_loader=None):
        self.reader_train = DataLoaderFactory.get_loader(data_loader, format_type,
                                                         dataset_type=DatasetType.TRAIN, epoch=epoch)
        self.reader_valid = DataLoaderFactory.get_loader(data_loader, format_type,
                                                         dataset_type=DatasetType.VALID, epoch=epoch)
        self.storage = StorageFactory().get_storage(self.args.storage_type, self.args.storage_root, self.args.framework)

    @abstractmethod 
    def get_type(self):
        pass
    
    @abstractmethod
    def start_framework_profiler(self):
        pass

    @abstractmethod
    def stop_framework_profiler(self):
        pass

    @abstractmethod
    def trace_object(self, string, step, r):
        pass

    def model(self, *args):
        """Train on one batch, or sleep when there is no native model.

        Accepts ``model(epoch, batch, computation_time)`` and, for subclasses
        written against the earlier API, ``model(batch, computation_time)``.
        """
        if len(args) == 3:
            _, batch, computation_time = args
        elif len(args) == 2:
            batch, computation_time = args
        else:
            raise TypeError(
                "model() takes (epoch, batch, computation_time) or "
                f"(batch, computation_time), got {len(args)} arguments"
            )
        if self._model is None or batch is None:
            sleep(computation_time)
            return None
        return self._train_batch(batch)

    @staticmethod
    def _split_batch(batch) -> Tuple[Any, Optional[Any]]:
        """Extract inputs and an optional target from supported batch layouts."""
        while isinstance(batch, (tuple, list)) and len(batch) == 1:
            batch = batch[0]
        if isinstance(batch, dict):
            inputs = None
            target = None
            for key in ("data", "image", "input", "inputs"):
                if key in batch:
                    inputs = batch[key]
                    break
            for key in ("label", "labels", "target", "targets"):
                if key in batch:
                    target = batch[key]
                    break
            if inputs is None and len(batch) == 1:
                inputs = next(iter(batch.values()))
            if inputs is None:
                raise ValueError(
                    f"Could not find model input in batch keys {tuple(batch)}"
                )
            return inputs, target
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            return batch[0], batch[1]
        return batch, None

    @staticmethod
    def _unwrap_tensor_value(value):
        """Unwrap array and tensor-list containers before backend conversion."""
        if hasattr(value, "as_array"):
            value = value.as_array()
        elif hasattr(value, "as_tensor"):
            value = value.as_tensor()
            if hasattr(value, "as_array"):
                value = value.as_array()
        return value

    # The native-compute hooks below raise unless a backend implements them;
    # they are not abstract, so subclasses that only simulate compute keep
    # working without them.
    @classmethod
    def _as_tensor(cls, value):
        """Convert a value into a native backend tensor."""
        raise NotImplementedError

    def _prepare_batch(self, batch):
        """Validate a labeled batch and apply backend dtype and device rules."""
        inputs, target = self._split_batch(batch)
        if target is None:
            raise ValueError("Native model training requires a target")
        return self._prepare_inputs(inputs), self._prepare_target(target)

    def _prepare_inputs(self, inputs):
        raise NotImplementedError

    def _prepare_target(self, target):
        raise NotImplementedError

    def _train_batch(self, batch):
        inputs, target = self._prepare_batch(batch)
        return self._train_step(inputs, target)

    def evaluate_model(self, epoch, batch, computation_time):
        """Evaluation counterpart of model(): forward and loss, no update."""
        if self._model is None or batch is None:
            sleep(computation_time)
            return None
        inputs, target = self._prepare_batch(batch)
        result = self._eval_step(inputs, target)
        # Return only after the device has finished, so DLIO's compute time
        # covers the work of this batch.
        self._synchronize()
        return result

    def _eval_step(self, inputs, target):
        """Return ``(prediction, loss)`` without gradients or optimizer updates."""
        raise NotImplementedError

    def _train_step(self, inputs, target):
        """Run one optimizer step through the backend hooks.

        With DFTracer enabled, the forward and backward phases are logged as
        ``forward_pass`` and ``backward_pass`` events. Each phase ends with
        ``_synchronize()`` so its time covers the device work it queued.
        Without DFTracer the step still ends with ``_synchronize()``, so it
        returns only after the device has finished and DLIO's compute time
        covers the work of this step.
        """
        tracer = self._phase_tracer()
        started = self._phase_start(tracer)
        prediction, loss, context = self._forward(inputs, target)
        started = self._phase_end(tracer, "forward_pass", started)
        self._backward_and_step(loss, context)
        if tracer is None:
            self._synchronize()
        else:
            self._phase_end(tracer, "backward_pass", started)
        return prediction, loss

    def _forward(self, inputs, target):
        """Return ``(prediction, loss, context)``; context goes to the backward hook."""
        raise NotImplementedError

    def _backward_and_step(self, loss, context):
        """Compute gradients of ``loss`` and apply one optimizer update."""
        raise NotImplementedError

    def _synchronize(self):
        """Wait for queued device work; backends with async devices override this."""
        return None

    @staticmethod
    def _phase_tracer():
        if not DFTRACER_ENABLE:
            return None
        from dftracer.python.ai_common import dftracer as tracer

        return tracer.get_instance()

    def _phase_start(self, tracer):
        if tracer is None:
            return None
        self._synchronize()
        return tracer.get_time()

    def _phase_end(self, tracer, name, started):
        """Log the phase that began at ``started`` and return its end time."""
        if tracer is None:
            return None
        self._synchronize()
        ended = tracer.get_time()
        tracer.log_event(name, type(self).__name__, int(started), int(ended - started))
        return ended

    @abstractmethod
    def compute(self, batch, epoch_number, step, computation_time):
        pass

    def evaluate(self, batch, epoch_number, step, computation_time):
        """Process one evaluation batch.

        The default calls ``compute()``, as evaluation did before native
        compute; the PyTorch and TensorFlow backends override it to evaluate
        without updating the model.
        """
        return self.compute(batch, epoch_number, step, computation_time)

    @dlp.log
    def get_loader(self, dataset_type=DatasetType.TRAIN):
        if dataset_type == DatasetType.TRAIN:
            return self.reader_train
        return self.reader_valid

    def finalize(self):
        """Release framework resources; nothing to release by default."""
        return None

    @abstractmethod
    def is_nativeio_available(self):
        pass
    # Metadata APIs
    def create_node(self, id, exist_ok=False):
        return False

    def get_node(self, id):
        return None

    def walk_node(self, id, use_pattern=False):
        return None

    def delete_node(self, id):
        return False

    # Data APIs
    def put_data(self, id, data, offset=None, length=None):
        return False

    def get_data(self, id, data, offset=None, length=None):
        return None

    def isfile(self, id):
        return False

