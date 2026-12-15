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

from typing import Optional

import numpy as np
import torch

from dlio_benchmark.common.constants import MODULE_AI_FRAMEWORK
from dlio_benchmark.common.enumerations import (
    DataLoaderType,
    FrameworkType,
    Model,
)
from dlio_benchmark.framework.framework import DummyTraceObject, Framework
from dlio_benchmark.model.model_factory import ModelFactory
from dlio_benchmark.utils.utility import (
    DFTRACER_ENABLE,
    DLIOMPI,
    Profile,
    dft_ai,
)

dlp = Profile(MODULE_AI_FRAMEWORK)

class TorchFramework(Framework):
    """Own device placement and native PyTorch training."""

    __instance = None

    @dlp.log_init
    def __init__(
        self,
        profiling,
        model: Model = Model.SLEEP,
    ):
        super().__init__()
        self.profiling = profiling
        self.reader_handler = None
        self.model_type = model
        self._optimizer = None
        self._loss_function = None
        self.native_model = None
        self._training_model = None
        self._model = None

        native = model not in (Model.SLEEP, Model.DEFAULT)
        # Only native training uses a GPU. Simulated compute leaves CUDA alone,
        # so runs with more ranks per node than visible GPUs still work.
        self.gpu_id = None
        self.device = torch.device("cpu")
        if native:
            self.native_model = ModelFactory.create_model(FrameworkType.PYTORCH, model)
            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                local_rank = DLIOMPI.get_instance().local_rank()
                if device_count == 1:
                    # Honor single-GPU task masking (e.g. Slurm --gpus-per-task=1).
                    self.gpu_id = 0
                elif local_rank >= device_count:
                    raise ValueError(
                        f"local_rank {local_rank} >= visible CUDA device count {device_count}"
                    )
                else:
                    self.gpu_id = local_rank
                torch.cuda.set_device(self.gpu_id)
                self.device = torch.device("cuda", self.gpu_id)
            self.native_model.to(self.device)
            self._training_model = self.native_model
            self._configure_training(model)
            self._model = self._configure_tracing(self._training_model)

    def _configure_training(self, model_type):
        """Defaults for native classifiers; architecture PRs may specialize."""
        self._loss_function = torch.nn.CrossEntropyLoss()
        self._optimizer = torch.optim.SGD(self._training_model.parameters(), lr=0.1)

    @staticmethod
    def _configure_tracing(model):
        if not DFTRACER_ENABLE:
            return model

        from dftracer.python.dynamo import create_backend

        backend = create_backend(
            name="TorchFramework", enable=True, autograd=True
        )
        return torch.compile(model, backend=backend)

    @dlp.log
    def init_loader(self, format_type, epoch=0, data_loader=None):
        if data_loader is None:
            data_loader = DataLoaderType.PYTORCH
        super().init_loader(format_type, epoch, data_loader)

    @dlp.log
    def get_type(self):
        return FrameworkType.PYTORCH

    @staticmethod
    def get_instance(
        profiling,
        model: Optional[Model] = None,
    ):
        """Static access method."""
        if TorchFramework.__instance is None:
            TorchFramework.__instance = TorchFramework(
                profiling, Model.SLEEP if model is None else model
            )
        elif model is not None and not Framework._models_match(
            TorchFramework.__instance.model_type, model
        ):
            raise ValueError(
                f"TorchFramework is already initialized with {TorchFramework.__instance.model_type}; "
                f"cannot reuse it with {model}."
            )
        return TorchFramework.__instance

    @dlp.log
    def start_framework_profiler(self):
        pass

    @dlp.log
    def stop_framework_profiler(self):
        pass

    @dlp.log
    def trace_object(self, string, step, r):
        return DummyTraceObject(string, step, r)

    @dft_ai.compute
    def compute(self, batch, epoch_number, step, computation_time):
        self.args.logger.debug(
            f"Computing for epoch {epoch_number}, step {step}, "
            f"computation_time {computation_time}"
        )
        return self.model(batch, computation_time)

    def evaluate(self, batch, epoch_number, step, computation_time):
        if self._model is None or batch is None:
            return self.compute(batch, epoch_number, step, computation_time)
        return self._evaluate_native(epoch_number, batch, computation_time)

    @dft_ai.compute
    def _evaluate_native(self, epoch_number, batch, computation_time):
        return self.evaluate_model(epoch_number, batch, computation_time)

    @classmethod
    def _as_tensor(cls, value):
        if isinstance(value, torch.Tensor):
            return value
        value = cls._unwrap_tensor_value(value)
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        if hasattr(value, "__dlpack__"):
            return torch.from_dlpack(value)
        return torch.as_tensor(value)

    def _prepare_inputs(self, inputs):
        return self._as_tensor(inputs).to(self.device, dtype=torch.float32)

    def _prepare_target(self, target):
        return self._as_tensor(target).to(self.device).long()

    def _forward(self, inputs, target):
        prediction = self._model(inputs)
        return prediction, self._loss_function(prediction, target), None

    def _backward_and_step(self, loss, context):
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._optimizer.step()

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _eval_step(self, inputs, target):
        # eval() switches layers such as dropout and batch norm to inference;
        # the caller's train/eval mode is restored afterwards.
        was_training = self._model.training
        self._model.eval()
        try:
            with torch.no_grad():
                prediction = self._model(inputs)
                loss = self._loss_function(prediction, target)
        finally:
            self._model.train(was_training)
        return prediction, loss

    def finalize(self):
        """No framework resources are allocated by single-rank training."""
        return None

    @dlp.log
    def is_nativeio_available(self):
        return False
