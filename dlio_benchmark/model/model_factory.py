"""
   Copyright (c) 2026, UChicago Argonne, LLC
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

from dlio_benchmark.common.enumerations import FrameworkType, Model


class ModelFactory:
    @staticmethod
    def create_model(framework: FrameworkType, model_type: Model):
        """Return a raw ``torch.nn.Module`` or ``tf.keras.Model``.

        Device placement, distributed wrapping, optimization, and training are
        framework concerns and intentionally do not belong to this factory.
        """
        if model_type in (Model.SLEEP, Model.DEFAULT):
            return None

        if framework not in (FrameworkType.PYTORCH, FrameworkType.TENSORFLOW):
            raise ValueError(f"Unsupported framework: {framework}")
        raise ValueError(f"Unsupported model type: {model_type}")
